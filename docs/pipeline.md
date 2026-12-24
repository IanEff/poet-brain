# Pipeline walkthrough & re-engineering map

A four-stage batch pipeline split cleanly in half by one cached tensor file (`out/sae_cache_<preset>.pt`). Stages 1 and 2 (`corpus.py`, `extract.py`) are load-bearing and already work: they run once on MPS (~2.5 minutes) and save every poem activation, baseline activation, decoder row, and exemplar snippet to disk. Stages 3 and 4 (`circuit.py`, `render.py`) run in ~3 seconds on CPU and are prototype scaffolding — every visual flaw in the current `out/*.png` renders lives there.

## Data flow

```text
data/poems/*.txt (207) + SOURCES.tsv           Salesforce/wikitext (wikitext-2-raw-v1)
        │                                                      │
        ▼  Stage 1: corpus.py                                  ▼
  207 PoemRecords + 492 StanzaRecords                 450 prose passages (18–135 words)
  (full_text + char_start/end + n_gaps)                        │
        │                                                      │
        └──────────────────────┬───────────────────────────────┘
                               ▼  Stage 2: extract.py  (MPS, ~138s once)
                 Frozen LM (layer L -> hidden_states[L+1])
                   -> Pretrained SAE encode (drop index 0 BOS/sink)
                   -> Max-pool per stanza token span + top-6 exemplars
                               │
                               ▼
                   out/sae_cache_<preset>.pt   <── CLEAN SEAM: stop here when re-engineering art
                     poem_acts:          [492, d_sae] float32
                     base_acts:          [450, d_sae] float32
                     active_feature_ids: [A]          (firing in >=2 stanzas; 15,734 on qwen3)
                     active_w_dec:       [A, d_model] float16
                     stanzas:            492 metadata dicts
                     exemplars:          {fid -> top-6 (val, stanza_id, poem, token, snippet)}
                               │
                               ▼  Stage 3: circuit.py  (CPU, <1s)
                 Differential filter -> 126 FeatureHubs -> Ward (7 clusters)
                 2-stage force layout -> StarChartGraph (hubs + 492 StanzaNodes)
                               │
                               ▼  Stage 4: render.py   (CPU, ~2s)
                 star-chart-{dark,paper}.png · glow-<poem>.png · star-chart.html
```

`src/poet_brain/cli.py` wires the four stages together (`run_pipeline`, L13). `src/poet_brain/main.py` and root `sae.py` are retired GPT-2 experiments and are never imported by the CLI.

---

## Stage by stage

### Stage 1 — `src/poet_brain/corpus.py`

- **`parse_poem_stanzas` (L69):** Borrowed from `sloppy-feelings/main.py`. Counts blank lines above each non-empty line; if >90% of lines after the first have a blank line above them, the poem is double-spaced and only a run of `>= 2` blank lines starts a new stanza. Produces **492 stanzas** across the 207 poems.
- **`load_corpus` (L104):** Divergence from `sloppy-feelings` — instead of collapsing lines with `" ".join`, each poem is reconstructed into `PoemRecord.full_text` with `\n` between lines, `\n\n` between stanzas, and internal horizontal whitespace intact. Each `StanzaRecord` stores exact `(char_start, char_end)` offsets into `full_text`, line count `n_lines`, internal caesura count `n_gaps` (runs of 3+ spaces or `\t`, `GAP_RE`, L16), and `book` / `year` / `place` / `is_ritual` parsed from `SOURCES.tsv` and dated filenames.
- **`load_baseline_passages` (L168):** Stride-samples 450 prose chunks (18–135 words) from `Salesforce/wikitext` (`wikitext-2-raw-v1`) so the differential pass compares stanza-length texts against stanza-length prose.

### Stage 2 — `src/poet_brain/extract.py`

- **Presets (`PRESETS`, L31; `resolve_preset`, L59):** Holds `qwen3` (`Qwen/Qwen3-1.7B-Base` + `qwen-scope-3-1.7b-base-w32k-l50`, layer 21, 32,768 features), `gemma2` (`google/gemma-2-2b` + `gemma-scope-2b-pt-res-canonical`, default layer 20, 16,384 features), and `qwen2.5` (`Qwen/Qwen2.5-7B-Instruct` + `qwen2.5-7b-instruct-andyrdt`, layer 19). Passing `--layer` swaps the layer index and SAE ID cleanly.
- **Whole-poem forward pass (`extract_activations`, L117):** Every poem fits inside the 1,024-token context window (max on Qwen3 is 894 tokens), so each poem runs once rather than stanza-by-stanza. Later stanzas attend to earlier stanzas.
- **BOS / attention-sink handling (`_tokenize_with_bos`, L93):** Guarantees a single BOS token sits at position `0` (prepending `model.config.bos_token_id` `151643` for Qwen3, whose tokenizer sets `bos_token=None`). Skipping that step caused a `10,232`-norm attention-sink spike on token 0; prepending `151643` and slicing off index `0` raised body reconstruction cosine to `0.9536` (`EV = 0.759`) on `anxiety.txt`.
- **Activation hook & pooling (L175–194):** Takes `out.hidden_states[preset.layer + 1][0].float()` (index `0` is token embeddings; `L + 1` is block `L`'s `resid_post`, passed raw with no mean subtraction), encodes with `sae.encode(acts)`, maps each stanza's `(char_start, char_end)` to overlapping body token positions via tokenizer `offset_mapping`, and max-pools `span_feats.max(dim=0)` into `poem_acts[stanza_id]`. Simultaneously maintains a size-6 min-heap of peak `(val, stanza_id, poem, token, snippet)` exemplars per feature.
- **Cache dump (L229–264):** Writes `out/sae_cache_<preset>.pt` (or `out/sae_cache_<preset>_l<layer>.pt`), keeping `W_dec` rows (`float16`) only for features firing in `>= 2` stanzas so Stage 3 never loads the LLM or SAE.

### Stage 3 — `src/poet_brain/circuit.py`

`build_star_chart` (L465) turns the raw cache into a `StarChartGraph` in three steps:

1. **Differential filter (L503–534):** Drops any neuron that fires in `< 4` stanzas, `< 3` distinct poems (`min_poems = 3`), `> 25%` of stanzas (`max_poem_rate = 0.25`), or `> 8%` of baseline prose (`max_base_rate = 0.08`). Also runs `_is_content_feature` (L385), which rejects neurons whose top exemplars are >55% punctuation or words in `BORING_TOKENS` (L17–306). Surviving neurons are ranked by:

   ```python
   act_lift = log2((poem_mean + 1e-3) / (base_mean + 1e-3))
   rate_lift = log2((poem_rate + 0.004) / (base_rate + 0.004))
   score = act_lift + 0.65 * rate_lift + 0.38 * log2(distinct_poems)
   ```

   The top `n_hubs = 126` become `FeatureHub` nodes. When the preset has a `neuronpedia_id`, `fetch_neuronpedia_labels` (L417) queries and caches human descriptions in `out/neuronpedia_labels.json`.

2. **Constellation clustering (L546–616):** Concatenates each hub's unit-normed decoder vector `W_dec` (weight `sqrt(0.60)`) with its unit-normed firing profile across the 492 stanzas (weight `sqrt(0.40)`), then runs `AgglomerativeClustering(n_clusters=7, linkage="ward")` (L557). Clusters are re-indexed by size and ordered around a ring by greedy centroid cosine similarity (`ring_order`, L594–600).

3. **2-stage layout (L618–742):**
   - **Hubs (L622–660):** Anchors the 7 cluster centroids on an ellipse (`radii_x = 4.35`, `radii_y = 3.45`) and runs 300 iterations of anchor pull (`0.095`), intra/cross-cluster similarity springs (rest length `1.35`), and inverse-square + hard-floor repulsion (`dist < 0.62`, L651).
   - **Stanzas (L662–742):** Wires each stanza to its top `top_k_edges = 4` firing hubs (normalized weights), seeds it near their weighted barycenter, and runs 200 iterations of hub barycenter pull (`0.26`, L714), sequential in-poem backbone springs (`0.11`, rest length `0.42`, L720, adapted from `sloppy-feelings`), stanza-stanza repulsion (`dist < 0.34`, L726), and hub clearance (`dist < 0.32`, L733).

### Stage 4 — `src/poet_brain/render.py`

Draws everything directly in Matplotlib (`Agg` backend, 260 DPI) plus one static HTML canvas:

- **Palettes (L22–40):** Two 7-color lists drawn from Sanzo Wada's *A Dictionary of Color Combinations* (`SANZO_DARK_PIGMENTS` on `#0E1019`, `SANZO_PAPER_PIGMENTS` on `#F6EFE0`).
- **Curves (`_quad_bezier`, L43):** Every edge is a 18–24 point quadratic Bézier with fixed perpendicular offset `bend = ±0.12`, batched into a Matplotlib `LineCollection`.
- **Whole-brain print (`render_whole_brain`, L175):** Layers in z-order: soft nebula discs (`scatter` at `s=18000` / `7800`) → random dust specks → bipartite filaments → faint in-poem backbone arcs → stanza dots (size from `sqrt(n_lines)`, hollow halo ring when `n_gaps > 0`) → multi-ring hub stars → collision-checked hub labels (`_place_non_overlapping_labels`, L64).
- **Single-poem trace (`render_poem_glow`, L398):** Draws the full brain ghosted at 6–16% opacity, lights the poem's stanzas as numbered focal circles joined by a spine (`1 → 2 → …`), lights its firing hubs with glow passes, and adds dashed filaments to up to 24 resonant sibling stanzas from other poems.
- **Interactive explorer (`write_interactive_html`, L1110):** Embeds the solved `StarChartGraph` JSON into `INTERACTIVE_HTML_TEMPLATE` (L670) for live poem selection and click-to-inspect in a browser.

---

## Where to re-engineer to make it prettier

Stages 1 and 2 (`corpus.py` and `extract.py`) do not need to change to fix the art. Every visual weakness in the current renders traces to four specific mechanisms in `circuit.py` and `render.py`:

| Defect visible in `out/*.png` | Exact cause in code | Re-engineering fix |
|---|---|---|
| **One giant red blob (`62` hubs) and two tiny orphan clusters (`3–4` hubs)** | Ward linkage on 2,540-D `[W_dec, co_firing]` (`circuit.py:554-558`) still lumps half the sensory vocabulary together; placing all 7 lobes on equal ellipse arcs (`circuit.py:623-632`) exaggerates the skew. | Reduce `joint_feats` via PCA/UMAP first (e.g. 12–16 dims) and use balanced clustering (constrained KMeans or spectral clustering on a mutual k-NN graph), or drop forced radial lobes and lay out the hub similarity graph directly with UMAP / ForceAtlas2 / Kamada-Kawai. |
| **Stanzas clump in the empty center; poems shred (`same_poem_nn_share = 5.2%`)** | Pulling stanzas toward the barycenter of 4 hubs spread around an outer ring (`circuit.py:713-714`) averages opposing hubs straight into `(0, 0)` and overpowers the `0.11` in-poem backbone (`circuit.py:720`). | Keep stanzas near their dominant hub (or place hubs *inside* a joint bipartite layout instead of on an outer ring), raise the in-poem backbone weight, or try `sloppy-feelings`'s Verlet/Euler physics (`evolve_system`) driven by sparse SAE cosine similarity instead of MiniLM. |
| **Matplotlib "plot" feel: uniform dots, spaghetti edges, unlabeled dense regions** | `render.py` uses `plt.scatter` circles, fixed `bend=±0.12` unbundled edges (`render.py:43-52`), and a greedy axis-aligned box test (`render.py:64-133`) that silently drops labels in dense lobes. | Replace `render.py` with either (a) **edge bundling** (hierarchical or force-directed bundling so filaments flow in luminous rivers between constellations), (b) organic ink/watercolor rendering via **Cairo / SVG / HTML5 Canvas** (borrowing `sloppy-feelings/visualize_system.py`'s organic blot + double-stroke hand-drawn Bézier curves), and (c) curved perimeter or leader-line callouts for hubs. |
| **Noisy hub glosses (`thank`, `mark / molly / dorozenski`)** | `qwen3` lacks Neuronpedia descriptions, so `_clean_peak_word` (`circuit.py:363`) guesses a gloss from top subword tokens; proper names and conversational words survive `BORING_TOKENS`. | Unlock `google/gemma-2-2b` (`--preset gemma2 --layer 20` and `--layer 22`) to pull real Neuronpedia concept descriptions, and/or filter proper-noun-only features (capitalized in >70% of exemplars) in `_is_content_feature`. |

### Suggested re-engineering boundary

Keep `out/sae_cache_*.pt` as the frozen contract and split `circuit.py` into two clean modules before touching the renderer:

1. **`features.py` (signal):** Differential scoring, stopword/proper-noun filtering, Neuronpedia/exemplar labeling, and thematic clustering — testable purely on numbers without drawing pixels.
2. **`layout.py` (geometry):** Takes hubs + stanza weights and outputs `(x, y)` coordinates plus quality metrics (cluster balance, edge crossings, `same_poem_nn_share`, label clearance).
3. **`render.py` (art):** Consumes a serialized JSON/dataclass scene description; lets you swap Matplotlib for Cairo, SVG, or a high-res headless HTML5 Canvas export without touching feature math.
