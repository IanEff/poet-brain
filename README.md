# poet-brain

Pretrained sparse autoencoder (SAE) feature extractor and constellation renderer over Lauren Ireland's 207 poems (`data/poems/`, 492 stanzas). Runs frozen base causal language models via `transformers` and `sae-lens`, diffs stanza firing rates against 450 `wikitext-2-raw-v1` prose passages to drop generic syntax neurons, and draws bipartite star charts in `out/`. It does not train an SAE or update model weights; `src/poet_brain/main.py` and `sae.py` are leftover GPT-2 small experiments and are unused by the CLI.

Double-spaced stanza detection (`parse_poem_stanzas`), metadata parsing from `SOURCES.tsv`, and sequential in-poem stanza springs come from `sloppy-feelings` (from which `data/poems/` was copied at commit `e25cec5`). Unlike `sloppy-feelings`, each poem runs whole with line breaks and internal caesura gaps (`n_gaps`) intact before max-pooling SAE activations over each stanza's token span. Constellation palettes are taken from Sanzo Wada's *A Dictionary of Color Combinations*.

## Setup

Requires Python 3.13 (`.python-version`) and [uv](https://docs.astral.sh/uv/). With `direnv`, `cd` into the repo; otherwise:

```bash
uv sync
```

## Usage

```bash
# Default run: Qwen3-1.7B-Base + Qwen Scope layer 21 (ungated)
uv run poet-brain

# Render single-poem activation traces from the cached tensor (~3s on CPU)
uv run poet-brain --poem anxiety --poem virginia-beach

# Gemma 2 2B + Gemma Scope (requires Hugging Face login + license accepted on google/gemma-2-2b)
uv run poet-brain --preset gemma2 --layer 20
uv run poet-brain --preset gemma2 --layer 22

# Force re-extraction or tune graph size
uv run poet-brain --hubs 126 --clusters 7 --out-dir out --force-extract
```

First extraction downloads model + SAE weights and runs ~2.5 minutes on an M1 Max (`mps`), saving `out/sae_cache_<preset>.pt` (or `out/sae_cache_<preset>_l<layer>.pt` when `--layer` overrides the preset default). Subsequent runs skip `torch` inference and re-solve the circuit and plots from cache in a few seconds.

### Presets

| Preset | Base model | `sae-lens` release / ID | Default layer | Notes |
|---|---|---|---|---|
| `qwen3` | `Qwen/Qwen3-1.7B-Base` | `qwen-scope-3-1.7b-base-w32k-l50` / `layer21` | 21 | Default. Ungated; labels hubs from top-firing poem words. |
| `gemma2` | `google/gemma-2-2b` | `gemma-scope-2b-pt-res-canonical` / `layer_20/width_16k/canonical` | 20 | Gated on Hugging Face (`hf auth login`); pulls Neuronpedia labels. |
| `qwen2.5` | `Qwen/Qwen2.5-7B-Instruct` | `qwen2.5-7b-instruct-andyrdt` / `resid_post_layer_19_trainer_1` | 19 | Ungated (~15 GB bf16); pulls Neuronpedia labels. |

### Outputs (`out/`, gitignored)

| File | Contents |
|---|---|
| `sae_cache_*.pt` | Cached `[492 × d_sae]` poem tensor, `[450 × d_sae]` baseline tensor, active `W_dec` rows, and top token exemplars. |
| `star-chart-dark.png` | Whole-corpus bipartite print on dark ground (`126` feature hubs, `492` stanzas, `7` Ward-clustered constellations). |
| `star-chart-paper.png` | Same layout on warm paper ground. |
| `star-chart.html` | Self-contained HTML5 Canvas explorer for inspecting individual hubs, stanzas, and all 207 poems. |
| `glow-<poem>.png` | Single-poem trace over the dimmed brain map, lighting active hubs, stanza trajectory, and resonant sibling poems. |

## Docs

- [docs/pipeline.md](docs/pipeline.md) — stage-by-stage walkthrough of `src/poet_brain/`, exact cache shapes, and the layout/rendering seams to re-engineer.

## Checks

```bash
task test  # pytest + coverage
task ci    # lock-check -> fmt-check -> lint -> typecheck -> test -> build
task fmt   # ruff check --fix + ruff format
```

`task ci` currently fails `lint` and `typecheck` on the two retired GPT-2 files (`sae.py` and `src/poet_brain/main.py`); the active package modules and `tests/` pass `ruff`, `ty`, and `pytest`.

---

Ian Furst (ian.furst@gmail.com)
