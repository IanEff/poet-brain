"""Stage 2: Frozen causal-LM + pretrained SAE activation extractor with stanza-span pooling."""

from __future__ import annotations

import heapq
import time
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any

import torch
from sae_lens import SAE
from transformers import AutoModelForCausalLM, AutoTokenizer

from poet_brain.corpus import load_baseline_passages, load_corpus


@dataclass(frozen=True)
class ModelPreset:
    """Configuration for a base causal LM and matching pretrained residual-stream SAE."""

    name: str
    model_name: str
    sae_release: str
    sae_id: str
    layer: int
    neuronpedia_id: str | None
    max_length: int = 1024


PRESETS: dict[str, ModelPreset] = {
    "qwen3": ModelPreset(
        name="qwen3",
        model_name="Qwen/Qwen3-1.7B-Base",
        sae_release="qwen-scope-3-1.7b-base-w32k-l50",
        sae_id="layer21",
        layer=21,
        neuronpedia_id=None,
    ),
    "gemma2": ModelPreset(
        name="gemma2",
        model_name="google/gemma-2-2b",
        sae_release="gemma-scope-2b-pt-res-canonical",
        sae_id="layer_20/width_16k/canonical",
        layer=20,
        neuronpedia_id="gemma-2-2b/20-gemmascope-res-16k",
    ),
    "qwen2.5": ModelPreset(
        name="qwen2.5",
        model_name="Qwen/Qwen2.5-7B-Instruct",
        sae_release="qwen2.5-7b-instruct-andyrdt",
        sae_id="resid_post_layer_19_trainer_1",
        layer=19,
        neuronpedia_id="qwen2.5-7b-it/19-resid-post-aa",
    ),
}


def resolve_preset(preset_name: str, layer: int | None = None) -> ModelPreset:
    """Resolve a preset and optionally override its target transformer layer."""
    if preset_name not in PRESETS:
        raise ValueError(f"Unknown preset {preset_name!r}; choose from {sorted(PRESETS)}")
    preset = PRESETS[preset_name]
    if layer is None or layer == preset.layer:
        return preset
    if preset_name == "gemma2":
        return replace(
            preset,
            layer=layer,
            sae_id=f"layer_{layer}/width_16k/canonical",
            neuronpedia_id=f"gemma-2-2b/{layer}-gemmascope-res-16k",
        )
    if preset_name == "qwen3":
        return replace(preset, layer=layer, sae_id=f"layer{layer}")
    if preset_name == "qwen2.5":
        return replace(
            preset,
            layer=layer,
            sae_id=f"resid_post_layer_{layer}_trainer_1",
            neuronpedia_id=f"qwen2.5-7b-it/{layer}-resid-post-aa",
        )
    return replace(preset, layer=layer)


def _pick_device() -> str:
    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


def _tokenize_with_bos(
    text: str,
    tokenizer: Any,
    bos_id: int,
    max_length: int,
) -> tuple[list[int], list[tuple[int, int]]]:
    """Tokenize with character offsets and guarantee a single leading BOS/sink token at index 0."""
    enc = tokenizer(
        text,
        return_offsets_mapping=True,
        add_special_tokens=True,
        truncation=True,
        max_length=max_length - 1,
    )
    ids: list[int] = list(enc["input_ids"])
    offsets: list[tuple[int, int]] = [tuple(o) for o in enc["offset_mapping"]]

    if not ids or ids[0] != bos_id:
        ids = [bos_id] + ids
        offsets = [(0, 0)] + offsets

    return ids[:max_length], offsets[:max_length]


def extract_activations(
    preset_name: str = "qwen3",
    layer: int | None = None,
    poems_dir: Path = Path("data/poems"),
    cache_path: Path | None = None,
    n_baseline: int = 450,
    force: bool = False,
) -> dict[str, Any]:
    """Run whole-poem causal forward passes, pool SAE activations per stanza, and cache to disk."""
    preset = resolve_preset(preset_name, layer=layer)
    if cache_path is None:
        default_cache = Path(f"out/sae_cache_{preset.name}.pt")
        if layer is None and default_cache.exists():
            cache_path = default_cache
        else:
            cache_path = Path(f"out/sae_cache_{preset.name}_l{preset.layer}.pt")
            if (
                default_cache.exists()
                and preset.layer == PRESETS[preset_name].layer
                and not cache_path.exists()
            ):
                cache_path = default_cache

    if cache_path.exists() and not force:
        return torch.load(cache_path, map_location="cpu", weights_only=False)

    t0 = time.perf_counter()
    device = _pick_device()
    dtype = torch.bfloat16 if device in {"mps", "cuda"} else torch.float32

    poems, stanzas = load_corpus(poems_dir)
    baseline_texts = load_baseline_passages(n_passages=n_baseline)

    print(f"[stage 2] Loading {preset.model_name} ({dtype}) on {device}...")
    tokenizer: Any = AutoTokenizer.from_pretrained(preset.model_name)
    model: Any = AutoModelForCausalLM.from_pretrained(preset.model_name, dtype=dtype)
    model = model.to(device).eval()

    bos_id = tokenizer.bos_token_id
    if bos_id is None:
        bos_id = int(model.config.bos_token_id)

    print(f"[stage 2] Loading SAE {preset.sae_release} / {preset.sae_id}...")
    sae = SAE.from_pretrained(preset.sae_release, preset.sae_id, device=device)
    sae.eval()
    d_sae = int(sae.cfg.d_sae)

    poem_acts = torch.zeros((len(stanzas), d_sae), dtype=torch.float32)
    base_acts = torch.zeros((len(baseline_texts), d_sae), dtype=torch.float32)

    # Min-heaps of top-6 exemplars per feature: (val, stanza_id, poem, tok_str, snippet)
    top_heaps: dict[int, list[tuple[float, int, str, str, str]]] = {}

    print(
        f"[stage 2] Encoding {len(poems)} poems ({len(stanzas)} stanzas) at layer {preset.layer}..."
    )
    with torch.no_grad():
        for p_idx, poem in enumerate(poems):
            ids, offsets = _tokenize_with_bos(poem.full_text, tokenizer, bos_id, preset.max_length)
            input_ids = torch.tensor([ids], dtype=torch.long, device=device)

            out = model(input_ids=input_ids, output_hidden_states=True)
            # hidden_states[0] is embeddings; hidden_states[L + 1] is block L resid_post
            acts = out.hidden_states[preset.layer + 1][0].float()
            feats = sae.encode(acts).cpu()  # [T, d_sae]

            decoded_toks = [tokenizer.decode([tid]) for tid in ids]

            for stanza in poem.stanzas:
                tok_positions = [
                    t
                    for t in range(1, len(ids))
                    if offsets[t][1] > stanza.char_start and offsets[t][0] < stanza.char_end
                ]
                if not tok_positions:
                    continue

                span_feats = feats[tok_positions]  # [T_span, d_sae]
                max_vals, rel_idx = span_feats.max(dim=0)
                poem_acts[stanza.stanza_id] = max_vals

                nz = torch.nonzero(max_vals > 0, as_tuple=False).flatten().tolist()
                for fid in nz:
                    val = float(max_vals[fid])
                    heap = top_heaps.get(fid)
                    if heap is not None and len(heap) >= 6 and val <= heap[0][0]:
                        continue
                    abs_pos = tok_positions[int(rel_idx[fid])]
                    tok_str = decoded_toks[abs_pos]
                    lo = max(1, abs_pos - 4)
                    hi = min(len(ids), abs_pos + 5)
                    snippet = "".join(decoded_toks[lo:hi]).replace("\n", " / ")
                    entry = (val, stanza.stanza_id, poem.poem, tok_str, snippet)
                    if heap is None:
                        top_heaps[fid] = [entry]
                    elif len(heap) < 6:
                        heapq.heappush(heap, entry)
                    else:
                        heapq.heapreplace(heap, entry)

            if (p_idx + 1) % 50 == 0 or (p_idx + 1) == len(poems):
                print(f"  poems: {p_idx + 1}/{len(poems)}")

        print(f"[stage 2] Encoding {len(baseline_texts)} baseline English prose passages...")
        for b_idx, b_text in enumerate(baseline_texts):
            ids, _ = _tokenize_with_bos(b_text, tokenizer, bos_id, preset.max_length)
            if len(ids) <= 1:
                continue
            input_ids = torch.tensor([ids], dtype=torch.long, device=device)
            out = model(input_ids=input_ids, output_hidden_states=True)
            acts = out.hidden_states[preset.layer + 1][0].float()
            feats = sae.encode(acts)[1:].cpu()
            if feats.shape[0] > 0:
                base_acts[b_idx] = feats.max(dim=0).values
            if (b_idx + 1) % 150 == 0 or (b_idx + 1) == len(baseline_texts):
                print(f"  baseline: {b_idx + 1}/{len(baseline_texts)}")

    # Keep decoder vectors for all features firing in >= 2 stanzas so Stage 3 needs no SAE reload
    active_mask = (poem_acts > 0).sum(dim=0) >= 2
    active_ids = torch.nonzero(active_mask, as_tuple=False).flatten().cpu()
    active_w_dec = sae.W_dec[active_ids.to(sae.W_dec.device)].detach().cpu().half()

    active_set = set(active_ids.tolist())
    exemplars: dict[int, list[dict[str, Any]]] = {}
    for fid in active_set:
        heap = top_heaps.get(fid, [])
        ranked = sorted(heap, key=lambda x: x[0], reverse=True)
        exemplars[fid] = [
            {
                "val": round(v, 2),
                "stanza_id": sid,
                "poem": p_slug,
                "token": t_str,
                "snippet": snip,
            }
            for v, sid, p_slug, t_str, snip in ranked
        ]

    payload: dict[str, Any] = {
        "preset": preset.name,
        "model_name": preset.model_name,
        "sae_release": preset.sae_release,
        "sae_id": preset.sae_id,
        "layer": preset.layer,
        "neuronpedia_id": preset.neuronpedia_id,
        "poem_acts": poem_acts,
        "base_acts": base_acts,
        "active_feature_ids": active_ids,
        "active_w_dec": active_w_dec,
        "stanzas": [asdict(s) for s in stanzas],
        "exemplars": exemplars,
    }

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, cache_path)
    elapsed = time.perf_counter() - t0
    print(
        f"[stage 2] Saved {cache_path} in {elapsed:.1f}s "
        f"({len(active_ids)} features active in >=2 stanzas)."
    )
    return payload
