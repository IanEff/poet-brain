"""Stage 3: Differential 'Lauren Circuit' filter, balanced Ward clustering, and bipartite layout."""

from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import requests
from sklearn.cluster import AgglomerativeClustering

PUNCT_OR_SPACE_RE = re.compile(r"^[\s\W_]+$")
BORING_TOKENS = {
    "a",
    "about",
    "above",
    "after",
    "again",
    "all",
    "almost",
    "already",
    "also",
    "always",
    "am",
    "an",
    "and",
    "another",
    "any",
    "anyone",
    "anything",
    "anywhere",
    "are",
    "around",
    "as",
    "at",
    "away",
    "back",
    "be",
    "because",
    "been",
    "before",
    "being",
    "between",
    "both",
    "but",
    "by",
    "came",
    "can",
    "cannot",
    "come",
    "could",
    "couldn",
    "did",
    "didn",
    "do",
    "does",
    "doesn",
    "doing",
    "don",
    "done",
    "down",
    "each",
    "either",
    "else",
    "enough",
    "even",
    "ever",
    "every",
    "everyone",
    "everything",
    "everywhere",
    "few",
    "find",
    "first",
    "for",
    "found",
    "from",
    "get",
    "gets",
    "getting",
    "give",
    "go",
    "goes",
    "going",
    "gone",
    "got",
    "had",
    "half",
    "happen",
    "happened",
    "has",
    "have",
    "having",
    "he",
    "her",
    "here",
    "hers",
    "herself",
    "him",
    "himself",
    "his",
    "how",
    "if",
    "in",
    "inside",
    "into",
    "is",
    "isn",
    "it",
    "its",
    "itself",
    "just",
    "keep",
    "kept",
    "kind",
    "knew",
    "know",
    "knows",
    "last",
    "left",
    "let",
    "like",
    "little",
    "ll",
    "look",
    "looked",
    "looking",
    "looks",
    "lot",
    "made",
    "make",
    "makes",
    "making",
    "many",
    "may",
    "maybe",
    "me",
    "mean",
    "means",
    "might",
    "mine",
    "more",
    "most",
    "much",
    "must",
    "my",
    "myself",
    "never",
    "next",
    "no",
    "nobody",
    "none",
    "nor",
    "not",
    "nothing",
    "now",
    "nowhere",
    "of",
    "off",
    "often",
    "oh",
    "ok",
    "okay",
    "on",
    "once",
    "one",
    "ones",
    "only",
    "onto",
    "or",
    "other",
    "others",
    "ought",
    "our",
    "ours",
    "ourselves",
    "out",
    "outside",
    "over",
    "own",
    "part",
    "perhaps",
    "please",
    "put",
    "quite",
    "rather",
    "re",
    "real",
    "really",
    "right",
    "said",
    "same",
    "saw",
    "say",
    "saying",
    "says",
    "see",
    "seem",
    "seemed",
    "seems",
    "seen",
    "she",
    "should",
    "shouldn",
    "since",
    "so",
    "some",
    "somebody",
    "someone",
    "something",
    "sometimes",
    "somewhere",
    "still",
    "such",
    "sure",
    "take",
    "taken",
    "takes",
    "taking",
    "tell",
    "than",
    "that",
    "the",
    "their",
    "theirs",
    "them",
    "themselves",
    "then",
    "there",
    "these",
    "they",
    "thing",
    "things",
    "think",
    "thinking",
    "this",
    "those",
    "though",
    "thought",
    "through",
    "thus",
    "to",
    "together",
    "told",
    "too",
    "took",
    "toward",
    "towards",
    "tried",
    "try",
    "trying",
    "two",
    "under",
    "until",
    "up",
    "upon",
    "us",
    "use",
    "used",
    "ve",
    "very",
    "want",
    "wanted",
    "wants",
    "was",
    "wasn",
    "way",
    "ways",
    "we",
    "well",
    "went",
    "were",
    "weren",
    "what",
    "whatever",
    "when",
    "where",
    "whether",
    "which",
    "while",
    "who",
    "whole",
    "whom",
    "whose",
    "why",
    "will",
    "with",
    "within",
    "without",
    "won",
    "would",
    "wouldn",
    "yeah",
    "yes",
    "yet",
    "you",
    "your",
    "yours",
    "yourself",
    "yourselves",
}


@dataclass
class FeatureHub:
    """A signature SAE feature direction distinctively active in Lauren's poetry."""

    hub_idx: int
    feature_id: int
    cluster_id: int
    score: float
    poem_rate: float
    base_rate: float
    n_stanzas: int
    n_poems: int
    label: str
    neuronpedia_desc: str | None
    top_words: list[str]
    exemplars: list[dict[str, Any]]
    x: float = 0.0
    y: float = 0.0


@dataclass
class StanzaNode:
    """A stanza positioned within the bipartite neural constellation."""

    stanza_id: int
    poem: str
    title: str
    stanza_idx: int
    n_stanzas: int
    text: str
    n_lines: int
    n_gaps: int
    book: str
    year: int | None
    place: str | None
    is_ritual: bool
    cluster_id: int
    top_hubs: list[tuple[int, float]]  # (hub_idx, normalized_weight)
    x: float = 0.0
    y: float = 0.0


@dataclass
class StarChartGraph:
    """Complete solved Star Chart: feature hubs, stanza nodes, edges, and cluster summaries."""

    preset: str
    model_name: str
    sae_id: str
    hubs: list[FeatureHub]
    stanzas: list[StanzaNode]
    cluster_names: dict[int, str]
    same_poem_nn_share: float


def _clean_peak_word(token_str: str, snippet: str) -> str:
    """Resolve a subword token against its context snippet into a clean, whole content word."""
    cleaned = token_str.strip()
    if not cleaned or PUNCT_OR_SPACE_RE.match(cleaned):
        return ""
    low = cleaned.lower().strip(".,;:!?\"'()-—[]/_")
    if not low or not any(ch.isalpha() for ch in low):
        return ""

    words = [w.lower().strip("'") for w in re.findall(r"[A-Za-z']{3,}", snippet)]
    # Exact whole-word match first
    for w in words:
        if w == low and len(w) >= 3:
            return w
    # Prefix / suffix subword match to recover complete word (avoids 'pir' from 'vampire'/'spirit')
    if len(low) >= 2:
        for w in words:
            if (w.startswith(low) or w.endswith(low) or low in w) and 3 <= len(w) <= len(low) + 7:
                return w
    return low if (len(low) >= 4 and low.isalpha()) else ""


def _is_content_feature(exemplars: list[dict[str, Any]]) -> tuple[bool, list[str]]:
    """Verify a feature fires on substantive poetic vocabulary, not glue/punctuation."""
    if not exemplars:
        return False, []
    punct_hits = 0
    stop_hits = 0
    words: list[str] = []
    seen: set[str] = set()
    for ex in exemplars:
        tok = str(ex.get("token", ""))
        snip = str(ex.get("snippet", ""))
        if not tok.strip() or PUNCT_OR_SPACE_RE.match(tok.strip()):
            punct_hits += 1
            continue
        raw_low = tok.strip().lower().strip(".,;:!?\"'()-—")
        if raw_low in BORING_TOKENS:
            stop_hits += 1
            continue
        w = _clean_peak_word(tok, snip)
        if not w or w in BORING_TOKENS:
            stop_hits += 1
            continue
        if w not in seen:
            seen.add(w)
            words.append(w)

    # Require genuine content words and reject punctuation/stopword-dominated neurons
    if (punct_hits + stop_hits) > len(exemplars) * 0.55 or len(words) == 0:
        return False, []
    return True, words[:4]


def fetch_neuronpedia_labels(
    neuronpedia_id: str | None,
    feature_ids: list[int],
    cache_path: Path,
) -> dict[int, str]:
    """Fetch feature descriptions from Neuronpedia API when available, cached locally."""
    if not neuronpedia_id:
        return {}

    cached: dict[str, str] = {}
    if cache_path.exists():
        try:
            cached = json.loads(cache_path.read_text(encoding="utf-8"))
        except Exception:
            cached = {}

    model_slug, layer_slug = neuronpedia_id.split("/", 1)
    result: dict[int, str] = {}
    updated = False

    for fid in feature_ids:
        key = f"{neuronpedia_id}/{fid}"
        if key in cached:
            if cached[key]:
                result[fid] = cached[key]
            continue
        url = f"https://www.neuronpedia.org/api/feature/{model_slug}/{layer_slug}/{fid}"
        try:
            resp = requests.get(url, timeout=4.0)
            if resp.status_code == 200:
                payload = resp.json()
                explanations = payload.get("explanations") or []
                desc = ""
                if explanations and isinstance(explanations[0], dict):
                    desc = str(explanations[0].get("description", "")).strip()
                cached[key] = desc
                updated = True
                if desc:
                    result[fid] = desc
        except Exception:
            break

    if updated:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        cache_path.write_text(json.dumps(cached, indent=2), encoding="utf-8")
    return result


def build_star_chart(
    cache_data: dict[str, Any],
    n_hubs: int = 126,
    n_clusters: int = 7,
    top_k_edges: int = 4,
    min_poems: int = 3,
    max_poem_rate: float = 0.25,
    max_base_rate: float = 0.08,
    neuronpedia_cache: Path = Path("out/neuronpedia_labels.json"),
    seed: int = 42,
) -> StarChartGraph:
    """Filter differential Lauren features, cluster with Ward linkage, and solve 2D layout."""
    poem_acts: np.ndarray = cache_data["poem_acts"].float().numpy()  # [S, F]
    base_acts: np.ndarray = cache_data["base_acts"].float().numpy()  # [B, F]
    stanza_meta: list[dict[str, Any]] = cache_data["stanzas"]
    active_ids: np.ndarray = cache_data["active_feature_ids"].numpy()  # [A]
    active_w_dec: np.ndarray = cache_data["active_w_dec"].float().numpy()  # [A, D]
    exemplars_by_feat: dict[int, list[dict[str, Any]]] = cache_data["exemplars"]

    n_stanzas = poem_acts.shape[0]
    n_base = base_acts.shape[0]
    poem_names = [m["poem"] for m in stanza_meta]

    active_lookup = {int(fid): idx for idx, fid in enumerate(active_ids)}

    poem_firing = poem_acts > 0
    base_firing = base_acts > 0
    poem_counts = poem_firing.sum(axis=0)
    base_counts = base_firing.sum(axis=0)
    poem_rates = poem_counts / max(n_stanzas, 1)
    base_rates = base_counts / max(n_base, 1)

    poem_means = poem_acts.mean(axis=0)
    base_means = base_acts.mean(axis=0)

    eps = 1e-3
    candidates: list[tuple[float, int, int, int, list[str]]] = []

    for fid_int in active_lookup:
        c_p = int(poem_counts[fid_int])
        if c_p < min(4, n_stanzas // 3):
            continue
        r_p = float(poem_rates[fid_int])
        r_b = float(base_rates[fid_int])
        if r_p > max_poem_rate or r_b > max_base_rate:
            continue

        fired_stanzas = np.flatnonzero(poem_firing[:, fid_int])
        distinct_poems = len({poem_names[s] for s in fired_stanzas})
        if distinct_poems < min_poems:
            continue

        exs = exemplars_by_feat.get(fid_int) or exemplars_by_feat.get(str(fid_int), [])  # type: ignore[arg-type]
        ok, top_words = _is_content_feature(exs)
        if not ok:
            continue

        act_lift = math.log2(
            (float(poem_means[fid_int]) + eps) / (float(base_means[fid_int]) + eps)
        )
        rate_lift = math.log2((r_p + 0.004) / (r_b + 0.004))
        bridge_bonus = 0.38 * math.log2(distinct_poems)
        score = act_lift + 0.65 * rate_lift + bridge_bonus
        if score <= 0.5:
            continue

        candidates.append((score, fid_int, c_p, distinct_poems, top_words))

    candidates.sort(key=lambda t: t[0], reverse=True)
    chosen = candidates[:n_hubs]
    if len(chosen) < n_clusters:
        raise RuntimeError(f"Only {len(chosen)} features survived filtering; relax thresholds.")

    chosen_fids = [t[1] for t in chosen]
    np_labels = fetch_neuronpedia_labels(
        cache_data.get("neuronpedia_id"),
        chosen_fids,
        neuronpedia_cache,
    )

    # Joint semantic feature representation: SAE decoder direction + stanza co-activation profile
    dec_vecs = np.stack([active_w_dec[active_lookup[fid]] for fid in chosen_fids], axis=0)
    dec_unit = dec_vecs / np.maximum(np.linalg.norm(dec_vecs, axis=1, keepdims=True), 1e-8)

    sub_acts = poem_acts[:, chosen_fids]  # [S, H]
    sub_norm = sub_acts / np.maximum(sub_acts.max(axis=0, keepdims=True), 1e-8)
    co_unit = sub_norm.T / np.maximum(np.linalg.norm(sub_norm.T, axis=1, keepdims=True), 1e-8)

    # Ward clustering on combined unit vectors prevents single-cluster chaining
    joint_feats = np.hstack([np.sqrt(0.60) * dec_unit, np.sqrt(0.40) * co_unit])
    sim_matrix = joint_feats @ joint_feats.T

    clustering = AgglomerativeClustering(n_clusters=n_clusters, linkage="ward")
    raw_clusters = clustering.fit_predict(joint_feats)

    counts_by_c = sorted(range(n_clusters), key=lambda c: -int((raw_clusters == c).sum()))
    remap = {old: new for new, old in enumerate(counts_by_c)}
    hub_clusters = np.array([remap[int(c)] for c in raw_clusters], dtype=int)

    hubs: list[FeatureHub] = []
    for h_idx, (score, fid, c_p, n_p, top_words) in enumerate(chosen):
        exs = exemplars_by_feat.get(fid) or exemplars_by_feat.get(str(fid), [])  # type: ignore[arg-type]
        np_desc = np_labels.get(fid)
        word_gloss = " · ".join(top_words[:3])
        label = word_gloss if not np_desc else f"{word_gloss} ({np_desc[:36]})"
        hubs.append(
            FeatureHub(
                hub_idx=h_idx,
                feature_id=fid,
                cluster_id=int(hub_clusters[h_idx]),
                score=round(score, 3),
                poem_rate=round(float(poem_rates[fid]), 4),
                base_rate=round(float(base_rates[fid]), 4),
                n_stanzas=c_p,
                n_poems=n_p,
                label=label,
                neuronpedia_desc=np_desc,
                top_words=top_words,
                exemplars=exs,
            )
        )

    # Order the 7 constellations around the ring by semantic similarity
    centroids = np.zeros((n_clusters, joint_feats.shape[1]), dtype=float)
    for c_id in range(n_clusters):
        mask = hub_clusters == c_id
        c_vec = joint_feats[mask].mean(axis=0)
        centroids[c_id] = c_vec / max(float(np.linalg.norm(c_vec)), 1e-8)

    ring_order = [0]
    remaining = set(range(1, n_clusters))
    while remaining:
        last_c = ring_order[-1]
        nxt = max(remaining, key=lambda c: float(centroids[last_c] @ centroids[c]))
        ring_order.append(nxt)
        remaining.remove(nxt)

    cluster_names: dict[int, str] = {}
    used_legend_words: set[str] = set()
    for c_id in range(n_clusters):
        c_words: list[str] = []
        for h in hubs:
            if h.cluster_id == c_id:
                for w in h.top_words[:2]:
                    if w not in c_words and w not in used_legend_words:
                        c_words.append(w)
                        used_legend_words.add(w)
                    if len(c_words) >= 4:
                        break
            if len(c_words) >= 4:
                break
        cluster_names[c_id] = " / ".join(c_words[:4]) if c_words else f"Constellation {c_id + 1}"

    # --- 2-Stage Celestial Star Chart Layout ---
    rng = np.random.default_rng(seed)
    n_h = len(hubs)

    # Place constellations around an organic celestial ellipse ordered by semantic adjacency
    angles = np.linspace(0, 2 * np.pi, n_clusters, endpoint=False) + 0.32
    # Slight radial variation gives an organic brain/nebula silhouette rather than a rigid clock
    radii_x = 4.35 * (1.0 + 0.08 * np.cos(2 * angles))
    radii_y = 3.45 * (1.0 + 0.08 * np.sin(3 * angles))
    lobe_centers = np.zeros((n_clusters, 2), dtype=float)
    for slot_i, c_id in enumerate(ring_order):
        lobe_centers[c_id] = [
            radii_x[slot_i] * np.cos(angles[slot_i]),
            radii_y[slot_i] * np.sin(angles[slot_i]),
        ]

    hub_pos = np.zeros((n_h, 2), dtype=float)
    for h_idx, h in enumerate(hubs):
        hub_pos[h_idx] = lobe_centers[h.cluster_id] + rng.normal(scale=0.85, size=2)

    sim_pos = np.clip(sim_matrix, 0.0, 1.0)
    np.fill_diagonal(sim_pos, 0.0)
    same_c = hub_clusters[:, None] == hub_clusters[None, :]

    for _ in range(300):
        diff = hub_pos[:, None, :] - hub_pos[None, :, :]
        dist = np.maximum(np.linalg.norm(diff, axis=-1), 1e-4)
        unit = diff / dist[..., None]

        anchor_pull = 0.095 * (lobe_centers[hub_clusters] - hub_pos)
        spring_w = np.where(same_c, 0.06 + 0.22 * sim_pos, 0.14 * np.maximum(sim_pos - 0.16, 0.0))
        spring_f = -(spring_w * (dist - 1.35))[..., None] * unit
        # Crisp repulsion + hard minimum spacing so hub stars never clump into a meatball
        rep_mag = 0.42 / (dist**2 + 0.10) + np.where(dist < 0.62, 1.6 * (0.62 - dist), 0.0)
        np.fill_diagonal(rep_mag, 0.0)
        rep_f = rep_mag[..., None] * unit

        force = anchor_pull + spring_f.sum(axis=1) + rep_f.sum(axis=1)
        hub_pos += 0.045 * np.clip(force, -4.5, 4.5)

    for h_idx, h in enumerate(hubs):
        h.x = float(hub_pos[h_idx, 0])
        h.y = float(hub_pos[h_idx, 1])

    # Stage B: Settle the 492 stanza nodes into the constellation field
    stanza_pos = np.zeros((n_stanzas, 2), dtype=float)
    stanza_nodes: list[StanzaNode] = []
    hub_weights = np.zeros((n_stanzas, n_h), dtype=float)

    for s_idx in range(n_stanzas):
        row = sub_norm[s_idx]
        active_h = np.flatnonzero(row > 0.05)
        if len(active_h) == 0:
            active_h = np.argsort(-sub_acts[s_idx])[:2]
        top_h = active_h[np.argsort(-row[active_h])[:top_k_edges]]
        vals = np.maximum(row[top_h], 0.10)
        w_norm = vals / vals.sum()
        hub_weights[s_idx, top_h] = w_norm

        stanza_pos[s_idx] = (w_norm[:, None] * hub_pos[top_h]).sum(axis=0) + rng.normal(
            scale=0.38, size=2
        )

        c_votes = np.bincount(hub_clusters[top_h], weights=vals, minlength=n_clusters)
        dom_cluster = int(np.argmax(c_votes))

        m = stanza_meta[s_idx]
        stanza_nodes.append(
            StanzaNode(
                stanza_id=int(m["stanza_id"]),
                poem=str(m["poem"]),
                title=str(m["title"]),
                stanza_idx=int(m["stanza_idx"]),
                n_stanzas=int(m["n_stanzas"]),
                text=str(m["text"]),
                n_lines=int(m["n_lines"]),
                n_gaps=int(m["n_gaps"]),
                book=str(m["book"]),
                year=m["year"],
                place=m["place"],
                is_ritual=bool(m["is_ritual"]),
                cluster_id=dom_cluster,
                top_hubs=[
                    (int(h_i), round(float(v), 3)) for h_i, v in zip(top_h, vals, strict=True)
                ],
            )
        )

    backbone_prev = np.array(
        [i > 0 and stanza_meta[i]["poem"] == stanza_meta[i - 1]["poem"] for i in range(n_stanzas)],
        dtype=bool,
    )
    b_idx = np.flatnonzero(backbone_prev)

    for _ in range(200):
        bary = hub_weights @ hub_pos
        f_hub = 0.26 * (bary - stanza_pos)

        f_back = np.zeros_like(stanza_pos)
        if len(b_idx) > 0:
            delta = stanza_pos[b_idx - 1] - stanza_pos[b_idx]
            d_len = np.maximum(np.linalg.norm(delta, axis=-1, keepdims=True), 1e-4)
            pull = 0.11 * np.maximum(d_len - 0.42, 0.0) * (delta / d_len)
            f_back[b_idx] += pull
            f_back[b_idx - 1] -= pull

        s_diff = stanza_pos[:, None, :] - stanza_pos[None, :, :]
        s_dist = np.maximum(np.linalg.norm(s_diff, axis=-1), 1e-4)
        close = s_dist < 0.34
        np.fill_diagonal(close, False)
        rep_mag = np.where(close, 0.09 * (0.34 - s_dist) / s_dist, 0.0)
        f_rep = (rep_mag[..., None] * s_diff).sum(axis=1)

        sh_diff = stanza_pos[:, None, :] - hub_pos[None, :, :]
        sh_dist = np.maximum(np.linalg.norm(sh_diff, axis=-1), 1e-4)
        sh_close = sh_dist < 0.32
        sh_mag = np.where(sh_close, 0.12 * (0.32 - sh_dist) / sh_dist, 0.0)
        f_hub_clear = (sh_mag[..., None] * sh_diff).sum(axis=1)

        stanza_pos += np.clip(f_hub + f_back + f_rep + f_hub_clear, -0.35, 0.35)

    for s_idx, s_node in enumerate(stanza_nodes):
        s_node.x = float(stanza_pos[s_idx, 0])
        s_node.y = float(stanza_pos[s_idx, 1])

    d_mat = np.linalg.norm(stanza_pos[:, None, :] - stanza_pos[None, :, :], axis=-1)
    np.fill_diagonal(d_mat, np.inf)
    nn = d_mat.argmin(axis=1)
    multi_mask = np.array([s.n_stanzas > 1 for s in stanza_nodes], dtype=bool)
    p_arr = np.array([s.poem for s in stanza_nodes])
    same_poem_nn = float((p_arr[nn] == p_arr)[multi_mask].mean()) if multi_mask.any() else 0.0

    return StarChartGraph(
        preset=str(cache_data.get("preset", "qwen3")),
        model_name=str(cache_data.get("model_name", "")),
        sae_id=str(cache_data.get("sae_id", "")),
        hubs=hubs,
        stanzas=stanza_nodes,
        cluster_names=cluster_names,
        same_poem_nn_share=round(same_poem_nn, 3),
    )
