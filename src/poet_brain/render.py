"""Stage 4: High-DPI Sanzo Wada Star Chart prints, collision-free labels, and interactive viewer."""

from __future__ import annotations

import itertools
import json
from dataclasses import asdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import LineCollection
from matplotlib.colors import to_rgba

from poet_brain.circuit import FeatureHub, StanzaNode, StarChartGraph

# Curated 7-pigment palettes inspired by Sanzo Wada's "A Dictionary of Color Combinations"
SANZO_DARK_PIGMENTS = [
    "#E8624B",  # Beni-hi (Vermilion)
    "#EAC568",  # Kariyasu (Naples Yellow)
    "#689CE6",  # Ruri (Salvia Blue)
    "#68C4A4",  # Seiji (Celadon Mint)
    "#E38B9B",  # Coral / Cherry Blossom
    "#AE8AE0",  # Fuji (Wisteria Violet)
    "#E59752",  # Kohaku (Raw Amber)
]

SANZO_PAPER_PIGMENTS = [
    "#C84632",  # Terracotta Vermilion
    "#B8871E",  # Ochre Gold
    "#2F63A8",  # Indigo Blue
    "#2D866B",  # Verdigris Green
    "#B84B66",  # Crimson Rose
    "#6F4BA3",  # Plum Wisteria
    "#C46828",  # Burnt Sienna
]


def _quad_bezier(
    p0: tuple[float, float],
    p2: tuple[float, float],
    bend: float = 0.14,
    n_pts: int = 22,
) -> np.ndarray:
    """Create a smooth quadratic Bézier arc between two 2D points."""
    x0, y0 = p0
    x2, y2 = p2
    mx, my = 0.5 * (x0 + x2), 0.5 * (y0 + y2)
    dx, dy = x2 - x0, y2 - y0
    cx = mx - dy * bend
    cy = my + dx * bend
    t = np.linspace(0.0, 1.0, n_pts)[:, None]
    return (
        ((1 - t) ** 2) * np.array([x0, y0])
        + 2 * (1 - t) * t * np.array([cx, cy])
        + (t**2) * np.array([x2, y2])
    )


def _place_non_overlapping_labels(
    items: list[tuple[float, float, str, str, float]],
    obstacles: list[tuple[float, float, float]] | None = None,
    char_w: float = 0.095,
    box_h: float = 0.30,
) -> list[tuple[float, float, float, float, str, str, float]]:
    """Place labels cleanly around anchor points without overlapping boxes or focal stars.

    items: [(ax, ay, text, color, fontsize), ...] ordered by priority.
    Returns [(ax, ay, lx, ly, text, color, fontsize), ...] for items that fit cleanly.
    """
    placed_boxes: list[tuple[float, float, float, float]] = []
    if obstacles:
        for ox, oy, rad in obstacles:
            placed_boxes.append((ox - rad, oy - rad, ox + rad, oy + rad))

    candidate_offsets = [
        (0.0, 0.24),
        (0.0, -0.26),
        (0.28, 0.18),
        (-0.28, 0.18),
        (0.28, -0.20),
        (-0.28, -0.20),
        (0.0, 0.44),
        (0.0, -0.46),
        (0.50, 0.28),
        (-0.50, 0.28),
        (0.50, -0.30),
        (-0.50, -0.30),
        (0.0, 0.66),
        (0.0, -0.68),
    ]

    results: list[tuple[float, float, float, float, str, str, float]] = []
    for ax_pt, ay_pt, text, col, fsize in items:
        scale = fsize / 8.0
        half_w = max(0.32, 0.5 * len(text) * char_w * scale)
        half_h = 0.5 * box_h * scale

        # Prefer outward radial direction from origin (0, 0) first
        out_y = 1.0 if ay_pt >= 0 else -1.0
        out_x = 1.0 if ax_pt >= 0 else -1.0
        ordered = sorted(
            candidate_offsets,
            key=lambda d: (
                abs(d[0])
                + abs(d[1])
                - 0.08 * (1.0 if d[1] * out_y > 0 else 0.0)
                - 0.04 * (1.0 if d[0] * out_x >= 0 else 0.0)
            ),
        )

        best_pos: tuple[float, float] | None = None
        for dx, dy in ordered:
            lx, ly = ax_pt + dx, ay_pt + dy
            b0, b1, b2, b3 = lx - half_w, ly - half_h, lx + half_w, ly + half_h
            collision = False
            for p0, p1, p2, p3 in placed_boxes:
                if b0 < p2 and b2 > p0 and b1 < p3 and b3 > p1:
                    collision = True
                    break
            if not collision:
                best_pos = (lx, ly)
                placed_boxes.append((b0, b1, b2, b3))
                break

        if best_pos is not None:
            results.append((ax_pt, ay_pt, best_pos[0], best_pos[1], text, col, fsize))

    return results


def _setup_canvas(
    graph: StarChartGraph,
    dark: bool = True,
    figsize: tuple[float, float] = (16.0, 12.6),
) -> tuple[plt.Figure, plt.Axes, str, str, list[str]]:
    bg = "#0E1019" if dark else "#F6EFE0"
    fg = "#F2EDE2" if dark else "#2B2219"
    pigments = SANZO_DARK_PIGMENTS if dark else SANZO_PAPER_PIGMENTS

    plt.rcParams["font.family"] = "serif"
    plt.rcParams["font.serif"] = ["Georgia", "Palatino", "Baskerville", "DejaVu Serif"]

    fig, ax = plt.subplots(figsize=figsize, facecolor=bg)
    ax.set_facecolor(bg)
    ax.set_aspect("equal", adjustable="box")
    ax.axis("off")

    all_x = [h.x for h in graph.hubs] + [s.x for s in graph.stanzas]
    all_y = [h.y for h in graph.hubs] + [s.y for s in graph.stanzas]
    span_x = max(all_x) - min(all_x)
    span_y = max(all_y) - min(all_y)
    # Match box aspect ratio (16 : 11.4 usable) so constellation fills the frame evenly
    target_ratio = 16.0 / 11.4
    pad_x = 0.85
    pad_y = 0.85
    w = span_x + 2 * pad_x
    h = span_y + 2 * pad_y
    if w / h < target_ratio:
        w = h * target_ratio
    else:
        h = w / target_ratio
    cx = 0.5 * (min(all_x) + max(all_x))
    cy = 0.5 * (min(all_y) + max(all_y))
    ax.set_xlim(cx - 0.5 * w, cx + 0.5 * w)
    ax.set_ylim(cy - 0.5 * h, cy + 0.5 * h)
    fig.subplots_adjust(left=0.02, right=0.98, top=0.90, bottom=0.08)
    return fig, ax, bg, fg, pigments


def render_whole_brain(
    graph: StarChartGraph,
    out_path: Path,
    dark: bool = True,
    dpi: int = 260,
) -> Path:
    """Render Picture A: Whole-Corpus Neural Star Chart."""
    fig, ax, bg, fg, pigments = _setup_canvas(graph, dark=dark)
    n_clusters = len(graph.cluster_names)

    # 1. Soft nebula washes around each constellation lobe
    for c_id in range(n_clusters):
        c_hubs = [h for h in graph.hubs if h.cluster_id == c_id]
        if not c_hubs:
            continue
        cx = float(np.mean([h.x for h in c_hubs]))
        cy = float(np.mean([h.y for h in c_hubs]))
        col = pigments[c_id % len(pigments)]
        for r_size, alpha in [(18000, 0.035 if dark else 0.042), (7800, 0.050 if dark else 0.055)]:
            ax.scatter([cx], [cy], s=r_size, color=col, alpha=alpha, linewidths=0, zorder=1)

    # 2. Subtle starfield dust / paper fibers
    rng = np.random.default_rng(108)
    xlim, ylim = ax.get_xlim(), ax.get_ylim()
    dust_x = rng.uniform(xlim[0], xlim[1], size=380)
    dust_y = rng.uniform(ylim[0], ylim[1], size=380)
    dust_s = rng.uniform(0.4, 2.5, size=380)
    dust_col = "#FFFFFF" if dark else "#8C7355"
    ax.scatter(
        dust_x,
        dust_y,
        s=dust_s,
        color=dust_col,
        alpha=0.16 if dark else 0.11,
        linewidths=0,
        zorder=1,
    )

    # 3. Curved bipartite neural filaments: Stanza -> Feature Hub
    segments: list[np.ndarray] = []
    seg_colors: list[tuple[float, float, float, float]] = []
    for s in graph.stanzas:
        for rank, (h_idx, weight) in enumerate(s.top_hubs):
            hub = graph.hubs[h_idx]
            bend = 0.12 if (s.stanza_id + h_idx) % 2 == 0 else -0.12
            arc = _quad_bezier((s.x, s.y), (hub.x, hub.y), bend=bend, n_pts=18)
            segments.append(arc)
            col = pigments[hub.cluster_id % len(pigments)]
            base_a = (0.21 if dark else 0.18) * min(1.0, 0.45 + 0.7 * weight)
            if rank >= 2:
                base_a *= 0.58
            seg_colors.append(to_rgba(col, alpha=base_a))

    ax.add_collection(LineCollection(segments, colors=seg_colors, linewidths=0.68, zorder=2))

    # 4. Delicate sequential poem-backbone threads (stanza 0 -> 1 -> 2...)
    back_segs: list[np.ndarray] = []
    back_cols: list[tuple[float, float, float, float]] = []
    by_poem: dict[str, list[StanzaNode]] = {}
    for s in graph.stanzas:
        by_poem.setdefault(s.poem, []).append(s)
    for p_stanzas in by_poem.values():
        if len(p_stanzas) < 2:
            continue
        p_stanzas.sort(key=lambda x: x.stanza_idx)
        for a, b in itertools.pairwise(p_stanzas):
            back_segs.append(_quad_bezier((a.x, a.y), (b.x, b.y), bend=0.08, n_pts=14))
            back_cols.append(to_rgba(fg, alpha=0.075 if dark else 0.085))
    if back_segs:
        ax.add_collection(LineCollection(back_segs, colors=back_cols, linewidths=0.55, zorder=2))

    # 5. Stanza nodes (mass -> size, caesura gaps -> breath halo ring)
    stanza_x = np.array([s.x for s in graph.stanzas])
    stanza_y = np.array([s.y for s in graph.stanzas])
    stanza_sizes = np.array([13.0 + 3.8 * np.sqrt(max(s.n_lines, 1)) for s in graph.stanzas])
    stanza_cols = [pigments[s.cluster_id % len(pigments)] for s in graph.stanzas]

    ax.scatter(
        stanza_x,
        stanza_y,
        s=stanza_sizes * 2.2,
        c=stanza_cols,
        alpha=0.18 if dark else 0.14,
        linewidths=0,
        zorder=3,
    )
    ax.scatter(
        stanza_x,
        stanza_y,
        s=stanza_sizes,
        c=stanza_cols,
        alpha=0.82,
        edgecolors="#FFFFFF" if dark else bg,
        linewidths=0.32,
        zorder=4,
    )

    gap_mask = np.array([s.n_gaps > 0 for s in graph.stanzas])
    if gap_mask.any():
        ax.scatter(
            stanza_x[gap_mask],
            stanza_y[gap_mask],
            s=stanza_sizes[gap_mask] * 2.45,
            facecolors="none",
            edgecolors=[stanza_cols[i] for i in np.flatnonzero(gap_mask)],
            alpha=0.40,
            linewidths=0.6,
            zorder=4,
        )

    # 6. Feature Hub stars
    hub_x = np.array([h.x for h in graph.hubs])
    hub_y = np.array([h.y for h in graph.hubs])
    hub_deg = np.array([h.n_poems for h in graph.hubs], dtype=float)
    hub_sizes = 46.0 + 7.0 * np.sqrt(hub_deg)
    hub_cols = [pigments[h.cluster_id % len(pigments)] for h in graph.hubs]

    for mult, alpha in [(5.2, 0.12), (2.3, 0.30)]:
        ax.scatter(
            hub_x, hub_y, s=hub_sizes * mult, c=hub_cols, alpha=alpha, linewidths=0, zorder=5
        )

    ax.scatter(
        hub_x,
        hub_y,
        s=hub_sizes,
        c="#FFFDF7" if dark else hub_cols,
        edgecolors=hub_cols if dark else "#FFFDF7",
        linewidths=1.45 if dark else 1.15,
        zorder=6,
    )

    # 7. Balanced, unique landmark labels across ALL 7 constellations, collision-free
    by_cluster_ranked: dict[int, list[FeatureHub]] = {}
    for h in sorted(
        graph.hubs, key=lambda x: (x.cluster_id == 0 and x.x > 4.2, x.score), reverse=True
    ):
        by_cluster_ranked.setdefault(h.cluster_id, []).append(h)

    interleaved: list[FeatureHub] = []
    seen_glosses: set[str] = set()
    for round_i in range(12):
        for c_id in range(n_clusters):
            c_list = by_cluster_ranked.get(c_id, [])
            if round_i < len(c_list):
                cand = c_list[round_i]
                gloss = " · ".join(cand.top_words[:3])
                primary_word = cand.top_words[0] if cand.top_words else ""
                if gloss not in seen_glosses and primary_word not in seen_glosses:
                    seen_glosses.add(gloss)
                    if len(cand.top_words) == 1:
                        seen_glosses.add(primary_word)
                    interleaved.append(cand)

    obstacles = [(h.x, h.y, 0.12) for h in graph.hubs]
    label_candidates = [
        (
            h.x,
            h.y,
            " · ".join(h.top_words[:3]),
            pigments[h.cluster_id % len(pigments)] if not dark else "#F5EFE4",
            7.8,
        )
        for h in interleaved[:52]
    ]
    placed = _place_non_overlapping_labels(label_candidates, obstacles=obstacles)
    halo_effect = [pe.withStroke(linewidth=2.8, foreground=bg)]
    for ax_pt, ay_pt, lx, ly, txt, col, fsize in placed[:34]:
        if np.hypot(lx - ax_pt, ly - ay_pt) > 0.33:
            ax.plot([ax_pt, lx], [ay_pt, ly], color=col, alpha=0.35, linewidth=0.6, zorder=6)
        ax.text(
            lx,
            ly,
            txt,
            fontsize=fsize,
            color=col,
            ha="center",
            va="center",
            alpha=0.93,
            path_effects=halo_effect,
            zorder=7,
        )

    # 8. Title & Sanzo Wada Constellation Legend
    fig.text(
        0.035,
        0.955,
        "POET-BRAIN  ·  NEURAL CONSTELLATIONS",
        fontsize=16.0,
        fontweight="bold",
        color=fg,
        alpha=0.95,
    )
    subtitle = (
        f"207 poems ({len(graph.stanzas)} stanzas)  ·  "
        f"{len(graph.hubs)} differential SAE neurons  ·  {graph.model_name} ({graph.sae_id})"
    )
    fig.text(
        0.035,
        0.930,
        subtitle,
        fontsize=9.6,
        style="italic",
        color=fg,
        alpha=0.68,
    )

    n_cols = 4
    for c_id, name in graph.cluster_names.items():
        col = pigments[c_id % len(pigments)]
        row_i = c_id // n_cols
        col_i = c_id % n_cols
        lx = 0.035 + col_i * 0.24
        ly = 0.052 - row_i * 0.025
        fig.text(lx, ly, "●", fontsize=11.0, color=col, va="center")
        fig.text(lx + 0.015, ly, name, fontsize=8.5, color=fg, alpha=0.84, va="center")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=dpi, facecolor=bg, bbox_inches="tight", pad_inches=0.22)
    plt.close(fig)
    return out_path


def render_poem_glow(
    graph: StarChartGraph,
    poem_slug: str,
    out_path: Path,
    dark: bool = True,
    dpi: int = 260,
) -> Path:
    """Render Picture B: Single-Poem fMRI Glow on the dimmed whole-brain star chart."""
    poem_stanzas = sorted(
        [s for s in graph.stanzas if s.poem == poem_slug],
        key=lambda s: s.stanza_idx,
    )
    if not poem_stanzas:
        raise ValueError(f"Poem {poem_slug!r} not found in graph.")

    fig, ax, bg, fg, pigments = _setup_canvas(graph, dark=dark)

    # 1. Ghosted whole-brain constellation (~8% opacity)
    ghost_col = "#7C85A6" if dark else "#9E8F7A"
    ghost_segs: list[np.ndarray] = []
    for s in graph.stanzas:
        for h_idx, _ in s.top_hubs[:2]:
            hub = graph.hubs[h_idx]
            bend = 0.12 if (s.stanza_id + h_idx) % 2 == 0 else -0.12
            ghost_segs.append(_quad_bezier((s.x, s.y), (hub.x, hub.y), bend=bend, n_pts=14))
    ax.add_collection(
        LineCollection(
            ghost_segs,
            colors=[to_rgba(ghost_col, alpha=0.06 if dark else 0.08)],
            linewidths=0.45,
            zorder=1,
        )
    )

    ax.scatter(
        [s.x for s in graph.stanzas],
        [s.y for s in graph.stanzas],
        s=[10.0 + 3.0 * np.sqrt(max(s.n_lines, 1)) for s in graph.stanzas],
        color=ghost_col,
        alpha=0.13 if dark else 0.17,
        linewidths=0,
        zorder=2,
    )
    ax.scatter(
        [h.x for h in graph.hubs],
        [h.y for h in graph.hubs],
        s=34.0,
        color=ghost_col,
        alpha=0.16 if dark else 0.20,
        linewidths=0,
        zorder=2,
    )

    # 2. Active Feature Hubs & resonant sibling stanzas from other poems
    active_hub_strength: dict[int, float] = {}
    for s in poem_stanzas:
        for h_idx, w in s.top_hubs:
            active_hub_strength[h_idx] = max(active_hub_strength.get(h_idx, 0.0), w)
    active_hub_ids = set(active_hub_strength)

    siblings: list[tuple[float, StanzaNode, list[int]]] = []
    seen_sib_poems: set[str] = set()
    for s in graph.stanzas:
        if s.poem == poem_slug:
            continue
        shared = [h_idx for h_idx, w in s.top_hubs if h_idx in active_hub_ids and w >= 0.22]
        if shared:
            resonance = sum(
                w * active_hub_strength[h_idx] for h_idx, w in s.top_hubs if h_idx in active_hub_ids
            )
            siblings.append((resonance, s, shared))
    siblings.sort(key=lambda t: t[0], reverse=True)

    # Deduplicate sibling callouts by poem so we see diverse resonant poems
    top_siblings: list[tuple[float, StanzaNode, list[int]]] = []
    for entry in siblings:
        if len(top_siblings) >= 24:
            break
        if entry[1].poem not in seen_sib_poems:
            seen_sib_poems.add(entry[1].poem)
            top_siblings.append(entry)

    # 3. Resonant sibling filaments & nodes
    sib_segs: list[np.ndarray] = []
    sib_cols: list[tuple[float, float, float, float]] = []
    for _, sib, shared in top_siblings:
        for h_idx in shared:
            hub = graph.hubs[h_idx]
            col = pigments[hub.cluster_id % len(pigments)]
            sib_segs.append(_quad_bezier((sib.x, sib.y), (hub.x, hub.y), bend=-0.11, n_pts=16))
            sib_cols.append(to_rgba(col, alpha=0.23))
    if sib_segs:
        ax.add_collection(
            LineCollection(sib_segs, colors=sib_cols, linewidths=0.78, linestyle="--", zorder=3)
        )

    for _, sib, shared in top_siblings:
        dom_h = graph.hubs[shared[0]]
        col = pigments[dom_h.cluster_id % len(pigments)]
        ax.scatter([sib.x], [sib.y], s=75, color=col, alpha=0.22, linewidths=0, zorder=4)
        ax.scatter(
            [sib.x], [sib.y], s=26, color=col, alpha=0.82, linewidths=0.4, edgecolors=bg, zorder=4
        )

    # 4. Primary lit filaments from this poem's stanzas to active Feature Hubs
    lit_segs: list[np.ndarray] = []
    lit_cols: list[tuple[float, float, float, float]] = []
    lit_widths: list[float] = []
    for s in poem_stanzas:
        for h_idx, w in s.top_hubs:
            hub = graph.hubs[h_idx]
            col = pigments[hub.cluster_id % len(pigments)]
            bend = 0.13 if (s.stanza_id + h_idx) % 2 == 0 else -0.13
            lit_segs.append(_quad_bezier((s.x, s.y), (hub.x, hub.y), bend=bend, n_pts=24))
            lit_cols.append(to_rgba(col, alpha=min(0.95, 0.45 + 0.55 * w)))
            lit_widths.append(1.25 + 1.85 * w)

    ax.add_collection(
        LineCollection(
            lit_segs,
            colors=[to_rgba(c[:3], alpha=0.24) for c in lit_cols],
            linewidths=[w * 3.0 for w in lit_widths],
            zorder=5,
        )
    )
    ax.add_collection(LineCollection(lit_segs, colors=lit_cols, linewidths=lit_widths, zorder=6))

    # 5. Sequential poem trajectory spine (1 -> 2 -> 3...)
    if len(poem_stanzas) > 1:
        spine_color = "#FFE8A3" if dark else "#8B4513"
        for a, b in itertools.pairwise(poem_stanzas):
            arc = _quad_bezier((a.x, a.y), (b.x, b.y), bend=0.10, n_pts=24)
            ax.plot(arc[:, 0], arc[:, 1], color=spine_color, alpha=0.30, linewidth=4.4, zorder=6)
            ax.plot(arc[:, 0], arc[:, 1], color=spine_color, alpha=0.90, linewidth=1.45, zorder=7)

    # 6. Lit Feature Hubs
    for h_idx, strength in sorted(active_hub_strength.items(), key=lambda kv: kv[1], reverse=True):
        hub = graph.hubs[h_idx]
        col = pigments[hub.cluster_id % len(pigments)]
        sz = 88.0 + 110.0 * strength
        ax.scatter([hub.x], [hub.y], s=sz * 5.6, color=col, alpha=0.16, linewidths=0, zorder=7)
        ax.scatter([hub.x], [hub.y], s=sz * 2.3, color=col, alpha=0.36, linewidths=0, zorder=7)
        ax.scatter(
            [hub.x], [hub.y], s=sz, color="#FFFDF7", edgecolors=col, linewidths=2.0, zorder=8
        )

    # 7. Focal Stanza Node(s)
    focal_col = "#FFF4CC" if dark else "#2B1D0E"
    focal_rim = "#FFB703" if dark else "#C84632"
    for s in poem_stanzas:
        ax.scatter([s.x], [s.y], s=520, color=focal_rim, alpha=0.22, linewidths=0, zorder=8)
        ax.scatter(
            [s.x], [s.y], s=140, color=focal_col, edgecolors=focal_rim, linewidths=2.2, zorder=9
        )
        if len(poem_stanzas) > 1:
            ax.text(
                s.x,
                s.y,
                str(s.stanza_idx + 1),
                fontsize=7.3,
                fontweight="bold",
                color="#1A1510" if dark else "#FFFDF7",
                ha="center",
                va="center",
                zorder=10,
            )

    # 8. Collision-free labels for lit Feature Hubs + top resonant sibling poems
    obstacles = [(s.x, s.y, 0.24) for s in poem_stanzas] + [
        (graph.hubs[h_idx].x, graph.hubs[h_idx].y, 0.18) for h_idx in active_hub_ids
    ]
    hub_label_items = [
        (
            graph.hubs[h_idx].x,
            graph.hubs[h_idx].y,
            f"#{graph.hubs[h_idx].feature_id}  {' · '.join(graph.hubs[h_idx].top_words[:3])}",
            "#FFF6E5" if dark else pigments[graph.hubs[h_idx].cluster_id % len(pigments)],
            8.5,
        )
        for h_idx, _ in sorted(active_hub_strength.items(), key=lambda kv: kv[1], reverse=True)
    ]
    sib_label_items = [
        (
            sib.x,
            sib.y,
            sib.title[:26] + ("…" if len(sib.title) > 26 else ""),
            "#B6BDD6" if dark else "#5C4E3E",
            6.9,
        )
        for _, sib, _ in top_siblings[:10]
    ]

    placed_all = _place_non_overlapping_labels(
        hub_label_items + sib_label_items, obstacles=obstacles
    )
    halo_effect = [pe.withStroke(linewidth=2.8, foreground=bg)]
    for ax_pt, ay_pt, lx, ly, txt, col, fsize in placed_all:
        is_hub = txt.startswith("#")
        if np.hypot(lx - ax_pt, ly - ay_pt) > 0.30:
            ax.plot(
                [ax_pt, lx],
                [ay_pt, ly],
                color=col,
                alpha=0.42 if is_hub else 0.25,
                linewidth=0.65,
                zorder=8,
            )
        ax.text(
            lx,
            ly,
            txt,
            fontsize=fsize,
            fontweight="bold" if is_hub else "normal",
            style="normal" if is_hub else "italic",
            color=col,
            alpha=0.96 if is_hub else 0.68,
            ha="center",
            va="center",
            path_effects=halo_effect,
            zorder=11 if is_hub else 7,
        )

    # 9. Header & Excerpt
    p_title = poem_stanzas[0].title
    p_book = poem_stanzas[0].book
    sub_parts = [p_book]
    if poem_stanzas[0].place:
        sub_parts.append(poem_stanzas[0].place.title())
    if poem_stanzas[0].year:
        sub_parts.append(str(poem_stanzas[0].year))
    sub_parts.append(f"{len(poem_stanzas)} stanza{'s' if len(poem_stanzas) != 1 else ''}")
    sub_parts.append(f"{len(active_hub_ids)} signature neurons lit")

    fig.text(
        0.035,
        0.955,
        f"NEURAL ACTIVATION TRACE  ·  “{p_title}”",
        fontsize=15.5,
        fontweight="bold",
        color=fg,
        alpha=0.95,
    )
    fig.text(
        0.035, 0.930, "  ·  ".join(sub_parts), fontsize=9.5, style="italic", color=fg, alpha=0.68
    )

    preview_lines: list[str] = []
    for s in poem_stanzas:
        for ln in s.text.splitlines():
            preview_lines.append(ln[:76] + ("…" if len(ln) > 76 else ""))
            if len(preview_lines) >= 6:
                break
        if len(preview_lines) >= 6:
            break
    fig.text(
        0.035,
        0.028,
        "\n".join(preview_lines),
        fontsize=8.3,
        style="italic",
        color=fg,
        alpha=0.74,
        va="bottom",
        linespacing=1.38,
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=dpi, facecolor=bg, bbox_inches="tight", pad_inches=0.22)
    plt.close(fig)
    return out_path


INTERACTIVE_HTML_TEMPLATE = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <title>poet-brain — Neural Star Chart</title>
  <style>
    :root {
      --bg: #0e1019;
      --panel: #171a28;
      --border: #2c324c;
      --fg: #f2ede2;
      --muted: #9da4be;
      --accent: #eac568;
    }
    * { box-sizing: border-box; }
    body {
      margin: 0;
      background: var(--bg);
      color: var(--fg);
      font-family: "Georgia", "Palatino Linotype", serif;
      display: grid;
      grid-template-columns: 1fr 380px;
      height: 100vh;
      overflow: hidden;
    }
    .stage {
      position: relative;
      display: flex;
      flex-direction: column;
      height: 100vh;
    }
    .toolbar {
      display: flex;
      align-items: center;
      gap: 12px;
      padding: 12px 18px;
      background: rgba(23, 26, 40, 0.92);
      border-bottom: 1px solid var(--border);
      z-index: 2;
    }
    .toolbar h1 {
      font-size: 15px;
      margin: 0;
      letter-spacing: 0.06em;
      font-weight: normal;
      color: var(--accent);
    }
    select, button {
      background: #101320;
      color: var(--fg);
      border: 1px solid var(--border);
      border-radius: 4px;
      padding: 6px 10px;
      font-family: inherit;
      font-size: 13px;
      cursor: pointer;
    }
    select { min-width: 270px; }
    button:hover, select:hover { border-color: var(--accent); }
    canvas {
      flex: 1;
      width: 100%;
      height: 100%;
      display: block;
      cursor: pointer;
    }
    .sidebar {
      background: var(--panel);
      border-left: 1px solid var(--border);
      padding: 18px;
      overflow-y: auto;
      display: flex;
      flex-direction: column;
      gap: 14px;
    }
    .card {
      background: rgba(14, 16, 25, 0.55);
      border: 1px solid var(--border);
      border-radius: 6px;
      padding: 13px;
    }
    .card h2 {
      margin: 0 0 6px 0;
      font-size: 14px;
      color: var(--accent);
    }
    .meta {
      font-size: 12px;
      color: var(--muted);
      font-style: italic;
      margin-bottom: 8px;
    }
    pre.verse {
      margin: 0;
      white-space: pre-wrap;
      font-family: "Georgia", serif;
      font-size: 13px;
      line-height: 1.5;
      color: var(--fg);
    }
    .chip {
      display: inline-block;
      margin: 3px 4px 3px 0;
      padding: 3px 8px;
      border-radius: 12px;
      font-size: 11.5px;
      background: rgba(255,255,255,0.07);
      border: 1px solid rgba(255,255,255,0.16);
      cursor: pointer;
    }
    .legend-item {
      display: flex;
      align-items: center;
      gap: 8px;
      font-size: 12px;
      margin: 5px 0;
      color: var(--muted);
    }
    .dot {
      width: 10px;
      height: 10px;
      border-radius: 50%;
      flex-shrink: 0;
    }
  </style>
</head>
<body>
  <div class="stage">
    <div class="toolbar">
      <h1>POET-BRAIN · STAR CHART</h1>
      <select id="poemSelect">
        <option value="">Whole Brain (all 207 poems)</option>
      </select>
      <button id="resetBtn">Whole Brain</button>
    </div>
    <canvas id="chart"></canvas>
  </div>
  <div class="sidebar">
    <div class="card" id="detailCard">
      <h2>Whole-Corpus Constellation</h2>
      <div class="meta" id="detailMeta">
        Click any glowing neuron hub or stanza star, or pick a poem above.
      </div>
      <div id="detailChips"></div>
      <pre class="verse" id="detailVerse"></pre>
    </div>
    <div class="card">
      <h2>Sanzo Wada Constellations</h2>
      <div id="legendBox"></div>
    </div>
  </div>
  <script>
    const DATA = __GRAPH_JSON__;
    const PIGMENTS = __PIGMENTS_JSON__;
    const canvas = document.getElementById("chart");
    const ctx = canvas.getContext("2d");
    const poemSelect = document.getElementById("poemSelect");
    const resetBtn = document.getElementById("resetBtn");
    const detailCard = document.getElementById("detailCard");
    const detailMeta = document.getElementById("detailMeta");
    const detailChips = document.getElementById("detailChips");
    const detailVerse = document.getElementById("detailVerse");
    const legendBox = document.getElementById("legendBox");

    let selectedPoem = "";
    let selectedHub = null;
    let selectedStanza = null;

    Object.entries(DATA.cluster_names).forEach(([cid, name]) => {
      const row = document.createElement("div");
      row.className = "legend-item";
      const col = PIGMENTS[Number(cid) % PIGMENTS.length];
      row.innerHTML = `<span class="dot" style="background:${col}"></span><span>${name}</span>`;
      legendBox.appendChild(row);
    });

    const poemsMap = new Map();
    DATA.stanzas.forEach(s => {
      if (!poemsMap.has(s.poem)) poemsMap.set(s.poem, s.title);
    });
    Array.from(poemsMap.entries())
      .sort((a, b) => a[1].localeCompare(b[1]))
      .forEach(([slug, title]) => {
        const opt = document.createElement("option");
        opt.value = slug;
        opt.textContent = title;
        poemSelect.appendChild(opt);
      });

    const allX = [...DATA.hubs.map(h => h.x), ...DATA.stanzas.map(s => s.x)];
    const allY = [...DATA.hubs.map(h => h.y), ...DATA.stanzas.map(s => s.y)];
    const minX = Math.min(...allX) - 0.9, maxX = Math.max(...allX) + 0.9;
    const minY = Math.min(...allY) - 0.9, maxY = Math.max(...allY) + 0.9;

    function project(x, y) {
      const W = canvas.clientWidth, H = canvas.clientHeight;
      const scale = Math.min(W / (maxX - minX), H / (maxY - minY));
      const ox = (W - (maxX - minX) * scale) * 0.5;
      const oy = (H - (maxY - minY) * scale) * 0.5;
      return [ox + (x - minX) * scale, H - (oy + (y - minY) * scale)];
    }

    function resize() {
      const dpr = window.devicePixelRatio || 1;
      canvas.width = canvas.clientWidth * dpr;
      canvas.height = canvas.clientHeight * dpr;
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      draw();
    }

    function drawCurve(p0, p2, bend, stroke, width) {
      const mx = 0.5 * (p0[0] + p2[0]) - (p2[1] - p0[1]) * bend;
      const my = 0.5 * (p0[1] + p2[1]) + (p2[0] - p0[0]) * bend;
      ctx.beginPath();
      ctx.moveTo(p0[0], p0[1]);
      ctx.quadraticCurveTo(mx, my, p2[0], p2[1]);
      ctx.strokeStyle = stroke;
      ctx.lineWidth = width;
      ctx.stroke();
    }

    function draw() {
      const W = canvas.clientWidth, H = canvas.clientHeight;
      ctx.fillStyle = "#0e1019";
      ctx.fillRect(0, 0, W, H);

      const hubScreen = DATA.hubs.map(h => project(h.x, h.y));
      const stanzaScreen = DATA.stanzas.map(s => project(s.x, s.y));

      const focusMode = Boolean(selectedPoem) || selectedHub !== null || selectedStanza !== null;
      const activeHubs = new Set();
      const activeStanzas = new Set();

      if (selectedPoem) {
        DATA.stanzas.forEach((s, idx) => {
          if (s.poem === selectedPoem) {
            activeStanzas.add(idx);
            s.top_hubs.forEach(([hIdx]) => activeHubs.add(hIdx));
          }
        });
      } else if (selectedHub !== null) {
        activeHubs.add(selectedHub);
        DATA.stanzas.forEach((s, idx) => {
          if (s.top_hubs.some(([hIdx]) => hIdx === selectedHub)) activeStanzas.add(idx);
        });
      } else if (selectedStanza !== null) {
        activeStanzas.add(selectedStanza);
        DATA.stanzas[selectedStanza].top_hubs.forEach(([hIdx]) => activeHubs.add(hIdx));
      }

      DATA.stanzas.forEach((s, sIdx) => {
        s.top_hubs.forEach(([hIdx]) => {
          const isLit = !focusMode || (activeStanzas.has(sIdx) && activeHubs.has(hIdx));
          const col = PIGMENTS[DATA.hubs[hIdx].cluster_id % PIGMENTS.length];
          const alpha = !focusMode ? 0.17 : (isLit ? 0.76 : 0.03);
          const bend = ((sIdx + hIdx) % 2 === 0 ? 0.12 : -0.12);
          ctx.globalAlpha = alpha;
          const w = isLit && focusMode ? 1.8 : 0.65;
          drawCurve(stanzaScreen[sIdx], hubScreen[hIdx], bend, col, w);
        });
      });

      if (selectedPoem) {
        const pIdxs = DATA.stanzas
          .map((s, i) => [s, i])
          .filter(([s]) => s.poem === selectedPoem)
          .sort((a, b) => a[0].stanza_idx - b[0].stanza_idx)
          .map(([, i]) => i);
        ctx.globalAlpha = 0.85;
        for (let i = 0; i < pIdxs.length - 1; i++) {
          drawCurve(stanzaScreen[pIdxs[i]], stanzaScreen[pIdxs[i + 1]], 0.1, "#ffe8a3", 2.0);
        }
      }

      DATA.stanzas.forEach((s, sIdx) => {
        const [sx, sy] = stanzaScreen[sIdx];
        const col = PIGMENTS[s.cluster_id % PIGMENTS.length];
        const isLit = !focusMode || activeStanzas.has(sIdx);
        ctx.globalAlpha = !focusMode ? 0.80 : (isLit ? 0.96 : 0.09);
        const r = (2.4 + 0.7 * Math.sqrt(s.n_lines)) * (isLit && focusMode ? 1.45 : 1.0);
        ctx.beginPath();
        ctx.arc(sx, sy, r, 0, Math.PI * 2);
        ctx.fillStyle = (selectedPoem && s.poem === selectedPoem) ? "#fff4cc" : col;
        ctx.fill();
      });

      DATA.hubs.forEach((h, hIdx) => {
        const [hx, hy] = hubScreen[hIdx];
        const col = PIGMENTS[h.cluster_id % PIGMENTS.length];
        const isLit = !focusMode || activeHubs.has(hIdx);
        ctx.globalAlpha = !focusMode ? 0.92 : (isLit ? 1.0 : 0.11);
        const r = 4.6 + 0.65 * Math.sqrt(h.n_poems);

        if (isLit) {
          ctx.beginPath();
          ctx.arc(hx, hy, r * 2.4, 0, Math.PI * 2);
          ctx.fillStyle = col;
          ctx.globalAlpha = focusMode ? 0.28 : 0.15;
          ctx.fill();
          ctx.globalAlpha = 1.0;
        }

        ctx.beginPath();
        ctx.arc(hx, hy, r, 0, Math.PI * 2);
        ctx.fillStyle = "#fffdf7";
        ctx.fill();
        ctx.lineWidth = 1.8;
        ctx.strokeStyle = col;
        ctx.stroke();

        if ((focusMode && isLit) || (!focusMode && hIdx < 28)) {
          ctx.font = focusMode ? "bold 11.5px Georgia" : "10.5px Georgia";
          ctx.fillStyle = "#f5efe4";
          ctx.textAlign = "center";
          ctx.fillText(h.top_words.slice(0, 3).join(" · "), hx, hy - r - 5);
        }
      });
      ctx.globalAlpha = 1.0;
    }

    function updateSidebar() {
      detailChips.innerHTML = "";
      if (selectedPoem) {
        const pStanzas = DATA.stanzas
          .filter(s => s.poem === selectedPoem)
          .sort((a, b) => a.stanza_idx - b.stanza_idx);
        const first = pStanzas[0];
        detailCard.querySelector("h2").textContent = first.title;
        detailMeta.textContent = `${first.book} · ${pStanzas.length} stanza(s)`;
        const hubSet = new Set();
        pStanzas.forEach(s => s.top_hubs.forEach(([hIdx]) => hubSet.add(hIdx)));
        hubSet.forEach(hIdx => {
          const h = DATA.hubs[hIdx];
          const chip = document.createElement("span");
          chip.className = "chip";
          chip.style.borderColor = PIGMENTS[h.cluster_id % PIGMENTS.length];
          chip.textContent = `#${h.feature_id} ${h.top_words.slice(0, 3).join(" · ")}`;
          chip.onclick = () => {
            selectedPoem = "";
            poemSelect.value = "";
            selectedHub = hIdx;
            selectedStanza = null;
            updateSidebar();
            draw();
          };
          detailChips.appendChild(chip);
        });
        detailVerse.textContent = pStanzas.map(s => s.text).join("\\n\\n");
      } else if (selectedHub !== null) {
        const h = DATA.hubs[selectedHub];
        const titleEl = detailCard.querySelector("h2");
        titleEl.textContent = `Neuron #${h.feature_id}: ${h.top_words.join(" · ")}`;
        detailMeta.textContent =
          `Fires in ${h.n_stanzas} stanzas across ${h.n_poems} poems (lift ${h.score})`;
        detailVerse.textContent = h.exemplars
          .map(e => `• [${e.poem}] “${e.snippet.trim()}”`)
          .join("\\n\\n");
      } else if (selectedStanza !== null) {
        const s = DATA.stanzas[selectedStanza];
        const titleEl = detailCard.querySelector("h2");
        titleEl.textContent = `${s.title} (stanza ${s.stanza_idx + 1}/${s.n_stanzas})`;
        const yr = s.year ? " · " + s.year : "";
        const pl = s.place ? " · " + s.place : "";
        detailMeta.textContent = `${s.book}${yr}${pl}`;
        s.top_hubs.forEach(([hIdx]) => {
          const h = DATA.hubs[hIdx];
          const chip = document.createElement("span");
          chip.className = "chip";
          chip.style.borderColor = PIGMENTS[h.cluster_id % PIGMENTS.length];
          chip.textContent = `#${h.feature_id} ${h.top_words.slice(0, 3).join(" · ")}`;
          chip.onclick = () => {
            selectedHub = hIdx;
            selectedStanza = null;
            updateSidebar();
            draw();
          };
          detailChips.appendChild(chip);
        });
        detailVerse.textContent = s.text;
      } else {
        detailCard.querySelector("h2").textContent = "Whole-Corpus Constellation";
        detailMeta.textContent =
          `${DATA.stanzas.length} stanzas · ${DATA.hubs.length} SAE neurons (${DATA.model_name})`;
        detailVerse.textContent =
          "Click any glowing star or pick a poem above to trace its neural circuit.";
      }
    }

    poemSelect.onchange = () => {
      selectedPoem = poemSelect.value;
      selectedHub = null;
      selectedStanza = null;
      updateSidebar();
      draw();
    };
    resetBtn.onclick = () => {
      selectedPoem = "";
      poemSelect.value = "";
      selectedHub = null;
      selectedStanza = null;
      updateSidebar();
      draw();
    };

    canvas.onclick = (e) => {
      const rect = canvas.getBoundingClientRect();
      const mx = e.clientX - rect.left, my = e.clientY - rect.top;
      let bestHub = null, bestD2 = 160;
      DATA.hubs.forEach((h, idx) => {
        const [hx, hy] = project(h.x, h.y);
        const d2 = (hx - mx) ** 2 + (hy - my) ** 2;
        if (d2 < bestD2) { bestD2 = d2; bestHub = idx; }
      });
      if (bestHub !== null) {
        selectedPoem = ""; poemSelect.value = "";
        selectedHub = bestHub; selectedStanza = null;
        updateSidebar(); draw(); return;
      }
      let bestS = null; bestD2 = 100;
      DATA.stanzas.forEach((s, idx) => {
        const [sx, sy] = project(s.x, s.y);
        const d2 = (sx - mx) ** 2 + (sy - my) ** 2;
        if (d2 < bestD2) { bestD2 = d2; bestS = idx; }
      });
      if (bestS !== null) {
        selectedPoem = ""; poemSelect.value = "";
        selectedHub = null; selectedStanza = bestS;
        updateSidebar(); draw();
      }
    };

    window.addEventListener("resize", resize);
    updateSidebar();
    resize();
  </script>
</body>
</html>
"""


def write_interactive_html(graph: StarChartGraph, out_path: Path) -> Path:
    """Export a self-contained HTML5 Canvas interactive Star Chart explorer."""
    payload = {
        "model_name": graph.model_name,
        "sae_id": graph.sae_id,
        "cluster_names": {str(k): v for k, v in graph.cluster_names.items()},
        "hubs": [asdict(h) for h in graph.hubs],
        "stanzas": [asdict(s) for s in graph.stanzas],
    }
    html_str = INTERACTIVE_HTML_TEMPLATE.replace("__GRAPH_JSON__", json.dumps(payload)).replace(
        "__PIGMENTS_JSON__", json.dumps(SANZO_DARK_PIGMENTS)
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(html_str, encoding="utf-8")
    return out_path
