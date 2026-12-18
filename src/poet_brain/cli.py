"""CLI runner assembling all 4 stages of the poet-brain Neural Star Chart prototype."""

from __future__ import annotations

import argparse
from pathlib import Path

from poet_brain.circuit import build_star_chart
from poet_brain.extract import PRESETS, extract_activations
from poet_brain.render import render_poem_glow, render_whole_brain, write_interactive_html


def run_pipeline(
    preset: str = "qwen3",
    layer: int | None = None,
    out_dir: Path = Path("out"),
    n_hubs: int = 126,
    n_clusters: int = 7,
    glow_poems: list[str] | None = None,
    force_extract: bool = False,
) -> None:
    """Execute Stages 1-4 end to end, reusing cached SAE activations when present."""
    cache_data = extract_activations(
        preset_name=preset,
        layer=layer,
        cache_path=None,
        force=force_extract,
    )

    graph = build_star_chart(
        cache_data=cache_data,
        n_hubs=n_hubs,
        n_clusters=n_clusters,
        neuronpedia_cache=out_dir / "neuronpedia_labels.json",
    )

    print(
        f"[stage 3] Solved Star Chart: {len(graph.hubs)} signature hubs across "
        f"{len(graph.cluster_names)} constellations | same-poem nearest neighbour: "
        f"{graph.same_poem_nn_share * 100:.1f}%"
    )
    for cid, cname in graph.cluster_names.items():
        count = sum(1 for h in graph.hubs if h.cluster_id == cid)
        print(f"  constellation {cid + 1} ({count:2d} hubs): {cname}")

    suffix = "" if layer is None else f"-l{layer}"
    dark_path = render_whole_brain(graph, out_dir / f"star-chart-dark{suffix}.png", dark=True)
    paper_path = render_whole_brain(graph, out_dir / f"star-chart-paper{suffix}.png", dark=False)
    html_path = write_interactive_html(graph, out_dir / f"star-chart{suffix}.html")
    print(f"[stage 4] Wrote {dark_path}, {paper_path}, and {html_path}")

    targets = glow_poems or [
        "anxiety",
        "how-am-i",
        "aubade",
        "ritual-for-setting-your-whole-life-on-fire",
    ]
    for slug in targets:
        if any(s.poem == slug for s in graph.stanzas):
            gp = render_poem_glow(graph, slug, out_dir / f"glow-{slug}{suffix}.png", dark=True)
            print(f"[stage 4] Wrote single-poem fMRI glow: {gp}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="poet-brain: SAE Neural Star Chart generator")
    parser.add_argument(
        "--preset",
        choices=sorted(PRESETS),
        default="qwen3",
        help="Model + SAE preset (default: qwen3; use gemma2 once HF access is approved)",
    )
    parser.add_argument(
        "--layer",
        type=int,
        default=None,
        help="Override target transformer layer (e.g., --preset gemma2 --layer 22)",
    )
    parser.add_argument("--out-dir", type=Path, default=Path("out"), help="Output directory")
    parser.add_argument("--hubs", type=int, default=126, help="Number of signature feature hubs")
    parser.add_argument(
        "--clusters", type=int, default=7, help="Number of Sanzo Wada constellations"
    )
    parser.add_argument(
        "--poem",
        action="append",
        dest="poems",
        help="Poem slug(s) for single-poem glow prints (repeatable)",
    )
    parser.add_argument(
        "--force-extract",
        action="store_true",
        help="Re-run frozen LLM + SAE extraction even if cache exists",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    run_pipeline(
        preset=args.preset,
        layer=args.layer,
        out_dir=args.out_dir,
        n_hubs=args.hubs,
        n_clusters=args.clusters,
        glow_poems=args.poems,
        force_extract=args.force_extract,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
