"""Unit tests for poet-brain corpus structure, differential circuit, and rendering."""

from __future__ import annotations

from pathlib import Path

import torch

from poet_brain import __version__
from poet_brain.circuit import build_star_chart
from poet_brain.corpus import load_corpus, parse_poem_stanzas
from poet_brain.render import render_poem_glow, render_whole_brain, write_interactive_html


def test_version() -> None:
    assert __version__ == "0.1.0"


def test_double_spaced_vs_normal_stanzas() -> None:
    normal = "line one\nline two\n\nline three\nline four"
    assert len(parse_poem_stanzas(normal)) == 2

    double_spaced = "line one\n\nline two\n\nline three\n\n\nline four\n\nline five"
    # All 4 lines after the first have blank_before >= 1 (100% > 90%)
    parsed = parse_poem_stanzas(double_spaced)
    assert len(parsed) == 2
    assert parsed[0] == ["line one", "line two", "line three"]
    assert parsed[1] == ["line four", "line five"]


def test_corpus_spans_and_counts() -> None:
    poems, stanzas = load_corpus(Path("data/poems"))
    assert len(poems) == 207
    assert len(stanzas) == 492
    for p in poems:
        for s in p.stanzas:
            assert p.full_text[s.char_start : s.char_end] == s.text


def test_circuit_and_render_synthetic(tmp_path: Path) -> None:
    n_stanzas, n_base, d_sae, d_in = 24, 20, 40, 16
    torch.manual_seed(7)
    poem_acts = torch.zeros((n_stanzas, d_sae), dtype=torch.float32)
    base_acts = torch.zeros((n_base, d_sae), dtype=torch.float32)

    # Create 10 synthetic poetry-specific features firing across 4-6 stanzas each
    words_pool = [
        ("afire", "set themselves afire to keep"),
        ("rain", "cold Seattle rain on glass"),
        ("throat", "in my throat a hot stone"),
        ("kitchen", "yellow light in the kitchen"),
        ("winter", "winter is the oldest season"),
        ("ghost", "a small ghost in the hall"),
        ("knives", "books and knives and chairs"),
        ("ocean", "salt ocean at Virginia Beach"),
        ("sleep", "before we fall into sleep"),
        ("bones", "carry my bones home"),
    ]
    exemplars = {}
    for fid in range(10):
        for k in range(5):
            sid = (fid * 2 + k) % n_stanzas
            poem_acts[sid, fid] = 12.0 + k
        w, snip = words_pool[fid]
        exemplars[fid] = [
            {"val": 15.0, "stanza_id": 0, "poem": "p0", "token": f" {w}", "snippet": snip}
        ]

    stanzas = [
        {
            "stanza_id": i,
            "poem": f"poem-{i // 2}",
            "title": f"Poem {i // 2}",
            "stanza_idx": i % 2,
            "n_stanzas": 2,
            "text": "When I walk blazing\nI will spark streets",
            "char_start": 0,
            "char_end": 40,
            "n_lines": 2,
            "n_gaps": i % 2,
            "book": "Feelings",
            "year": 2014,
            "place": "seattle",
            "is_ritual": False,
        }
        for i in range(n_stanzas)
    ]

    cache = {
        "preset": "synthetic",
        "model_name": "test-model",
        "sae_id": "layer0",
        "neuronpedia_id": None,
        "poem_acts": poem_acts,
        "base_acts": base_acts,
        "active_feature_ids": torch.arange(10),
        "active_w_dec": torch.randn((10, d_in)),
        "stanzas": stanzas,
        "exemplars": exemplars,
    }

    graph = build_star_chart(cache, n_hubs=8, n_clusters=3, min_poems=2, max_poem_rate=0.6)
    assert len(graph.hubs) == 8
    assert len(graph.stanzas) == n_stanzas

    p1 = render_whole_brain(graph, tmp_path / "whole.png", dark=True, dpi=80)
    p2 = render_poem_glow(graph, "poem-0", tmp_path / "glow.png", dark=True, dpi=80)
    p3 = write_interactive_html(graph, tmp_path / "chart.html")
    assert p1.exists() and p2.exists() and p3.exists()
