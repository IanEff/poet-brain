"""Stage 1: Corpus loader preserving line breaks, stanza spans, and internal caesura gaps."""

from __future__ import annotations

import csv
import re
from dataclasses import dataclass
from pathlib import Path

from datasets import load_dataset

DATED_TITLE_RE = re.compile(
    r"^(?P<month>january|february|march|april|may|june|july|august|september|october"
    r"|november|december)-(?P<day>\d{1,2})-(?P<year>\d{4})-(?P<place>.+?)(?:-\d)?$"
)
GAP_RE = re.compile(r"\s{3,}|\t")


@dataclass(frozen=True)
class StanzaRecord:
    """One stanza of a poem with exact character offsets inside its parent poem's canonical text."""

    stanza_id: int
    poem: str
    title: str
    stanza_idx: int
    n_stanzas: int
    text: str
    char_start: int
    char_end: int
    n_lines: int
    n_gaps: int
    book: str
    year: int | None
    place: str | None
    is_ritual: bool


@dataclass(frozen=True)
class PoemRecord:
    """One poem with canonical whitespace-preserved text and stanza character spans."""

    poem: str
    title: str
    full_text: str
    stanzas: list[StanzaRecord]


def _load_sources(poems_dir: Path) -> dict[str, tuple[str, str]]:
    """Return {poem_stem: (title, book)} from SOURCES.tsv if present."""
    sources_path = poems_dir / "SOURCES.tsv"
    info: dict[str, tuple[str, str]] = {}
    if not sources_path.exists():
        return info
    with sources_path.open(encoding="utf-8") as fh:
        reader = csv.DictReader(fh, delimiter="\t")
        for row in reader:
            stem = row["file"].removesuffix(".txt")
            title = row.get("title", stem).strip() or stem
            raw_source = row.get("source", "uncollected").strip()
            if raw_source.startswith("http"):
                book = "uncollected"
            else:
                book = raw_source.removesuffix(" (Lauren Ireland)").strip() or "uncollected"
            info[stem] = (title, book)
    return info


def parse_poem_stanzas(raw_text: str) -> list[list[str]]:
    """Split a poem into stanzas (lists of non-empty lines, internal whitespace intact).

    Matches sloppy-feelings' double-spaced heuristic: when >90% of lines after the
    first have at least one blank line above them, a single blank line is vertical
    spacing and only a run of >=2 blank lines starts a new stanza.
    """
    rows: list[tuple[str, int]] = []
    blank_run = 0
    for line in raw_text.splitlines():
        if line.strip():
            rows.append((line.rstrip(), blank_run))
            blank_run = 0
        else:
            blank_run += 1

    if not rows:
        return []

    if len(rows) > 1:
        frac_blank = sum(1 for _, run in rows[1:] if run > 0) / (len(rows) - 1)
        double_spaced = frac_blank > 0.9
    else:
        double_spaced = False

    min_break = 2 if double_spaced else 1
    stanzas: list[list[str]] = [[rows[0][0]]]
    for line, run in rows[1:]:
        if run >= min_break:
            stanzas.append([line])
        else:
            stanzas[-1].append(line)
    return stanzas


def load_corpus(
    poems_dir: Path = Path("data/poems"),
) -> tuple[list[PoemRecord], list[StanzaRecord]]:
    """Load all poems and stanzas with character spans into canonical poem texts."""
    sources = _load_sources(poems_dir)
    poems: list[PoemRecord] = []
    all_stanzas: list[StanzaRecord] = []
    stanza_id = 0

    for path in sorted(poems_dir.glob("*.txt")):
        stem = path.stem
        title, book = sources.get(stem, (stem.replace("-", " ").title(), "uncollected"))
        match = DATED_TITLE_RE.match(stem)
        year = int(match.group("year")) if match else None
        place = match.group("place").replace("-", " ") if match else None
        is_ritual = stem.startswith("ritual-for")

        raw_stanzas = parse_poem_stanzas(path.read_text(encoding="utf-8"))
        if not raw_stanzas:
            continue

        n_stanzas = len(raw_stanzas)
        stanza_texts = ["\n".join(lines) for lines in raw_stanzas]
        full_text = "\n\n".join(stanza_texts)

        poem_stanzas: list[StanzaRecord] = []
        cursor = 0
        for idx, (lines, stext) in enumerate(zip(raw_stanzas, stanza_texts, strict=True)):
            char_start = cursor
            char_end = cursor + len(stext)
            n_gaps = sum(len(GAP_RE.findall(ln.strip())) for ln in lines)
            rec = StanzaRecord(
                stanza_id=stanza_id,
                poem=stem,
                title=title,
                stanza_idx=idx,
                n_stanzas=n_stanzas,
                text=stext,
                char_start=char_start,
                char_end=char_end,
                n_lines=len(lines),
                n_gaps=n_gaps,
                book=book,
                year=year,
                place=place,
                is_ritual=is_ritual,
            )
            poem_stanzas.append(rec)
            all_stanzas.append(rec)
            stanza_id += 1
            cursor = char_end + 2  # account for "\n\n" separator

        poems.append(
            PoemRecord(
                poem=stem,
                title=title,
                full_text=full_text,
                stanzas=poem_stanzas,
            )
        )

    return poems, all_stanzas


def load_baseline_passages(n_passages: int = 450, seed: int = 42) -> list[str]:
    """Load stanza-sized baseline English prose chunks from WikiText-2 (~20-130 words each)."""
    ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="train")
    candidates: list[str] = []
    for row in ds:
        text = str(row["text"]).strip()
        if not text or text.startswith("="):
            continue
        words = text.split()
        if 18 <= len(words) <= 135:
            candidates.append(text)
        elif len(words) > 135:
            for start in range(0, len(words) - 40, 80):
                chunk = " ".join(words[start : start + 80])
                candidates.append(chunk)

    # Deterministic stride subsample across articles for diverse baseline topics
    if len(candidates) <= n_passages:
        return candidates
    step = len(candidates) / n_passages
    offset = seed % max(1, int(step))
    return [candidates[min(len(candidates) - 1, int(offset + i * step))] for i in range(n_passages)]
