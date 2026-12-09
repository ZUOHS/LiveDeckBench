from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

from .common import sha256_file


@dataclass(frozen=True)
class GenerationSource:
    root: Path
    deck_sha256: str
    adapter: str

    @property
    def deck(self) -> Path:
        return self.root / "deck.html"


def detect_source_adapter(source_root: Path) -> str:
    if (source_root / "events.jsonl").is_file():
        return "studio_events_v1"
    if (source_root / "_trace" / "agent" / "tool_log.json").is_file():
        return "claude_agent_trace_v1"
    return "legacy_minimal_v1"


def discover_generation_sources(roots: Iterable[Path]) -> list[GenerationSource]:
    sources: list[GenerationSource] = []
    seen: set[Path] = set()
    for base in roots:
        resolved = base.expanduser().resolve()
        if not resolved.is_dir():
            continue
        for deck in resolved.rglob("deck.html"):
            source_root = deck.parent
            parts = source_root.parts
            if "generation" not in parts or "samples" not in parts:
                continue
            if source_root in seen:
                continue
            seen.add(source_root)
            sources.append(
                GenerationSource(
                    root=source_root,
                    deck_sha256=sha256_file(deck),
                    adapter=detect_source_adapter(source_root),
                )
            )
    return sorted(sources, key=lambda source: str(source.root))


def index_generation_sources(
    sources: Iterable[GenerationSource],
) -> dict[str, list[GenerationSource]]:
    index: dict[str, list[GenerationSource]] = defaultdict(list)
    for source in sources:
        index[source.deck_sha256].append(source)
    return dict(index)


def resolve_indexed_source(
    published_deck: Path,
    index: dict[str, list[GenerationSource]],
) -> dict[str, object]:
    if not published_deck.is_file():
        return {
            "status": "invalid",
            "reason": "published deck is missing or unreadable",
            "deck_sha256": None,
            "matches": [],
        }
    deck_sha = sha256_file(published_deck)
    matches = index.get(deck_sha, [])
    if len(matches) == 1:
        return {
            "status": "matched",
            "reason": "exactly one generation source has the published deck SHA256",
            "deck_sha256": deck_sha,
            "matches": matches,
        }
    if not matches:
        return {
            "status": "unavailable",
            "reason": "no generation source has the published deck SHA256",
            "deck_sha256": deck_sha,
            "matches": [],
        }
    return {
        "status": "ambiguous",
        "reason": f"{len(matches)} generation sources share the published deck SHA256",
        "deck_sha256": deck_sha,
        "matches": matches,
    }
