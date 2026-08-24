"""
Validate a BeatHopper analysis JSON (JumpDeck v8).

Usage:
  python -m beathopper.validate_analysis analysis.json
"""

from __future__ import annotations

import argparse
import json
from typing import Any


def validate_analysis_dict(a: dict[str, Any]) -> None:
    assert a.get("version") == 8, f"Expected version 8, got {a.get('version')!r}"

    bg = a.get("beatGraph")
    assert isinstance(bg, dict), "Missing or invalid beatGraph"

    n = bg.get("beatCount")
    assert isinstance(n, int) and n > 0, f"Invalid beatCount: {n!r}"

    beat_start = bg.get("beatStartSec")
    beat_dur = bg.get("beatDurSec")
    beat_pos = bg.get("beatPosInBar")

    assert isinstance(beat_start, list) and len(beat_start) == n, "beatStartSec length mismatch"
    assert isinstance(beat_dur, list) and len(beat_dur) == n, "beatDurSec length mismatch"
    assert isinstance(beat_pos, list) and len(beat_pos) == n, "beatPosInBar length mismatch"

    edges = bg.get("edges")
    assert isinstance(edges, list), "Missing beatGraph.edges"

    for e in edges:
        assert isinstance(e, dict), "Edge is not an object"
        fr = e.get("from")
        to = e.get("to")
        tp = e.get("type")
        assert isinstance(fr, int) and 0 <= fr < n, f"Invalid edge.from: {fr!r}"
        assert isinstance(to, int) and 0 <= to < n, f"Invalid edge.to: {to!r}"
        assert tp in ("default", "jump"), f"Invalid edge.type: {tp!r}"

    # Optional BeatHopper extras
    hop_stats = bg.get("hopStats")
    if hop_stats is not None:
        assert isinstance(hop_stats, dict), "beatGraph.hopStats must be an object"
        assert isinstance(hop_stats.get("jumpCount"), int) and hop_stats["jumpCount"] >= 0, (
            "Invalid hopStats.jumpCount"
        )
        assert isinstance(hop_stats.get("hopStyle"), str), "Invalid hopStats.hopStyle"

    analyzer = a.get("analyzer")
    if analyzer is not None:
        assert isinstance(analyzer, dict), "analyzer must be an object"
        assert isinstance(analyzer.get("name"), str), "Invalid analyzer.name"
        assert isinstance(analyzer.get("mode"), str), "Invalid analyzer.mode"
        assert isinstance(analyzer.get("experimental"), bool), "Invalid analyzer.experimental"

    chunk_jumps = a.get("chunkJumpCandidates")
    if chunk_jumps is not None:
        assert isinstance(chunk_jumps, dict), "chunkJumpCandidates must be an object"
        for key, targets in chunk_jumps.items():
            assert isinstance(targets, list), f"chunkJumpCandidates[{key!r}] must be a list"
            assert all(isinstance(t, int) and t >= 0 for t in targets), (
                f"Invalid chunkJumpCandidates[{key!r}]"
            )

    phrases = a.get("phrases")
    if phrases is not None:
        assert isinstance(phrases, list), "phrases must be a list"
        for p in phrases:
            assert isinstance(p, dict), "phrase entry must be an object"
            assert isinstance(p.get("id"), int), "Invalid phrase.id"
            assert isinstance(p.get("startBar"), int), "Invalid phrase.startBar"
            assert isinstance(p.get("endBar"), int), "Invalid phrase.endBar"

    # quick sanity checks
    timing = a.get("timing", {})
    if isinstance(timing, dict):
        dur = timing.get("durationSec")
        if dur is not None:
            assert isinstance(dur, (int, float)) and dur > 0, f"Invalid timing.durationSec: {dur!r}"


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(
        prog="beathopper-validate", description="Validate BeatHopper analysis JSON (v8)"
    )
    p.add_argument("analysis_json", help="Path to analysis.json produced by beathopper")
    args = p.parse_args(argv)

    with open(args.analysis_json, "r", encoding="utf-8") as f:
        a = json.load(f)

    validate_analysis_dict(a)
    print("OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
