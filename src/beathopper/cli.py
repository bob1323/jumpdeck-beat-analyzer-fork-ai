from __future__ import annotations

import argparse
import json
import sys
from typing import Any

from . import __version__
from .analyzer import (
    ANALYZER_MODES,
    DEFAULT_SETTINGS,
    HOP_STYLES,
    JUMP_DENSITIES,
    _coerce_value,
    analyze_file,
)
from .validate_analysis import validate_analysis_dict


def _print_modes() -> None:
    print("BeatHopper analyzer modes:\n")
    for name, s in ANALYZER_MODES.items():
        tag = "EXPERIMENTAL" if s["experimental"] else "STABLE  "
        label = s["label"]
        print(f"  {name:<10} [{tag}] {label}")
        print(f"             {s['description']}")
    print("\nHop styles:", ", ".join(HOP_STYLES))
    print("Jump densities:", ", ".join(JUMP_DENSITIES))


def _parse_override(kv: str) -> tuple[str, Any]:
    key, eq, value = kv.partition("=")
    if not eq:
        raise SystemExit(f"error: --set expects KEY=VALUE, got {kv!r}")
    key = key.strip()
    if key not in DEFAULT_SETTINGS:
        valid = ", ".join(sorted(DEFAULT_SETTINGS))
        raise SystemExit(f"error: unknown setting {key!r}. Valid settings: {valid}")
    return key, _coerce_value(value)


def _collect_overrides(args: argparse.Namespace) -> dict[str, Any]:
    overrides: dict[str, Any] = {}
    if args.hop_style is not None:
        overrides["hopStyle"] = args.hop_style
    if args.jump_density is not None:
        overrides["jumpDensity"] = args.jump_density
    if args.min_similarity is not None:
        overrides["minJumpSim"] = args.min_similarity
    if args.energy_window is not None:
        overrides["energyMaxDelta"] = args.energy_window
    if args.hop_radius is not None:
        overrides["minHopDistance"] = args.hop_radius
    for kv in args.set:
        key, value = _parse_override(kv)
        overrides[key] = value
    return overrides


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="beathopper",
        description="BeatHopper - beat/audio analyzer with classic + experimental beat-hopping modes",
    )
    parser.add_argument("audio_path", nargs="?", help="Path to an audio file (mp3/wav/etc)")
    parser.add_argument(
        "--out", "-o", default="analysis.json", help="Output JSON path (default: analysis.json)"
    )
    parser.add_argument(
        "--job-id", default=None, help="Job id to embed in JSON (default: derived from filename)"
    )
    parser.add_argument(
        "--mode",
        default="classic",
        choices=sorted(ANALYZER_MODES),
        help="Analyzer mode (default: classic). Run --list-modes for details.",
    )
    parser.add_argument("--list-modes", action="store_true", help="List analyzer modes and exit")
    parser.add_argument(
        "--hop-style",
        choices=list(HOP_STYLES),
        help="Beat-hop style: same-position | any-position | phrase-locked | bar-snap",
    )
    parser.add_argument(
        "--jump-density",
        choices=list(JUMP_DENSITIES),
        help="Hop density scaling: sparse | balanced | dense",
    )
    parser.add_argument(
        "--min-similarity", type=float, help="Minimum cosine similarity for a hop edge"
    )
    parser.add_argument(
        "--energy-window", type=float, help="Max |loudness z| difference allowed for a hop"
    )
    parser.add_argument("--hop-radius", type=int, help="Reject hops closer than this many beats")
    parser.add_argument(
        "--set",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="Override any analyzer setting, e.g. --set useTonnetz=true (repeatable)",
    )
    parser.add_argument(
        "--validate", action="store_true", help="Run the built-in validator on the output"
    )
    parser.add_argument("--pretty", action="store_true", help="Pretty-print JSON output")
    parser.add_argument("--quiet", action="store_true", help="Only print the output path")
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    args = parser.parse_args(argv)

    if args.list_modes:
        _print_modes()
        return 0

    if not args.audio_path:
        parser.error("audio_path is required (or use --list-modes)")

    overrides = _collect_overrides(args)
    analysis = analyze_file(
        args.audio_path, job_id=args.job_id, mode=args.mode, overrides=overrides
    )

    with open(args.out, "w", encoding="utf-8") as f:
        if args.pretty:
            json.dump(analysis, f, ensure_ascii=False, indent=2)
        else:
            json.dump(analysis, f, ensure_ascii=False)

    if args.validate:
        validate_analysis_dict(analysis)

    if args.quiet:
        print(f"Wrote: {args.out}")
        return 0

    bg = analysis.get("beatGraph", {})
    stats = bg.get("hopStats", {})
    a = analysis.get("analyzer", {})
    print(f"Wrote: {args.out}")
    print(
        f"jobId: {analysis.get('jobId')}, mode: {a.get('mode', 'classic')}"
        f" ({a.get('modeLabel', 'Classic')}), beats: {bg.get('beatCount')}"
    )
    print(
        f"hops: {stats.get('jumpCount', 0)}, avg sim: {stats.get('avgSimilarity', 0.0)},"
        f" style: {stats.get('hopStyle', '-')}, density: {stats.get('jumpDensity', '-')}"
    )
    if args.validate:
        print("validated: OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
