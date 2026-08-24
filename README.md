# 🎧 BeatHopper

**Beat analysis with taste. Hop between beats like a DJ.**

BeatHopper analyzes a track's rhythmic structure and builds a **beat-level hop
graph** — for every beat, a set of musically compatible "jump" edges to similar
beats elsewhere in the track. A player can then hop between sections mid-track:
loop-worthy drops, mashup-friendly section switches, and DJ-style navigation.

The output is a `version: 8` `analysis.json` — compatible with the classic
JumpDeck schema — plus a bunch of additive extras (`analyzer`, `hopStats`,
`phrases`, `chunkJumpCandidates`, extra per-beat features).

> BeatHopper is the rebranded successor of `jumpdeck-beat-analyzer`.
> The old CLI (`jumpdeck-analyzer`) and import path (`jumpdeck_analyzer`) still
> work as aliases.

---

## Analyzer modes

The original analyzer is preserved as **`classic`** (stable default, bit-for-bit
compatible output). Three experimental modes add new features and hop behavior:

| Mode | Status | Beat hopping | Extra features |
|---|---|---|---|
| `classic` | **Stable (default)** | Same beat-position in bar, sim ≥ 0.90, ≤ 3 hops/beat | — (original output + `analyzer`/`hopStats` blocks) |
| `precision` | Experimental | Phrase-locked, sim ≥ 0.92, ≥ 8 beats apart | 44.1 kHz, tempogram tempo, spectral contrast, tonnetz, flux, downbeat scores, phrase map, chunk hops |
| `energy` | Experimental | Any position, energy-matched (Δloudness ≤ 0.6) | Spectral flux, zero-crossing, downbeat scores, phrase map, chunk hops |
| `wild` | Experimental | Any position, sim ≥ 0.80, ≤ ~15 hops/beat, near-hops allowed | Spectral flux, phrase map, chunk hops — chaos mode |

```bash
beathopper --list-modes
```

---

## Beat hopping options

Everything about how hops are chosen is configurable. Hop styles:

| Style | Meaning |
|---|---|
| `same-position` | Only beats with the same position in the bar (classic) |
| `any-position` | Any beat, with a slight preference for same-position beats |
| `phrase-locked` | Only beats that start a detected phrase (falls back to same-position) |
| `bar-snap` | Only downbeats (bar starts) |

Plus: jump density (`sparse`/`balanced`/`dense`), minimum similarity, energy
window, hop radius, and a generic `--set KEY=VALUE` for any knob.

```bash
beathopper song.mp3 -o out.json \
  --mode energy \
  --hop-style bar-snap \
  --jump-density dense \
  --min-similarity 0.8 \
  --energy-window 0.5 \
  --hop-radius 4 \
  --set useTonnetz=true \
  --validate
```

---

## Install

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e ".[audio]"   # or plain: pip install -e .
```

Requires Python 3.9+ and FFmpeg for MP3 support.

## Usage

```bash
beathopper path/to/song.mp3 -o analysis.json                # classic mode
beathopper path/to/song.mp3 --mode wild -o wild.json        # experimental
beathopper path/to/song.mp3 --mode precision --pretty       # readable output
beathopper --list-modes                                     # mode reference
```

`--job-id` seeds the (deterministic) hop graph; if omitted, one is derived from
the filename.

---

## Output structure

Core (JumpDeck v8):

- `version`, `jobId`
- `timing` — duration, tempo (with `tempoVariance` when tempogram is on), beats, bars, `phraseBars`
- `chunks` (4 bars each, with `energy` + `spectralCentroid`)
- `beatGraph` — `beatStartSec`, `beatDurSec`, `beatPosInBar`, per-beat `features`,
  `edges` (default + jump), `jumpCandidates`, `dj`

BeatHopper extras:

- `analyzer` — mode, mode label, experimental flag, hop style/density, full settings
- `beatGraph.hopStats` — jump count, avg/max/min similarity, avg score, connectivity
- `beatGraph.features` — extra per-beat features when a mode enables them:
  `spectralFlux`, `zeroCrossingRate`, `spectralContrast`, `tonnetz`, `downbeatScore`
- `phrases` — detected phrase map with confidence and similarity to the previous phrase
- `chunkJumpCandidates` — mashup-style chunk-level hops
- `behavior.modes` — includes `"hop"` for experimental modes

Validate any output:

```bash
beathopper song.mp3 -o analysis.json --validate
beathopper-validate analysis.json
```

## Limitations

- Assumes 4/4 time signature
- Default max track length: 20 minutes (configurable via `--set maxDurationSec=...`)
- Designed for structured, beat-driven music
- Classic mode is conservative by design; experimental modes may be aggressive

## License

MIT
