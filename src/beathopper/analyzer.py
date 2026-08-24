from __future__ import annotations

import hashlib
import os
import warnings
from typing import Any

import librosa
import numpy as np

ANALYZER_NAME = "beathopper"
VERSION = "1.0.0"

# -----------------------------
# Analyzer modes & settings
# -----------------------------
#
# Every knob the analyzer has lives in a settings dict. Modes are named
# presets on top of the defaults. `classic` is the original analyzer,
# kept bit-for-bit compatible (stable default); the rest are experimental.

HOP_STYLES: tuple[str, ...] = ("same-position", "any-position", "phrase-locked", "bar-snap")
JUMP_DENSITIES: tuple[str, ...] = ("sparse", "balanced", "dense")
_DENSITY_MULT: dict[str, float] = {"sparse": 1.0, "balanced": 1.5, "dense": 2.5}

DEFAULT_SETTINGS: dict[str, Any] = {
    "label": "Classic",
    "description": "",
    "experimental": False,
    "sr": 22050,
    "hopLength": 512,
    "topK": 3,  # max hop edges per beat (before density scaling)
    "minJumpSim": 0.90,  # minimum cosine similarity for a hop
    "sampleSize": 200,  # random candidate pool size per beat
    "energyMaxDelta": 1.0,  # max |z(loudness)| difference allowed for a hop
    "energyPenalty": 1.2,  # exponential penalty applied to energy mismatches
    "minHopDistance": 4,  # hops closer than this many beats are rejected
    "hopStyle": "same-position",  # see HOP_STYLES
    "jumpDensity": "sparse",  # sparse | balanced | dense
    "useTempogram": False,
    "useSpectralContrast": False,
    "useTonnetz": False,
    "useFlux": False,
    "useZcr": False,
    "downbeatWeight": 0.0,  # weight of downbeat-ish onset score in beat vectors
    "chunkHops": False,  # emit chunk-level jump candidates (mashup-style)
    "phrases": False,  # emit detected phrase map
    "maxDurationSec": 60 * 20,
}

ANALYZER_MODES: dict[str, dict[str, Any]] = {
    "classic": {
        **DEFAULT_SETTINGS,
        "label": "Classic",
        "description": (
            "The original analyzer (stable default). Conservative, musically safe "
            "hops: same beat-position in the bar, high similarity (>= 0.90), max 3 "
            "hops per beat. Output is bit-for-bit the classic v8 shape."
        ),
    },
    "precision": {
        **DEFAULT_SETTINGS,
        "label": "Precision",
        "description": (
            "Experimental. Higher-resolution features (spectral contrast, tonnetz, "
            "spectral flux), tempogram-based tempo refinement, and phrase-locked "
            "hopping into structurally similar sections."
        ),
        "experimental": True,
        "sr": 44100,
        "hopLength": 256,
        "topK": 3,
        "minJumpSim": 0.92,
        "sampleSize": 240,
        "minHopDistance": 8,
        "hopStyle": "phrase-locked",
        "jumpDensity": "sparse",
        "useTempogram": True,
        "useSpectralContrast": True,
        "useTonnetz": True,
        "useFlux": True,
        "downbeatWeight": 0.15,
        "chunkHops": True,
        "phrases": True,
    },
    "energy": {
        **DEFAULT_SETTINGS,
        "label": "Energy Flow",
        "description": (
            "Experimental. Loudness-aware hopping: jumps must match energy closely "
            "(max |loudness z| difference 0.6), any beat position allowed, with "
            "spectral flux + zero-crossing features. Great for drops and mashups."
        ),
        "experimental": True,
        "topK": 4,
        "minJumpSim": 0.86,
        "sampleSize": 300,
        "energyMaxDelta": 0.6,
        "energyPenalty": 1.8,
        "hopStyle": "any-position",
        "jumpDensity": "balanced",
        "useFlux": True,
        "useZcr": True,
        "downbeatWeight": 0.1,
        "chunkHops": True,
        "phrases": True,
    },
    "wild": {
        **DEFAULT_SETTINGS,
        "label": "Wild Hop",
        "description": (
            "Experimental. Maximum beat hopping: lower similarity bar (>= 0.80), up "
            "to ~15 hops per beat, near-hops allowed, any beat position. Expect "
            "surprises — chaos mode."
        ),
        "experimental": True,
        "topK": 6,
        "minJumpSim": 0.80,
        "sampleSize": 400,
        "energyMaxDelta": 1.6,
        "energyPenalty": 0.8,
        "minHopDistance": 2,
        "hopStyle": "any-position",
        "jumpDensity": "dense",
        "useFlux": True,
        "chunkHops": True,
        "phrases": True,
    },
}


# -----------------------------
# Settings helpers
# -----------------------------
def _coerce_value(raw: str) -> Any:
    """Best-effort coercion for `--set KEY=VALUE` on the CLI."""
    s = raw.strip()
    low = s.lower()
    if low in ("true", "false"):
        return low == "true"
    try:
        return int(s)
    except ValueError:
        pass
    try:
        return float(s)
    except ValueError:
        return s


def resolve_settings(
    mode: str = "classic", overrides: dict[str, Any] | None = None
) -> dict[str, Any]:
    """Resolve a mode + override dict into a validated settings dict."""
    if mode not in ANALYZER_MODES:
        raise ValueError(
            f"Unknown analyzer mode {mode!r}; choose from: {', '.join(ANALYZER_MODES)}"
        )

    settings = dict(ANALYZER_MODES[mode])
    for key, value in (overrides or {}).items():
        if key not in DEFAULT_SETTINGS:
            raise ValueError(
                f"Unknown setting {key!r}; valid keys: {', '.join(sorted(DEFAULT_SETTINGS))}"
            )
        settings[key] = value

    return _validate_settings(settings)


def _validate_settings(s: dict[str, Any]) -> dict[str, Any]:
    if s["hopStyle"] not in HOP_STYLES:
        raise ValueError(
            f"Invalid hopStyle {s['hopStyle']!r}; choose from: {', '.join(HOP_STYLES)}"
        )
    if s["jumpDensity"] not in JUMP_DENSITIES:
        raise ValueError(
            f"Invalid jumpDensity {s['jumpDensity']!r}; choose from: {', '.join(JUMP_DENSITIES)}"
        )

    s["sr"] = int(s["sr"])
    s["hopLength"] = max(64, int(s["hopLength"]))
    s["topK"] = max(1, int(s["topK"]))
    s["sampleSize"] = max(1, int(s["sampleSize"]))
    s["minHopDistance"] = max(1, int(s["minHopDistance"]))
    s["minJumpSim"] = float(s["minJumpSim"])
    if not 0.0 < s["minJumpSim"] <= 1.0:
        raise ValueError(f"minJumpSim must be in (0, 1], got {s['minJumpSim']}")
    s["energyMaxDelta"] = max(0.0, float(s["energyMaxDelta"]))
    s["energyPenalty"] = max(0.0, float(s["energyPenalty"]))
    s["downbeatWeight"] = float(s["downbeatWeight"])
    s["maxDurationSec"] = max(1.0, float(s["maxDurationSec"]))
    s["experimental"] = bool(s["experimental"])
    return s


def _effective_topk(settings: dict[str, Any]) -> int:
    mult = _DENSITY_MULT[settings["jumpDensity"]]
    return max(1, round(int(settings["topK"]) * mult))


# -----------------------------
# Helpers
# -----------------------------
def _cosine(a: np.ndarray, b: np.ndarray) -> float:
    denom = (np.linalg.norm(a) * np.linalg.norm(b)) + 1e-9
    return float(np.dot(a, b) / denom)


def _stable_u32(seed: str) -> int:
    return int.from_bytes(hashlib.sha256(seed.encode("utf-8")).digest()[:4], "big")


def _normalize_rows(x: np.ndarray) -> np.ndarray:
    if x.size == 0:
        return x
    return x / (np.linalg.norm(x, axis=1, keepdims=True) + 1e-9)


def _pick_phrase_bars(bar_vecs: np.ndarray, candidates: tuple[int, ...] = (8, 12, 16)) -> int:
    """
    Pick phrase length (in bars) that best matches repetition.
    Score each candidate by avg cosine similarity: bar i vs bar i+L.
    """
    if bar_vecs.shape[0] < 24:
        return 8

    best_L = 8
    best_score = -1e9

    for L in candidates:
        if bar_vecs.shape[0] <= L + 8:
            continue

        sims: list[float] = []
        for i in range(bar_vecs.shape[0] - L):
            sims.append(_cosine(bar_vecs[i], bar_vecs[i + L]))

        score = float(np.mean(sims)) if sims else -1e9
        if score > best_score:
            best_score = score
            best_L = L

    return int(best_L)


def _round_list(x, nd: int = 4) -> list[float]:
    return [float(np.round(v, nd)) for v in x]


def _zscore(x: np.ndarray) -> np.ndarray:
    mu = np.mean(x, axis=0, keepdims=True)
    sd = np.std(x, axis=0, keepdims=True) + 1e-9
    return (x - mu) / sd


def _clamp_frames(f0: int, f1: int, n: int) -> tuple[int, int]:
    f0 = max(0, min(f0, n - 1))
    f1 = max(f0 + 1, min(f1, n))
    return int(f0), int(f1)


def default_job_id_from_path(path: str) -> str:
    """
    Stable-ish but short: filename + hash prefix of absolute path.
    (Good enough for local usage; callers can pass their own job_id.)
    """
    base = os.path.basename(path)
    name, _ext = os.path.splitext(base)
    h = hashlib.sha1(os.path.abspath(path).encode("utf-8")).hexdigest()[:8]
    return f"{name}-{h}"


def _tempo_to_float(tempo: Any) -> float:
    """
    librosa.beat.beat_track tempo return type varies by version:
    - float
    - np.ndarray([tempo])
    Coerce safely.
    """
    if tempo is None:
        return 0.0
    try:
        arr = np.asarray(tempo)
        if arr.ndim == 0:
            return float(arr)
        if arr.size == 0:
            return 0.0
        return float(arr.reshape(-1)[0])
    except Exception:  # noqa: BLE001 - tolerate any librosa return-type quirk
        try:
            return float(tempo)
        except Exception:  # noqa: BLE001
            return 0.0


def _build_phrases(
    bars: list[dict[str, Any]], phrase_bars: int, bar_vecs: np.ndarray
) -> list[dict[str, Any]]:
    """Segment bars into phrases; report per-phrase confidence + section similarity.

    For very short tracks (fewer bars than the detected phrase length) a single
    phrase covering the whole track is emitted instead of nothing.
    """
    if not bars or bar_vecs.shape[0] == 0:
        return []

    effective = min(max(phrase_bars, 1), len(bars))
    phrases: list[dict[str, Any]] = []
    prev_center = None
    n_phrases = len(bars) // effective

    for p in range(n_phrases):
        b0 = p * effective
        b1 = min(len(bars), b0 + effective)
        start = float(bars[b0]["t"])
        end = float(bars[b1 - 1]["t"] + bars[b1 - 1]["dur"])

        vecs = bar_vecs[b0:b1]
        center = _normalize_rows(np.mean(vecs, axis=0).reshape(1, -1))[0]
        sims = [_cosine(v, center) for v in vecs]
        confidence = float(np.mean(sims)) if sims else 0.0

        entry: dict[str, Any] = {
            "id": int(p),
            "startBar": int(b0),
            "endBar": int(b1 - 1),
            "startSec": float(np.round(start, 4)),
            "endSec": float(np.round(end, 4)),
            "confidence": float(np.round(confidence, 4)),
        }
        if prev_center is not None:
            entry["similarToPrevious"] = float(np.round(_cosine(center, prev_center), 4))

        phrases.append(entry)
        prev_center = center

    return phrases


def _build_chunk_jump_candidates(
    chunks: list[dict[str, Any]], bar_vecs: np.ndarray, n_bars: int
) -> dict[str, list[int]]:
    """
    Chunk-level jump candidates for mashup-style mixing: for each chunk, the 2
    most similar chunks (by bar features + energy) that are not adjacent.
    """
    if not chunks:
        return {}

    dim = bar_vecs.shape[1] if bar_vecs.ndim == 2 and bar_vecs.shape[0] else 15
    chunk_vecs: list[np.ndarray] = []
    for ch in chunks:
        b0 = int(ch.get("barStart", 0))
        b1 = min(n_bars, b0 + int(ch.get("barCount", 4)))
        if bar_vecs.ndim == 2 and b1 > b0:
            mean_v = np.mean(bar_vecs[b0:b1], axis=0)
        else:
            mean_v = np.zeros(dim, dtype=float)
        energy = float(ch.get("features", {}).get("energy", 0.0))
        chunk_vecs.append(
            np.concatenate([np.asarray(mean_v, dtype=float).reshape(-1), np.array([energy])])
        )

    chunk_vecs = _normalize_rows(np.asarray(chunk_vecs, dtype=float))
    n = len(chunk_vecs)
    out: dict[str, list[int]] = {}

    for i in range(n):
        scored: list[tuple[float, int]] = []
        for j in range(n):
            if j == i:
                continue
            if abs(j - i) <= 1 or (i == 0 and j == n - 1) or (i == n - 1 and j == 0):
                continue
            sim = _cosine(chunk_vecs[i], chunk_vecs[j])
            if sim >= 0.5:
                scored.append((sim, j))
        scored.sort(reverse=True, key=lambda x: x[0])
        out[str(i)] = [j for _sim, j in scored[:2]]

    return out


# -----------------------------
# Main analyzer
# -----------------------------
def build_real_analysis(
    job_id: str,
    local_path: str,
    mode: str = "classic",
    settings: dict[str, Any] | None = None,
    overrides: dict[str, Any] | None = None,
) -> dict[str, Any]:
    if settings is None:
        settings = resolve_settings(mode=mode, overrides=overrides)
    else:
        settings = _validate_settings(dict(settings))

    experimental = bool(settings["experimental"])
    sr = int(settings["sr"])
    hop_length = int(settings["hopLength"])
    time_signature = 4
    bars_per_chunk = 4

    # Downsample for speed; ok for beat/bar + matching
    y, sr = librosa.load(local_path, sr=sr, mono=True)
    duration = float(len(y) / sr) if sr else 0.0

    if duration > float(settings["maxDurationSec"]):
        raise ValueError(
            f"Track too long for mode {mode!r} (max {settings['maxDurationSec']} seconds)"
        )

    # --- Tempo + Beats ---
    # (hop_length must match the analysis hop so frame indices line up)
    onset_env = librosa.onset.onset_strength(y=y, sr=sr, hop_length=hop_length)
    tempo_raw, beat_frames = librosa.beat.beat_track(onset_envelope=onset_env, sr=sr)
    tempo = _tempo_to_float(tempo_raw)

    # Experimental: refine tempo with the (autocorrelation) tempogram.
    tempo_variance = 0.0
    if settings["useTempogram"]:
        try:
            try:
                tempo_fn = librosa.feature.rhythm.tempo  # future home (librosa >= 1.0)
            except AttributeError:
                tempo_fn = librosa.beat.tempo  # deprecated alias in 0.10/0.11
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", FutureWarning)
                tempi = tempo_fn(onset_envelope=onset_env, sr=sr, aggregate=None)
            arr = np.asarray(tempi, dtype=float)
            arr = arr[np.isfinite(arr) & (arr > 0)]
            if arr.size:
                tempo = float(np.median(arr))
                mu = float(np.mean(arr))
                tempo_variance = float(np.std(arr) / (mu + 1e-9)) if mu > 0 else 0.0
        except Exception:  # noqa: BLE001 - tempogram is best-effort experimental
            tempo_variance = 0.0

    beat_times = librosa.frames_to_time(beat_frames, sr=sr).astype(float)

    if beat_times.size < 8:
        tempo = tempo if tempo else 120.0
        beat_times = np.arange(0, max(duration, 1.0), 60.0 / tempo, dtype=float)

    # --- Bars from beats (every 4 beats) ---
    bars: list[dict[str, float]] = []
    for i in range(0, len(beat_times) - time_signature, time_signature):
        start = float(beat_times[i])
        end = float(beat_times[i + time_signature])
        dur = max(0.001, end - start)
        bars.append({"t": start, "dur": dur, "c": 0.75})

    chunk_count = len(bars) // bars_per_chunk
    chunk_count = max(chunk_count, 1)

    # Trim bars to full chunks
    bars = bars[: chunk_count * bars_per_chunk]

    # Defensive: guarantee a full chunk even for very short tracks.
    # (The original analyzer crashed on input with fewer than 4 detected bars.)
    if len(bars) < bars_per_chunk:
        if bars:
            step = float(bars[-1]["dur"])
            last_t = float(bars[-1]["t"])
        else:
            step = 60.0 / max(float(tempo) if tempo else 120.0, 60.0) * time_signature
            last_t = 0.0
            bars = [{"t": 0.0, "dur": max(0.001, step), "c": 0.75}]
        for _ in range(bars_per_chunk - len(bars)):
            last_t += step
            bars.append({"t": float(np.round(last_t, 6)), "dur": max(0.001, step), "c": 0.75})

    # -------------------------------
    # HPSS (better pitch vs drums separation)
    # -------------------------------
    y_h, y_p = librosa.effects.hpss(y)

    # -------------------------------
    # Frame features
    # -------------------------------
    chroma_f = librosa.feature.chroma_stft(y=y_h, sr=sr, hop_length=hop_length)  # (12, frames)
    mfcc_f = librosa.feature.mfcc(y=y_p, sr=sr, n_mfcc=12, hop_length=hop_length)  # (12, frames)
    rms_f = librosa.feature.rms(y=y, hop_length=hop_length)[0]  # (frames,)
    centroid_f = librosa.feature.spectral_centroid(y=y_h, sr=sr, hop_length=hop_length)[0]

    onset_f = onset_env  # aligned with hop_length by default

    # Experimental frame features (only when a mode enables them)
    contrast_f = None
    tonnetz_f = None
    zcr_f = None
    flux_f = None

    if settings["useSpectralContrast"]:
        contrast_f = librosa.feature.spectral_contrast(
            y=y_h, sr=sr, hop_length=hop_length
        )  # (7, frames)
    if settings["useTonnetz"]:
        tonnetz_f = librosa.feature.tonnetz(y=y_h, sr=sr, hop_length=hop_length)  # (6, frames)
    if settings["useZcr"]:
        zcr_f = librosa.feature.zero_crossing_rate(y=y, hop_length=hop_length)[0]  # (frames,)
    if settings["useFlux"]:
        S = np.abs(librosa.stft(y=y, hop_length=hop_length, n_fft=2048))
        d = np.diff(S, axis=1)
        flux_f = np.sqrt(np.mean(np.maximum(d, 0.0) ** 2, axis=0))  # (frames-1,)
        flux_f = np.concatenate([flux_f, [0.0]])

    # Sanitize: silent frames can yield NaN/-inf from log-based features
    # (spectral contrast, tonnetz, ...). Replace them so z-scoring and
    # cosine similarity stay finite.
    for arr in (chroma_f, mfcc_f, rms_f, centroid_f, contrast_f, tonnetz_f, zcr_f, flux_f, onset_f):
        if arr is not None:
            arr[np.logical_not(np.isfinite(arr))] = 0.0

    # -------------------------------
    # Beat windows
    # -------------------------------
    bt = np.asarray(beat_times, dtype=float)
    if bt.size >= 2:
        beat_starts = bt[:-1]
        beat_ends = bt[1:]
    else:
        step = 60.0 / max(float(tempo) if tempo else 120.0, 60.0)
        beat_starts = np.arange(0, max(duration, 1.0), step, dtype=float)
        beat_ends = np.concatenate([beat_starts[1:], np.array([beat_starts[-1] + step])])

    n_beats = int(min(len(beat_starts), len(beat_ends)))
    if n_beats <= 0:
        n_beats = 1
        beat_starts = np.array([0.0], dtype=float)
        beat_ends = np.array([min(duration, 0.5)], dtype=float)

    # -----------------------------------------
    # CRITICAL FIX (as deployed in AWS):
    # Align loop duration to LAST BEAT END
    # -----------------------------------------
    duration_loopable = float(beat_ends[n_beats - 1]) if n_beats > 0 else duration

    beat_pos = np.arange(n_beats, dtype=int) % time_signature

    # -------------------------------
    # Beat feature matrices
    # -------------------------------
    chroma_mat: list[np.ndarray] = []
    mfcc_mat: list[np.ndarray] = []
    loud_vec: list[list[float]] = []
    cent_vec: list[list[float]] = []

    beat_rms: list[float] = []
    beat_loud_db: list[float] = []

    flux_list: list[float] = []
    zcr_list: list[float] = []
    contrast_list: list[np.ndarray] = []
    tonnetz_list: list[np.ndarray] = []
    downbeat_list: list[float] = []

    n_frames = int(rms_f.shape[0])
    downbeat_on = settings["downbeatWeight"] != 0.0

    for i in range(n_beats):
        t0 = float(beat_starts[i])
        t1 = float(beat_ends[i])

        f0 = int(librosa.time_to_frames(t0, sr=sr, hop_length=hop_length))
        f1 = int(librosa.time_to_frames(t1, sr=sr, hop_length=hop_length))
        f0, f1 = _clamp_frames(f0, f1, n_frames)

        chroma_b = np.mean(chroma_f[:, f0:f1], axis=1)
        mfcc_b = np.mean(mfcc_f[:, f0:f1], axis=1)
        cent_b = float(np.mean(centroid_f[f0:f1])) if f1 > f0 else 0.0

        rms_b = float(np.mean(rms_f[f0:f1])) if f1 > f0 else 0.0
        loud_b = float(20.0 * np.log10(rms_b + 1e-9))

        chroma_mat.append(chroma_b)
        mfcc_mat.append(mfcc_b)
        loud_vec.append([loud_b])
        cent_vec.append([cent_b])

        beat_rms.append(rms_b)
        beat_loud_db.append(loud_b)

        if flux_f is not None:
            flux_list.append(float(np.mean(flux_f[f0:f1])) if f1 > f0 else 0.0)
        if zcr_f is not None:
            zcr_list.append(float(np.mean(zcr_f[f0:f1])) if f1 > f0 else 0.0)
        if contrast_f is not None:
            contrast_list.append(np.mean(contrast_f[:, f0:f1], axis=1))
        if tonnetz_f is not None:
            tonnetz_list.append(np.mean(tonnetz_f[:, f0:f1], axis=1))
        if downbeat_on:
            half = max(1, (f1 - f0) // 2)
            downbeat_list.append(float(np.mean(onset_f[f0 : f0 + half])) if f1 > f0 else 0.0)

    chroma_mat = np.asarray(chroma_mat, dtype=float)
    mfcc_mat = np.asarray(mfcc_mat, dtype=float)
    loud_vec = np.asarray(loud_vec, dtype=float)
    cent_vec = np.asarray(cent_vec, dtype=float)

    beat_rms = np.asarray(beat_rms, dtype=float)
    beat_loud_db = np.asarray(beat_loud_db, dtype=float)

    # -------------------------------
    # Proper feature normalization
    # -------------------------------
    chroma_mat = chroma_mat / (np.sum(chroma_mat, axis=1, keepdims=True) + 1e-9)

    mfcc_z = _zscore(mfcc_mat)
    loud_z = _zscore(loud_vec)
    cent_z = _zscore(cent_vec)

    # Weighted fusion for cosine similarity
    CHROMA_W = 2.0
    MFCC_W = 1.0
    LOUD_W = 0.25
    CENT_W = 0.25

    parts: list[np.ndarray] = [
        CHROMA_W * chroma_mat,
        MFCC_W * mfcc_z,
        LOUD_W * loud_z,
        CENT_W * cent_z,
    ]

    if flux_list:
        parts.append(0.5 * _zscore(np.asarray(flux_list, dtype=float).reshape(-1, 1)))
    if zcr_list:
        parts.append(0.15 * _zscore(np.asarray(zcr_list, dtype=float).reshape(-1, 1)))
    if contrast_list:
        parts.append(0.4 * _zscore(np.asarray(contrast_list, dtype=float)))
    if tonnetz_list:
        parts.append(0.6 * _zscore(np.asarray(tonnetz_list, dtype=float)))
    if downbeat_list:
        parts.append(
            settings["downbeatWeight"]
            * _zscore(np.asarray(downbeat_list, dtype=float).reshape(-1, 1))
        )

    beat_vecs = np.concatenate(parts, axis=1)
    beat_vecs = np.nan_to_num(beat_vecs, nan=0.0, posinf=0.0, neginf=0.0)
    beat_vecs = _normalize_rows(beat_vecs)

    # -------------------------------
    # Bar vectors (phrase detection only)
    # -------------------------------
    n_bars = len(bars)
    bar_vecs: list[np.ndarray] = []

    for b in range(n_bars):
        t0 = float(bars[b]["t"])
        t1 = float(bars[b]["t"] + bars[b]["dur"])
        f0 = int(librosa.time_to_frames(t0, sr=sr, hop_length=hop_length))
        f1 = int(librosa.time_to_frames(t1, sr=sr, hop_length=hop_length))
        f0, f1 = _clamp_frames(f0, f1, n_frames)

        rms_b = float(np.mean(rms_f[f0:f1])) if f1 > f0 else 0.0
        cent_b = float(np.mean(centroid_f[f0:f1])) if f1 > f0 else 0.0
        onset_b = float(np.mean(onset_f[f0:f1])) if (f1 > f0 and f1 <= onset_f.shape[0]) else 0.0
        chroma_b = np.mean(chroma_f[:, f0:f1], axis=1) if f1 > f0 else np.zeros((12,), dtype=float)

        v = np.concatenate([chroma_b, np.array([cent_b, onset_b, rms_b], dtype=float)], axis=0)
        bar_vecs.append(v)

    bar_vecs = (
        _normalize_rows(np.asarray(bar_vecs, dtype=float))
        if bar_vecs
        else np.zeros((0, 15), dtype=float)
    )
    phrase_bars = _pick_phrase_bars(bar_vecs, candidates=(8, 12, 16))

    # -------------------------------
    # Chunks (4 bars) + chunk features (for UI + chunk hops)
    # -------------------------------
    chunks: list[dict[str, Any]] = []
    energies: list[float] = []
    centroids: list[float] = []
    max_energy = 0.0

    for cid in range(chunk_count):
        bar_start = cid * bars_per_chunk
        start_sec = float(bars[bar_start]["t"])
        last_bar = bars[bar_start + bars_per_chunk - 1]
        end_sec = float(last_bar["t"] + last_bar["dur"])

        start_sample = max(0, int(start_sec * sr))
        end_sample = min(len(y), int(end_sec * sr))
        seg = y[start_sample:end_sample]
        rms = float(np.sqrt(np.mean(seg**2))) if seg.size else 0.0

        f0 = int(librosa.time_to_frames(start_sec, sr=sr, hop_length=hop_length))
        f1 = int(librosa.time_to_frames(end_sec, sr=sr, hop_length=hop_length))
        f0, f1 = _clamp_frames(f0, f1, n_frames)
        centroid_chunk = float(np.mean(centroid_f[f0:f1])) if f1 > f0 else 0.0

        energies.append(rms)
        centroids.append(centroid_chunk)
        max_energy = max(max_energy, rms)

        chunks.append(
            {
                "id": cid,
                "startSec": start_sec,
                "endSec": end_sec,
                "barStart": bar_start,
                "barCount": bars_per_chunk,
                "c": 0.75,
                "features": {},
            }
        )

    for cid, ch in enumerate(chunks):
        ch["features"]["energy"] = float(energies[cid] / max_energy) if max_energy > 0 else 0.0
        if experimental:
            ch["features"]["spectralCentroid"] = float(
                np.round(centroids[cid] / (max(centroids) + 1e-9), 4)
            )

    # Chunk graph: default edges/path
    chunk_edges = [
        {"from": i, "to": (i + 1) % chunk_count, "type": "default", "weight": 1.0}
        for i in range(chunk_count)
    ]
    default_path = list(range(chunk_count))

    # -------------------------------
    # BeatGraph (EchoNest-style)
    # -------------------------------
    seed_bg = _stable_u32(
        f"{job_id}:beatgraph:v3-no-guarantee"
        if not experimental
        else f"{job_id}:beatgraph:{mode}:hop-v1"
    )
    rng_bg = np.random.default_rng(seed_bg)

    beat_jump_candidates: dict[str, list[int]] = {}
    beat_edges: list[dict[str, Any]] = []

    top_k = _effective_topk(settings)
    MIN_JUMP_SIM = float(settings["minJumpSim"])
    SAMPLE = int(settings["sampleSize"])
    ENERGY_MAX_DELTA = float(settings["energyMaxDelta"])
    ENERGY_PENALTY = float(settings["energyPenalty"])
    MIN_HOP_DISTANCE = int(settings["minHopDistance"])
    HOP_STYLE = str(settings["hopStyle"])

    buckets = {p: np.where(beat_pos == p)[0].tolist() for p in range(time_signature)}

    beat_dur = np.asarray(beat_ends[:n_beats], dtype=float) - np.asarray(
        beat_starts[:n_beats], dtype=float
    )
    beat_dur = np.maximum(0.001, beat_dur)

    phrase_starts = {b for b in range(0, n_bars, max(1, phrase_bars))}

    def _candidate_pool(i: int) -> list[int]:
        pos = int(beat_pos[i])
        if HOP_STYLE == "same-position":
            pool = list(buckets.get(pos, []))
        elif HOP_STYLE == "bar-snap":
            pool = [j for j in range(n_beats) if int(beat_pos[j]) == 0]
        elif HOP_STYLE == "phrase-locked":
            pool = [j for j in range(n_beats) if (j // time_signature) in phrase_starts]
            if not pool:
                pool = list(buckets.get(pos, []))
        else:  # any-position
            pool = list(range(n_beats))
        return [j for j in pool if j != i]

    def _pick_similar_beats(i: int) -> list[tuple[int, float, float]]:
        pool = _candidate_pool(i)
        if not pool:
            return []

        k = min(SAMPLE, len(pool))
        cand = rng_bg.choice(pool, size=k, replace=False).tolist()

        src = beat_vecs[i]
        scored: list[tuple[float, int, float]] = []  # (score, j, sim)

        for j in cand:
            j = int(j)
            if abs(j - i) <= MIN_HOP_DISTANCE:
                continue

            ed = float(abs(loud_z[i, 0] - loud_z[j, 0]))
            if not np.isfinite(ed) or ed > ENERGY_MAX_DELTA:
                continue

            sim = float(_cosine(src, beat_vecs[j]))
            if not np.isfinite(sim) or sim < MIN_JUMP_SIM:
                continue

            score = float(sim * np.exp(-ENERGY_PENALTY * ed))
            if HOP_STYLE == "any-position" and int(beat_pos[j]) == int(beat_pos[i]):
                score *= 1.1  # slight preference for same-position beats

            scored.append((score, j, sim))

        scored.sort(reverse=True, key=lambda x: x[0])

        out: list[tuple[int, float, float]] = []
        for score, j, sim in scored[:top_k]:
            out.append((int(j), float(sim), float(score)))
        return out

    for i in range(n_beats):
        nxt = (i + 1) % n_beats
        beat_edges.append({"from": int(i), "to": int(nxt), "type": "default", "weight": 1.0})

        picks = _pick_similar_beats(i)
        beat_jump_candidates[str(i)] = [int((j + 1) % n_beats) for (j, _sim, _score) in picks]

        if picks:
            scores = [max(0.0, float(score)) for (_j, _sim, score) in picks]
            total = float(sum(scores)) if scores else 1.0

            for j, sim, score in picks:
                j_next = int((j + 1) % n_beats)
                w = (score / total) if total > 0 else 1.0
                w = max(0.001, float(w))

                edge: dict[str, Any] = {
                    "from": int(i),
                    "to": j_next,
                    "type": "jump",
                    "weight": w,
                    "sim": float(sim),
                }
                if experimental:
                    edge["score"] = max(0.0, float(score))
                beat_edges.append(edge)

    # -------------------------------
    # Hop stats
    # -------------------------------
    jumps = [e for e in beat_edges if e.get("type") == "jump"]
    jump_sims = [float(e.get("sim", 0.0)) for e in jumps]
    jump_scores = [float(e.get("score", 0.0)) for e in jumps]

    hop_stats: dict[str, Any] = {
        "jumpCount": len(jumps),
        "avgSimilarity": float(np.round(np.mean(jump_sims), 4)) if jump_sims else 0.0,
        "maxSimilarity": float(np.round(np.max(jump_sims), 4)) if jump_sims else 0.0,
        "minSimilarity": float(np.round(np.min(jump_sims), 4)) if jump_sims else 0.0,
        "avgScore": float(np.round(np.mean(jump_scores), 4)) if jump_scores else 0.0,
        "connectivity": float(np.round(len(jumps) / n_beats, 4)),
        "topK": int(top_k),
        "hopStyle": HOP_STYLE,
        "jumpDensity": str(settings["jumpDensity"]),
    }

    beatGraph_features: dict[str, Any] = {
        "chroma12": _round_list(chroma_mat.reshape(-1), 4),
        "mfcc": {"size": 12, "data": _round_list(mfcc_z.reshape(-1), 4)},
        "loudnessDb": _round_list(beat_loud_db[:n_beats], 3),
        "rms": _round_list(beat_rms[:n_beats], 5),
    }
    if flux_list:
        beatGraph_features["spectralFlux"] = _round_list(flux_list, 5)
    if zcr_list:
        beatGraph_features["zeroCrossingRate"] = _round_list(zcr_list, 5)
    if contrast_list:
        beatGraph_features["spectralContrast"] = {
            "size": 7,
            "data": _round_list(np.asarray(contrast_list).reshape(-1), 4),
        }
    if tonnetz_list:
        beatGraph_features["tonnetz"] = {
            "size": 6,
            "data": _round_list(np.asarray(tonnetz_list).reshape(-1), 4),
        }
    if downbeat_list:
        beatGraph_features["downbeatScore"] = _round_list(downbeat_list, 4)

    dj: dict[str, Any] = {"jumpProbability": 0.08, "minSimilarity": MIN_JUMP_SIM}
    if experimental:
        dj.update(
            {
                "hopStyle": HOP_STYLE,
                "jumpDensity": str(settings["jumpDensity"]),
                "topK": int(top_k),
                "energyMaxDelta": ENERGY_MAX_DELTA,
            }
        )

    beatGraph: dict[str, Any] = {
        "beatCount": int(n_beats),
        "beatStartSec": _round_list(beat_starts[:n_beats], 4),
        "beatDurSec": _round_list(beat_dur[:n_beats], 4),
        "beatPosInBar": [int(x) for x in beat_pos[:n_beats].tolist()],
        "features": beatGraph_features,
        "edges": beat_edges,
        "jumpCandidates": beat_jump_candidates,
        "dj": dj,
        "hopStats": hop_stats,
    }

    tempo_val = tempo if tempo else 120.0

    timing: dict[str, Any] = {
        "durationSec": float(duration_loopable),
        "sampleRateHz": int(sr),
        "tempoBpm": float(tempo_val),
        "tempoConfidence": 0.75,
        "timeSignature": int(time_signature),
        "phraseBars": int(phrase_bars),
        "timeSignatureConfidence": 0.9,
        "beats": [{"t": float(t), "c": 0.75} for t in beat_times],
        "bars": bars,
    }
    if settings["useTempogram"]:
        timing["tempoVariance"] = float(np.round(tempo_variance, 4))

    out: dict[str, Any] = {
        "version": 8,
        "jobId": job_id,
        "behavior": {"modes": ["default", "dj", "hop"] if experimental else ["default", "dj"]},
        "source": {},
        "analyzer": {
            "name": ANALYZER_NAME,
            "version": VERSION,
            "mode": str(mode),
            "modeLabel": str(settings["label"]),
            "experimental": experimental,
            "hopStyle": HOP_STYLE,
            "jumpDensity": str(settings["jumpDensity"]),
            "settings": {k: v for k, v in settings.items() if k not in ("label", "description")},
        },
        "timing": timing,
        "chunking": {"barsPerChunk": int(bars_per_chunk), "chunkCount": int(chunk_count)},
        "chunks": chunks,
        "edges": chunk_edges,
        "defaultPath": default_path,
        "beatGraph": beatGraph,
    }

    if settings["phrases"]:
        out["phrases"] = _build_phrases(bars, phrase_bars, bar_vecs)
    if settings["chunkHops"]:
        out["chunkJumpCandidates"] = _build_chunk_jump_candidates(chunks, bar_vecs, n_bars)

    return out


def analyze_file(
    audio_path: str,
    job_id: str | None = None,
    mode: str = "classic",
    settings: dict[str, Any] | None = None,
    overrides: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """
    Public API: analyze an audio file and return the BeatHopper analysis dict.

    - `mode`: one of `ANALYZER_MODES` (default: `classic`).
    - `settings`: a full settings dict (resolved with `resolve_settings`).
    - `overrides`: partial settings overrides applied on top of the mode.
    """
    if not os.path.exists(audio_path):
        raise FileNotFoundError(f"Audio file not found: {audio_path}")

    jid = job_id or default_job_id_from_path(audio_path)
    return build_real_analysis(
        job_id=jid, local_path=audio_path, mode=mode, settings=settings, overrides=overrides
    )
