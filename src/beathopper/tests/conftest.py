from __future__ import annotations

import numpy as np
import pytest

from beathopper import analyzer

SR = 22050
HOP = 512
SECONDS = 8


@pytest.fixture
def fake_librosa(monkeypatch):
    """Monkeypatch every librosa call the analyzer makes with deterministic fakes.

    All feature fakes are EXACT constants (float64) so that z-scoring produces
    exact zeros and every beat vector is identical -- maximally similar beats.
    """
    y = np.zeros(SR * SECONDS, dtype=np.float32)
    frames = 1 + len(y) // HOP  # ~345 frames at hop=512

    monkeypatch.setattr(analyzer.librosa, "load", lambda path, sr=SR, mono=True: (y, sr))

    onset_env = np.ones(frames)  # float64 constant
    monkeypatch.setattr(
        analyzer.librosa.onset, "onset_strength", lambda y, sr, hop_length: onset_env
    )

    beat_frames = np.arange(0, 20 * 22, 22, dtype=int)  # 20 beats
    monkeypatch.setattr(
        analyzer.librosa.beat,
        "beat_track",
        lambda onset_envelope, sr: (120.0, beat_frames),
    )
    monkeypatch.setattr(
        analyzer.librosa,
        "frames_to_time",
        lambda frames, sr: frames.astype(float) * (HOP / sr),
    )
    monkeypatch.setattr(analyzer.librosa.effects, "hpss", lambda y: (y, y))

    monkeypatch.setattr(
        analyzer.librosa.feature,
        "chroma_stft",
        lambda y, sr, hop_length: np.ones((12, frames)),
    )
    monkeypatch.setattr(
        analyzer.librosa.feature,
        "mfcc",
        lambda y, sr, n_mfcc, hop_length: np.ones((12, frames)),
    )
    monkeypatch.setattr(
        analyzer.librosa.feature,
        "rms",
        lambda y, hop_length: np.full((1, frames), 0.1),
    )
    monkeypatch.setattr(
        analyzer.librosa.feature,
        "spectral_centroid",
        lambda y, sr, hop_length: np.full((1, frames), 1000.0),
    )

    # Experimental-mode features
    monkeypatch.setattr(
        analyzer.librosa.feature,
        "spectral_contrast",
        lambda y, sr, hop_length: np.ones((7, frames)),
    )
    monkeypatch.setattr(
        analyzer.librosa.feature,
        "tonnetz",
        lambda y, sr, hop_length: np.ones((6, frames)),
    )
    monkeypatch.setattr(
        analyzer.librosa.feature,
        "zero_crossing_rate",
        lambda y, hop_length: np.full((1, frames), 0.1),
    )
    monkeypatch.setattr(
        analyzer.librosa,
        "stft",
        lambda y, hop_length, n_fft: np.ones((1025, frames)),
    )
    monkeypatch.setattr(
        analyzer.librosa.beat,
        "tempo",
        lambda onset_envelope, sr, aggregate=None: (
            120.0 if aggregate is not None else np.full(onset_envelope.shape[0], 120.0)
        ),
    )

    monkeypatch.setattr(
        analyzer.librosa,
        "time_to_frames",
        lambda t, sr, hop_length: int(t * sr / hop_length),
    )

    return {"y": y, "sr": SR, "frames": frames}
