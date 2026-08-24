from __future__ import annotations

import pytest

from beathopper import analyzer
from beathopper.analyzer import ANALYZER_MODES, build_real_analysis


def _write_fake_audio(tmp_path, name="song.mp3"):
    audio_path = tmp_path / name
    audio_path.write_bytes(b"fake")
    return str(audio_path)


def test_build_real_analysis_smoke(fake_librosa, tmp_path):
    res = build_real_analysis(job_id="job_test", local_path=_write_fake_audio(tmp_path))

    # --- Key invariants ---
    assert res["version"] == 8
    assert res["jobId"] == "job_test"
    assert res["timing"]["timeSignature"] == 4
    assert res["beatGraph"]["beatCount"] > 0

    n = res["beatGraph"]["beatCount"]
    assert len(res["beatGraph"]["beatStartSec"]) == n
    assert len(res["beatGraph"]["beatDurSec"]) == n
    assert len(res["beatGraph"]["beatPosInBar"]) == n

    # should have at least one chunk and defaultPath
    assert res["chunking"]["chunkCount"] >= 1
    assert len(res["defaultPath"]) == res["chunking"]["chunkCount"]

    # classic output is labeled as classic
    assert res["analyzer"]["mode"] == "classic"
    assert res["analyzer"]["experimental"] is False
    assert res["analyzer"]["name"] == "beathopper"

    # classic keeps the exact original behavior block
    assert res["behavior"]["modes"] == ["default", "dj"]
    assert res["beatGraph"]["dj"] == {"jumpProbability": 0.08, "minSimilarity": 0.90}


@pytest.mark.parametrize("mode", ["classic", "precision", "energy", "wild"])
def test_all_modes_produce_valid_output(fake_librosa, tmp_path, mode):
    res = build_real_analysis(
        job_id=f"job_{mode}", local_path=_write_fake_audio(tmp_path), mode=mode
    )

    assert res["version"] == 8
    assert res["analyzer"]["mode"] == mode
    assert res["analyzer"]["experimental"] is (mode != "classic")
    assert res["beatGraph"]["beatCount"] > 0

    n = res["beatGraph"]["beatCount"]
    assert len(res["beatGraph"]["edges"]) >= n  # default edges + any jump edges

    jump_edges = [e for e in res["beatGraph"]["edges"] if e["type"] == "jump"]
    # constant fake features are maximally similar -> jumps should exist
    assert len(jump_edges) > 0

    stats = res["beatGraph"]["hopStats"]
    assert stats["jumpCount"] == len(jump_edges)
    assert stats["jumpCount"] > 0
    assert stats["hopStyle"] == res["analyzer"]["hopStyle"]

    # every jump edge targets a valid beat and appears in jumpCandidates
    for e in jump_edges:
        assert 0 <= e["to"] < n
    for targets in res["beatGraph"]["jumpCandidates"].values():
        assert all(0 <= t < n for t in targets)


def test_experimental_modes_add_cool_stuff(fake_librosa, tmp_path):
    res = build_real_analysis(
        job_id="job_exp", local_path=_write_fake_audio(tmp_path), mode="precision"
    )

    # tempogram tempo refinement reported
    assert "tempoVariance" in res["timing"]

    # extra per-beat features
    feats = res["beatGraph"]["features"]
    assert "spectralContrast" in feats
    assert "tonnetz" in feats
    assert "spectralFlux" in feats
    assert "downbeatScore" in feats

    # phrase map + chunk hops
    assert isinstance(res["phrases"], list)
    assert len(res["phrases"]) >= 1
    assert "chunkJumpCandidates" in res

    # behavior gains the "hop" mode
    assert "hop" in res["behavior"]["modes"]

    # hop style is phrase-locked for precision
    assert res["analyzer"]["hopStyle"] == "phrase-locked"


def test_hop_style_override_on_classic(fake_librosa, tmp_path):
    res = build_real_analysis(
        job_id="job_bs", local_path=_write_fake_audio(tmp_path), overrides={"hopStyle": "bar-snap"}
    )
    assert res["analyzer"]["hopStyle"] == "bar-snap"
    assert res["beatGraph"]["dj"]["minSimilarity"] == 0.90  # classic knobs intact


def test_settings_overrides_change_behavior(fake_librosa, tmp_path):
    base = build_real_analysis(job_id="job_a", local_path=_write_fake_audio(tmp_path), mode="wild")
    lowered = build_real_analysis(
        job_id="job_a",
        local_path=_write_fake_audio(tmp_path),
        mode="wild",
        overrides={"minJumpSim": 0.50, "jumpDensity": "dense", "hopStyle": "any-position"},
    )
    assert (
        base["beatGraph"]["hopStats"]["jumpCount"] <= lowered["beatGraph"]["hopStats"]["jumpCount"]
    )
    assert lowered["analyzer"]["settings"]["minJumpSim"] == 0.50


def test_unknown_mode_and_setting_raise():
    with pytest.raises(ValueError, match="Unknown analyzer mode"):
        build_real_analysis(job_id="x", local_path="whatever.mp3", mode="nope")
    with pytest.raises(ValueError, match="Unknown setting"):
        analyzer.resolve_settings(overrides={"notASetting": 1})


def test_deterministic_seeded_output(fake_librosa, tmp_path):
    path = _write_fake_audio(tmp_path)
    a = build_real_analysis(job_id="job_det", local_path=path, mode="energy")
    b = build_real_analysis(job_id="job_det", local_path=path, mode="energy")
    assert a == b


def test_analyze_file_missing_path_raises():
    with pytest.raises(FileNotFoundError):
        analyzer.analyze_file("does-not-exist.mp3")


def test_mode_registry_sane():
    assert set(ANALYZER_MODES) == {"classic", "precision", "energy", "wild"}
    assert ANALYZER_MODES["classic"]["experimental"] is False
    for mode in ("precision", "energy", "wild"):
        assert ANALYZER_MODES[mode]["experimental"] is True


def test_long_track_rejected(fake_librosa, tmp_path):
    with pytest.raises(ValueError, match="too long"):
        build_real_analysis(
            job_id="x", local_path=_write_fake_audio(tmp_path), overrides={"maxDurationSec": 5}
        )


def test_downbeat_feature_present_for_energy(fake_librosa, tmp_path):
    res = build_real_analysis(
        job_id="job_eng", local_path=_write_fake_audio(tmp_path), mode="energy"
    )
    assert "zeroCrossingRate" in res["beatGraph"]["features"]
    assert "spectralFlux" in res["beatGraph"]["features"]
    assert "downbeatScore" in res["beatGraph"]["features"]
