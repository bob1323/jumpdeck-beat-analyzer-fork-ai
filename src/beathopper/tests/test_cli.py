from __future__ import annotations

import json

import pytest

from beathopper import cli


def _fake_analysis(mode="classic", beat_count=12, jumps=3):
    n = beat_count
    return {
        "version": 8,
        "jobId": "job_test",
        "analyzer": {
            "name": "beathopper",
            "version": "1.0.0",
            "mode": mode,
            "modeLabel": "Classic",
            "experimental": mode != "classic",
        },
        "beatGraph": {
            "beatCount": n,
            "beatStartSec": [0.0 + i * 0.5 for i in range(n)],
            "beatDurSec": [0.5 for _ in range(n)],
            "beatPosInBar": [i % 4 for i in range(n)],
            "edges": [{"from": i, "to": (i + 1) % n, "type": "default"} for i in range(n)],
            "hopStats": {
                "jumpCount": jumps,
                "avgSimilarity": 0.93,
                "hopStyle": "same-position",
                "jumpDensity": "sparse",
            },
        },
        "timing": {"durationSec": 10.0},
    }


def test_cli_writes_json_and_prints_summary(tmp_path, monkeypatch, capsys):
    out_path = tmp_path / "analysis.json"

    monkeypatch.setattr(
        cli,
        "analyze_file",
        lambda audio_path, job_id=None, mode="classic", settings=None, overrides=None: (
            _fake_analysis()
        ),
    )

    rc = cli.main(["song.mp3", "--out", str(out_path), "--job-id", "job_test"])
    assert rc == 0

    assert out_path.exists()
    data = json.loads(out_path.read_text(encoding="utf-8"))
    assert data["version"] == 8
    assert data["jobId"] == "job_test"

    out = capsys.readouterr().out
    assert "Wrote:" in out
    assert "jobId: job_test" in out
    assert "beats: 12" in out
    assert "hops: 3" in out


def test_cli_pretty_prints_json(tmp_path, monkeypatch):
    out_path = tmp_path / "analysis_pretty.json"
    monkeypatch.setattr(cli, "analyze_file", lambda *a, **k: _fake_analysis())

    rc = cli.main(["song.mp3", "--out", str(out_path), "--pretty"])
    assert rc == 0

    txt = out_path.read_text(encoding="utf-8")
    assert "\n" in txt
    assert "  " in txt


def test_cli_list_modes(capsys):
    rc = cli.main(["--list-modes"])
    assert rc == 0
    out = capsys.readouterr().out
    assert "classic" in out
    assert "EXPERIMENTAL" in out
    assert "precision" in out
    assert "energy" in out
    assert "wild" in out


def test_cli_mode_and_hop_overrides_forwarded(tmp_path, monkeypatch):
    out_path = tmp_path / "analysis.json"
    captured = {}

    def fake_analyze(audio_path, job_id=None, mode="classic", settings=None, overrides=None):
        captured["mode"] = mode
        captured["overrides"] = overrides
        return _fake_analysis(mode=mode)

    monkeypatch.setattr(cli, "analyze_file", fake_analyze)

    rc = cli.main(
        [
            "song.mp3",
            "--out",
            str(out_path),
            "--mode",
            "wild",
            "--hop-style",
            "any-position",
            "--jump-density",
            "dense",
            "--min-similarity",
            "0.7",
            "--energy-window",
            "2.0",
            "--hop-radius",
            "2",
            "--set",
            "useTonnetz=true",
            "--set",
            "topK=8",
        ]
    )
    assert rc == 0
    assert captured["mode"] == "wild"
    ov = captured["overrides"]
    assert ov["hopStyle"] == "any-position"
    assert ov["jumpDensity"] == "dense"
    assert ov["minJumpSim"] == 0.7
    assert ov["energyMaxDelta"] == 2.0
    assert ov["minHopDistance"] == 2
    assert ov["useTonnetz"] is True
    assert ov["topK"] == 8


def test_cli_set_bad_key_fails(tmp_path):
    with pytest.raises(SystemExit, match="unknown setting"):
        cli.main(["song.mp3", "--out", str(tmp_path / "x.json"), "--set", "nope=1"])


def test_cli_validate_flag(tmp_path, monkeypatch, capsys):
    out_path = tmp_path / "analysis.json"
    monkeypatch.setattr(cli, "analyze_file", lambda *a, **k: _fake_analysis())

    rc = cli.main(["song.mp3", "--out", str(out_path), "--validate"])
    assert rc == 0
    assert "validated: OK" in capsys.readouterr().out


def test_cli_quiet(tmp_path, monkeypatch, capsys):
    out_path = tmp_path / "analysis.json"
    monkeypatch.setattr(cli, "analyze_file", lambda *a, **k: _fake_analysis())

    rc = cli.main(["song.mp3", "--out", str(out_path), "--quiet"])
    assert rc == 0
    out = capsys.readouterr().out
    assert "Wrote:" in out
    assert "hops:" not in out


def test_cli_version(capsys):
    with pytest.raises(SystemExit):
        cli.main(["--version"])
    assert "beathopper 1.0.0" in capsys.readouterr().out
