from __future__ import annotations

import json

import pytest

from beathopper.validate_analysis import main, validate_analysis_dict


def _valid_analysis(n: int = 8):
    return {
        "version": 8,
        "analyzer": {
            "name": "beathopper",
            "version": "1.0.0",
            "mode": "precision",
            "modeLabel": "Precision",
            "experimental": True,
            "hopStyle": "phrase-locked",
            "jumpDensity": "sparse",
        },
        "beatGraph": {
            "beatCount": n,
            "beatStartSec": [0.0 + i * 0.5 for i in range(n)],
            "beatDurSec": [0.5 for _ in range(n)],
            "beatPosInBar": [i % 4 for i in range(n)],
            "edges": [{"from": i, "to": (i + 1) % n, "type": "default"} for i in range(n)],
            "hopStats": {"jumpCount": 2, "hopStyle": "phrase-locked", "jumpDensity": "sparse"},
        },
        "timing": {"durationSec": 10.0},
        "phrases": [{"id": 0, "startBar": 0, "endBar": 3}],
        "chunkJumpCandidates": {"0": [2], "1": [3]},
    }


def test_validate_analysis_dict_ok():
    validate_analysis_dict(_valid_analysis(8))


def test_validate_rejects_wrong_version():
    a = _valid_analysis(8)
    a["version"] = 7
    with pytest.raises(AssertionError):
        validate_analysis_dict(a)


def test_validate_rejects_beatcount_mismatch():
    a = _valid_analysis(8)
    a["beatGraph"]["beatStartSec"] = a["beatGraph"]["beatStartSec"][:-1]
    with pytest.raises(AssertionError):
        validate_analysis_dict(a)


def test_validate_rejects_invalid_edge():
    a = _valid_analysis(8)
    a["beatGraph"]["edges"].append({"from": 999, "to": 0, "type": "default"})
    with pytest.raises(AssertionError):
        validate_analysis_dict(a)


def test_validate_rejects_bad_hopstats():
    a = _valid_analysis(8)
    a["beatGraph"]["hopStats"]["jumpCount"] = -1
    with pytest.raises(AssertionError):
        validate_analysis_dict(a)


def test_validate_rejects_bad_phrases():
    a = _valid_analysis(8)
    a["phrases"].append({"id": "x", "startBar": 0, "endBar": 3})
    with pytest.raises(AssertionError):
        validate_analysis_dict(a)


def test_validate_cli_main_ok(tmp_path, capsys):
    path = tmp_path / "analysis.json"
    path.write_text(json.dumps(_valid_analysis(8)), encoding="utf-8")

    rc = main([str(path)])
    assert rc == 0
    out = capsys.readouterr().out.strip()
    assert out == "OK"
