from __future__ import annotations

"""Pre-rebrand import paths must keep working (module aliasing shim)."""


def test_old_package_imports_work():
    import jumpdeck_analyzer.analyzer
    import jumpdeck_analyzer.cli
    import jumpdeck_analyzer.validate_analysis

    import jumpdeck_analyzer

    assert jumpdeck_analyzer.__version__ == "1.0.0"
    assert jumpdeck_analyzer.analyzer is jumpdeck_analyzer.analyzer
    assert hasattr(jumpdeck_analyzer.analyzer, "analyze_file")
    assert hasattr(jumpdeck_analyzer.cli, "main")
    assert hasattr(jumpdeck_analyzer.validate_analysis, "validate_analysis_dict")


def test_old_api_still_available():
    from jumpdeck_analyzer.analyzer import analyze_file, build_real_analysis

    assert callable(analyze_file)
    assert callable(build_real_analysis)


def test_analyzer_equivalence_via_shim(fake_librosa, tmp_path):
    import jumpdeck_analyzer.analyzer as old

    import beathopper.analyzer as new

    audio = tmp_path / "song.mp3"
    audio.write_bytes(b"fake")

    res_new = new.build_real_analysis(job_id="job_x", local_path=str(audio))
    res_old = old.build_real_analysis(job_id="job_x", local_path=str(audio))
    assert res_new == res_old
