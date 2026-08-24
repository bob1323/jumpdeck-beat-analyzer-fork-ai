"""BeatHopper - beat/audio analysis with classic + experimental hop modes."""

from .analyzer import ANALYZER_MODES, analyze_file, build_real_analysis, resolve_settings

__version__ = "1.0.0"

__all__ = [
    "ANALYZER_MODES",
    "__version__",
    "analyze_file",
    "build_real_analysis",
    "resolve_settings",
]
