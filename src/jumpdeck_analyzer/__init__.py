"""Backward-compatibility shim for the pre-rebrand import path.

BeatHopper now lives in :mod:`beathopper`. This module keeps the old
``jumpdeck_analyzer`` import path working:

    import jumpdeck_analyzer.analyzer          # -> beathopper.analyzer
    from jumpdeck_analyzer import cli          # -> beathopper.cli
    from jumpdeck_analyzer import validate_analysis

The package also re-exports the public API from :mod:`beathopper`.
"""

import sys

import beathopper
import beathopper.cli
import beathopper.validate_analysis
from beathopper import *

# Bind submodules as attributes (importing a submodule normally does this on
# the parent package; do it explicitly here so `jumpdeck_analyzer.analyzer`
# style access works, not only `import jumpdeck_analyzer.analyzer`).
analyzer = beathopper.analyzer
cli = beathopper.cli
validate_analysis = beathopper.validate_analysis

# And register them under the old fully-qualified names too.
sys.modules[__name__ + ".analyzer"] = analyzer
sys.modules[__name__ + ".cli"] = cli
sys.modules[__name__ + ".validate_analysis"] = validate_analysis

__version__ = beathopper.__version__
