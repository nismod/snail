"""Deprecated: import from :mod:`snail.operations`, or use :func:`snail.overlay
<snail.operations.overlay>` and :func:`snail.split <snail.operations.split>`

In 0.6 this module held ``overlay_raster``, ``overlay_rasters`` and
``split_features``. It is kept so that ``from snail.overlay import ...``
works until 0.8, with a warning.
"""

import sys
import types
import warnings

from snail._deprecation import REMOVED_IN
from snail.operations import (  # noqa: F401
    overlay,
    overlay_raster,
    overlay_rasters,
    split,
    split_features,
)

warnings.warn(
    f"The snail.overlay module is deprecated and will be removed in snail "
    f"{REMOVED_IN}: import from snail.operations instead",
    FutureWarning,
    # warnings skips importlib's frames: this points at the import
    stacklevel=2,
)


class _CallableModule(types.ModuleType):
    """Importing this module makes ``snail.overlay`` refer to it, not to the
    function: calling it calls the function, so ``snail.overlay(...)`` still
    works."""

    def __call__(self, *args, **kwargs):
        return overlay(*args, **kwargs)


sys.modules[__name__].__class__ = _CallableModule
