"""snail - the spatial networks impact assessment library"""

from importlib.metadata import PackageNotFoundError, version

from snail import damage_library
from snail.damages import DirectDamageResult, calculate_direct_damages
from snail.intersection import GridDefinition
from snail.io import read_features, write_features
from snail.overlay import (
    overlay,
    overlay_raster,
    overlay_rasters,
    split,
    split_features,
)
from snail.sampling import RasterSampler, sample_cells

try:
    __version__ = version("nismod-snail")
except PackageNotFoundError:
    __version__ = "unknown"


# overlay_raster, overlay_rasters and split_features are deprecated in 0.7
__all__ = [
    "DirectDamageResult",
    "GridDefinition",
    "RasterSampler",
    "calculate_direct_damages",
    "damage_library",
    "overlay",
    "overlay_raster",
    "overlay_rasters",
    "read_features",
    "sample_cells",
    "split",
    "split_features",
    "write_features",
]
