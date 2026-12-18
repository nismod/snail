"""snail - the spatial networks impact assessment library"""

from importlib.metadata import PackageNotFoundError, version

from snail import damage_library
from snail.damages import (
    DamageModel,
    expected_annual_damage,
    sample_direct_damages,
    sum_by_asset,
    summarise_direct_damages,
    summarise_samples,
)
from snail.grid import GridDefinition
from snail.io import read_features, write_features
from snail.operations import (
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
    "DamageModel",
    "GridDefinition",
    "RasterSampler",
    "damage_library",
    "expected_annual_damage",
    "overlay",
    "overlay_raster",
    "overlay_rasters",
    "read_features",
    "sample_cells",
    "sample_direct_damages",
    "split",
    "split_features",
    "sum_by_asset",
    "summarise_direct_damages",
    "summarise_samples",
    "write_features",
]
