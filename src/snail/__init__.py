"""snail - the spatial networks impact assessment library"""

from importlib.metadata import PackageNotFoundError, version

from snail import damage_library
from snail.damages import (
    DamageModel,
    expected_annual_damage,
    sample_direct_damages,
    sum_by_asset,
    summarise_direct_damages,
    summarise_event_set,
    summarise_samples,
)
from snail.grid import GridDefinition
from snail.io import read_features, write_features
from snail.operations import overlay, split
from snail.sampling import RasterSampler, sample_cells

try:
    __version__ = version("nismod-snail")
except PackageNotFoundError:
    __version__ = "unknown"


__all__ = [
    "DamageModel",
    "GridDefinition",
    "RasterSampler",
    "damage_library",
    "expected_annual_damage",
    "overlay",
    "read_features",
    "sample_cells",
    "sample_direct_damages",
    "split",
    "sum_by_asset",
    "summarise_direct_damages",
    "summarise_event_set",
    "summarise_samples",
    "write_features",
]
