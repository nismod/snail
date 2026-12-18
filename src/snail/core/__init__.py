from .intersections import (
    SplitStream,
    split_geometries,
    split_linestring,
    split_linestrings,
    split_polygon,
    split_polygons,
)
from .intersections import get_cell_indices as _get_cell_indices


def get_cell_indices(*args, **kwargs):
    """Deprecated: :func:`snail.split` gives each piece its cell"""
    from snail._deprecation import deprecated

    deprecated("snail.core.get_cell_indices", "snail.split")
    return _get_cell_indices(*args, **kwargs)


__all__ = [
    "SplitStream",
    "get_cell_indices",
    "split_geometries",
    "split_linestring",
    "split_linestrings",
    "split_polygon",
    "split_polygons",
]
