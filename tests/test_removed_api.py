import importlib

import pytest

import snail
from snail import core, intersection, io, operations


@pytest.mark.parametrize(
    ("module", "names"),
    [
        (snail, ("overlay_raster", "overlay_rasters", "split_features")),
        (operations, ("overlay_raster", "overlay_rasters", "split_features")),
        (
            intersection,
            (
                "GridDefinition",
                "apply_indices",
                "generate_grid_boxes",
                "get_cell_indices",
                "get_indices",
                "get_raster_values_for_splits",
                "prepare_linestrings",
                "prepare_points",
                "prepare_polygons",
                "split_features_for_rasters",
                "split_geometries",
                "split_linestrings",
                "split_points",
                "split_polygons",
                "split_polygons_experimental",
            ),
        ),
        (
            io,
            (
                "band_column_name",
                "extend_rasters_metadata",
                "read_raster_band_data",
                "read_raster_metadata",
                "read_rasters",
            ),
        ),
        (core, ("get_cell_indices",)),
        (core.intersections, ("get_cell_indices",)),
    ],
)
def test_removed_06_aliases_are_absent(module, names):
    assert {name for name in names if hasattr(module, name)} == set()


def test_overlay_is_available_as_a_function():
    with pytest.raises(ModuleNotFoundError, match=r"snail\.overlay"):
        importlib.import_module("snail.overlay")
    assert snail.overlay is operations.overlay
