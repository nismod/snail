"""The 0.6 functions 0.7 deprecates: each warns, and still does its job"""

import dask.array as da
import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
import shapely
import xarray as xr
from numpy.testing import assert_array_equal
from shapely.geometry import LineString, MultiLineString, MultiPoint, Point, box
from snail.core.intersections import get_cell_indices as core_get_cell_indices

import snail.core
from snail import intersection
from snail.grid import GridDefinition

GRID = GridDefinition(None, 4, 4, (1.0, 0.0, 0.0, 0.0, 1.0, 0.0))


def _deprecated(name):
    return pytest.warns(FutureWarning, match=f"{name} is deprecated")


@pytest.fixture
def lines():
    return gpd.GeoDataFrame(
        {"name": ["a", "b"]},
        geometry=[
            LineString([(0.5, 0.5), (2.5, 0.5)]),
            LineString([(3.5, 3.5), (3.6, 3.6)]),
        ],
        index=[10, 20],
    )


def test_typed_split_functions_warn_and_split(lines):
    with _deprecated("split_linestrings"):
        assert len(intersection.split_linestrings(lines, GRID)) == 4
    with _deprecated("split_geometries"):
        assert len(intersection.split_geometries(lines, GRID)) == 4
    squares = gpd.GeoDataFrame(geometry=[box(0.5, 0.5, 1.5, 1.5)])
    with _deprecated("split_polygons"):
        assert len(intersection.split_polygons(squares, GRID)) == 4
    with _deprecated("split_polygons_experimental"):
        assert len(intersection.split_polygons_experimental(squares, GRID)) == 4


def test_preparation_helpers_warn_and_explode():
    points = gpd.GeoDataFrame(geometry=[MultiPoint([(0, 0), (1, 1)])])
    with _deprecated("prepare_points"):
        assert len(intersection.prepare_points(points)) == 2
    with _deprecated("split_points"):
        assert intersection.split_points(points, GRID) is points
    joined = gpd.GeoDataFrame(
        geometry=[
            MultiLineString([[(0, 0), (1, 0)], [(1, 0), (2, 0)], [(3, 3), (4, 4)]])
        ]
    )
    with _deprecated("prepare_linestrings"):
        # merged where the parts join, then exploded
        assert len(intersection.prepare_linestrings(joined)) == 2
    polygons = gpd.GeoDataFrame(geometry=[box(0, 0, 1, 1).union(box(2, 2, 3, 3))])
    with _deprecated("prepare_polygons"):
        assert len(intersection.prepare_polygons(polygons)) == 2


def test_generate_grid_boxes_warns_and_covers_the_grid():
    grid = GridDefinition(None, 3, 2, (1.0, 0.0, 10.0, 0.0, -1.0, 5.0))
    with _deprecated("generate_grid_boxes"):
        boxes = intersection.generate_grid_boxes(grid)
    assert len(boxes) == 6
    assert shapely.union_all(boxes.geometry.values).equals(box(10, 3, 13, 5))


def test_split_features_for_rasters_warns_and_splits_on_every_grid(lines):
    fine = GridDefinition(None, 8, 8, (0.5, 0.0, 0.0, 0.0, 0.5, 0.0))
    with _deprecated("split_features_for_rasters"):
        pieces = intersection.split_features_for_rasters(lines, [GRID, fine])
    assert {"i_0", "j_0", "i_1", "j_1"} <= set(pieces.columns)
    assert len(pieces) == 5


def _splits():
    return pd.DataFrame({"index_i": [0, 1, 2, -1], "index_j": [0, 0, 1, -1]})


@pytest.mark.parametrize(
    "wrap",
    [
        lambda a: a,
        lambda a: xr.DataArray(a, dims=("y", "x")),
        lambda a: da.from_array(a, chunks=(1, 2)),
    ],
    ids=["numpy", "xarray", "dask"],
)
def test_get_raster_values_for_splits_warns_and_reads_as_in_0_6(wrap):
    raster = wrap(np.array([[100, 101, 102], [200, 201, 202]], dtype=float))
    splits = _splits()

    with _deprecated("get_raster_values_for_splits"):
        values = intersection.get_raster_values_for_splits(splits, raster)

    assert_array_equal(values, [100.0, 101.0, 202.0, np.nan])
    assert values.index.equals(splits.index)


def test_get_raster_values_keeps_dtype_when_every_cell_is_in_the_raster():
    splits = pd.DataFrame({"index_i": [0, 1], "index_j": [0, 0]})
    with _deprecated("get_raster_values_for_splits"):
        values = intersection.get_raster_values_for_splits(
            splits, np.array([[5, 6]], dtype=np.uint8)
        )
    assert values.dtype == np.uint8
    assert values.tolist() == [5, 6]


@pytest.mark.parametrize(
    "transform",
    [
        (1.0, 0.0, 0.0, 0.0, 1.0, 0.0),
        # north-up, like most GeoTIFFs: negative row height
        (0.5, 0.0, -10.0, 0.0, -0.25, 7.0),
        # sheared
        (1.0, 0.2, 3.0, 0.1, -1.0, 9.0),
    ],
)
def test_apply_indices_matches_the_cpp_cell_lookup(transform):
    grid = GridDefinition(None, 40, 30, transform)
    rng = np.random.default_rng(1)
    corners = np.array(
        [
            [
                transform[2] + transform[0] * c + transform[1] * r,
                transform[5] + transform[3] * c + transform[4] * r,
            ]
            for c, r in [(0, 0), (40, 30)]
        ]
    )
    lo, hi = corners.min(axis=0), corners.max(axis=0)
    points = rng.uniform(lo - 0.1 * (hi - lo), hi + 0.1 * (hi - lo), (500, 2))
    geoms = list(shapely.points(points)) + list(
        shapely.linestrings(np.stack([points[:-1], points[1:]], axis=1))
    )
    expected = []
    for geom in geoms:
        i, j = core_get_cell_indices(
            geom, nrows=grid.height, ncols=grid.width, transform=grid.transform
        )
        inside = 0 <= i < grid.width and 0 <= j < grid.height
        expected.append([i, j] if inside else [-1, -1])
    features = gpd.GeoDataFrame(
        {"n": range(len(geoms))}, geometry=geoms, index=range(5, 5 + len(geoms))
    )

    with _deprecated("apply_indices"):
        indexed = intersection.apply_indices(features, grid)

    assert indexed.index.equals(features.index)
    assert_array_equal(indexed[["index_i", "index_j"]].to_numpy(), expected)
    with _deprecated("get_indices"):
        first = intersection.get_indices(geoms[0], grid)
    assert first.tolist() == expected[0]


def test_core_get_cell_indices_warns():
    with _deprecated("snail.core.get_cell_indices"):
        i, j = snail.core.get_cell_indices(
            Point(1.5, 2.5), nrows=4, ncols=4, transform=GRID.transform
        )
    assert (i, j) == (1, 2)


def test_raster_reading_helpers_warn_and_read(two_band_raster):
    import snail.io

    with _deprecated("snail.io.read_raster_metadata"):
        grid, bands = snail.io.read_raster_metadata(two_band_raster)
    assert bands == (1, 2)
    assert grid == GridDefinition.from_raster(two_band_raster)
    with _deprecated("snail.io.read_raster_band_data"):
        band = snail.io.read_raster_band_data(two_band_raster, 2)
    assert band[0, 0] == 100.0
    with _deprecated("snail.io.band_column_name"):
        assert snail.io.band_column_name("depth", 2, 2) == "depth_band_2"
    rasters = pd.DataFrame({"path": [str(two_band_raster)]})
    with _deprecated("snail.io.extend_rasters_metadata"):
        rasters, grids = snail.io.extend_rasters_metadata(rasters)
    assert rasters["bands"].tolist() == [(1, 2)] and grids == [grid]
    with _deprecated("snail.io.read_rasters"):
        read = [(n, data[0, 0]) for _, n, data in snail.io.read_rasters(rasters)]
    assert read == [(1, 0.0), (2, 100.0)]
    with _deprecated("snail.io.read_rasters"):
        lazy = [
            (n, float(d[0, 0])) for _, n, d in snail.io.read_rasters(rasters, lazy=True)
        ]
    assert lazy == read


def test_overlay_module_warns_and_keeps_snail_overlay_callable(
    lines, two_band_raster, monkeypatch
):
    import importlib
    import sys

    import snail

    monkeypatch.delitem(sys.modules, "snail.overlay", raising=False)
    monkeypatch.setattr(snail, "overlay", snail.overlay)
    with _deprecated("The snail.overlay module"):
        module = importlib.import_module("snail.overlay")
    assert module.overlay_rasters is snail.operations.overlay_rasters
    # importing the module made snail.overlay refer to it: it still overlays
    assert snail.overlay is module
    pieces = snail.overlay(lines.set_crs(4326), {"depth": two_band_raster}, bands=[1])
    assert len(pieces) == 4
