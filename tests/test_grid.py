import json
import os

import numpy as np
import pyproj
import pytest
from affine import Affine
from rasterio.crs import CRS
from rasterio.transform import xy

from snail.grid import GridDefinition

GEOZARR = {
    "spatial:dimensions": ["y", "x"],
    "spatial:shape": [3, 4],
    "spatial:transform": [1, 0, 0, 0, -1, 3],
    "proj:code": "EPSG:4326",
}


def test_grid_from_extent():
    actual = GridDefinition.from_extent(
        xmin=0, ymin=0, xmax=4, ymax=4, cell_width=1, cell_height=1, crs=None
    )
    assert actual == GridDefinition(None, 4, 4, (1.0, 0.0, 0.0, 0.0, 1.0, 0.0))


def test_grid_from_raster():
    fname = os.path.join(
        os.path.dirname(__file__),
        "integration",
        "range.tif",
    )
    actual = GridDefinition.from_raster(fname)
    expected = GridDefinition(
        crs=CRS.from_epsg(4326),
        width=23,
        height=14,
        transform=(
            0.008333333347826087,
            0.0,
            -1.341666667,
            0.0,
            -0.008333333285714315,
            51.808333333,
        ),
    )
    assert actual == expected


def test_grid_from_zarr_reads_cf_crs():
    fname = os.path.join(
        os.path.dirname(__file__),
        "integration",
        "climatology-hd35-annual-mean.zarr",
    )

    grid = GridDefinition.from_raster(fname)

    assert grid.crs == CRS.from_epsg(4326)


def test_grid_from_dataarray(sample_dataarray):
    data_array, transform = sample_dataarray
    grid = GridDefinition.from_xarray(data_array)

    assert grid.width == data_array.sizes[data_array.rio.x_dim]
    assert grid.height == data_array.sizes[data_array.rio.y_dim]
    assert tuple(transform)[:6] == grid.transform
    assert grid.crs == CRS.from_epsg(4326)


def test_grid_from_geozarr_attributes():
    grid = GridDefinition.from_geozarr_attrs(GEOZARR)

    assert (grid.width, grid.height) == (4, 3)
    assert grid.transform == (1, 0, 0, 0, -1, 3)
    assert grid.crs == "EPSG:4326"


@pytest.mark.parametrize(
    ("change", "error", "message"),
    [
        ({"spatial:transform_type": "rpc"}, ValueError, "transform_type"),
        ({"spatial:registration": "node"}, ValueError, "registration"),
        ({"spatial:transform": [1, 0, 0, 0, -1]}, ValueError, "six elements"),
        ({"spatial:shape": None}, KeyError, "spatial:shape"),
        ({"proj:code": None}, KeyError, "proj:"),
    ],
)
def test_grid_from_geozarr_attributes_rejects(change, error, message):
    attrs = {**GEOZARR, **change}
    attrs = {key: value for key, value in attrs.items() if value is not None}

    with pytest.raises(error, match=message):
        GridDefinition.from_geozarr_attrs(attrs)


TRANSFORM = (0.1, 0, -180, 0, -0.1, 90)


def test_equal_grids_have_equal_hashes():
    epsg = pyproj.CRS("EPSG:4326")
    forms = [CRS.from_epsg(4326), epsg, CRS.from_epsg(4326).to_wkt(), epsg.to_wkt()]

    grids = [GridDefinition(crs, 10, 5, TRANSFORM) for crs in forms]

    assert all(grid == grids[0] for grid in grids)
    assert len(set(grids)) == 1
    assert GridDefinition("EPSG:3857", 10, 5, TRANSFORM) not in set(grids)


@pytest.mark.parametrize("crs", ["EPSG:4326", CRS.from_epsg(4326), 4326])
def test_grid_converts_crs_to_pyproj(crs):
    grid = GridDefinition(crs, 10, 5, TRANSFORM)

    assert isinstance(grid.crs, pyproj.CRS)
    assert grid.crs.to_epsg() == 4326


@pytest.mark.parametrize("crs", [None, CRS()])
def test_grid_without_crs(crs):
    assert GridDefinition(crs, 10, 5, TRANSFORM).crs is None


def test_grid_rejects_invalid_crs():
    with pytest.raises(ValueError, match="Invalid CRS"):
        GridDefinition("not a crs", 10, 5, TRANSFORM)


@pytest.mark.parametrize("transform", [list(TRANSFORM), Affine(*TRANSFORM)])
def test_grid_converts_transform_to_six_floats(transform):
    grid = GridDefinition(None, 10, 5, transform)

    assert grid.transform == TRANSFORM
    assert all(type(value) is float for value in grid.transform)
    assert hash(grid) == hash(GridDefinition(None, 10, 5, TRANSFORM))


@pytest.mark.parametrize("transform", [(1, 0, 0, 0, 1), (1, 0, 0, 0, 1, 0, 0, 1, 1)])
def test_grid_rejects_invalid_transform(transform):
    with pytest.raises(ValueError, match="six elements"):
        GridDefinition(None, 10, 5, transform)


def _shift(index, amount):
    transform = list(TRANSFORM)
    transform[index] += amount
    return GridDefinition("EPSG:4326", 10, 5, transform)


@pytest.mark.parametrize(
    ("index", "amount", "expected"),
    [
        (0, 0.5e-10, True),  # cell width 0.1: relative to itself
        (0, 2e-10, False),
        (1, 0.5e-10, True),  # zero rotation: relative to the cell size
        (1, 2e-10, False),
        (2, 1e-7, True),  # offset -180: relative to itself
        (2, 3e-7, False),
    ],
)
def test_grids_match_within_relative_tolerance(index, amount, expected):
    grid = GridDefinition("EPSG:4326", 10, 5, TRANSFORM)
    other = _shift(index, amount)

    assert grid != other
    assert grid.matches(other) is expected
    assert other.matches(grid) is expected


def test_grids_match_only_with_equal_crs_and_shape():
    grid = GridDefinition("EPSG:4326", 10, 5, TRANSFORM)

    assert grid.matches(GridDefinition(CRS.from_epsg(4326), 10, 5, TRANSFORM))
    assert not grid.matches(GridDefinition("EPSG:3857", 10, 5, TRANSFORM))
    assert not grid.matches(GridDefinition(None, 10, 5, TRANSFORM))
    assert not grid.matches(GridDefinition("EPSG:4326", 11, 5, TRANSFORM))
    assert not grid.matches(GridDefinition("EPSG:4326", 10, 6, TRANSFORM))


@pytest.mark.parametrize(
    ("crs", "code"),
    [
        ("EPSG:4326", "EPSG:4326"),
        (CRS.from_epsg(32740), "EPSG:32740"),
        ("+proj=laea +lat_0=-20 +lon_0=57 +datum=WGS84", None),
    ],
)
def test_geozarr_attributes_round_trip_through_json(crs, code):
    grid = GridDefinition(crs, 10, 5, (1 / 3, 0, -180.1, 0, -1 / 7, 90))

    attrs = json.loads(json.dumps(grid.to_geozarr_attrs()))

    assert GridDefinition.from_geozarr_attrs(attrs) == grid
    assert attrs.get("proj:code") == code


def test_geozarr_attributes_describe_the_grid():
    grid = GridDefinition("EPSG:4326", 4, 3, (1, 0, 10, 0, -2, 6))

    attrs = grid.to_geozarr_attrs(dimensions=("lat", "lon"))

    assert attrs["spatial:dimensions"] == ["lat", "lon"]
    assert attrs["spatial:shape"] == [3, 4]
    assert attrs["spatial:transform"] == [1, 0, 10, 0, -2, 6]
    assert attrs["spatial:bbox"] == [10, 0, 14, 6]
    assert {entry["name"] for entry in attrs["zarr_conventions"]} == {"proj", "spatial"}


def test_geozarr_bbox_of_rotated_grid():
    grid = GridDefinition("EPSG:4326", 4, 3, (0, 1, 0, 1, 0, 0))  # rows and x swap

    assert grid.to_geozarr_attrs()["spatial:bbox"] == [0, 0, 3, 4]


def test_geozarr_attributes_need_a_crs():
    with pytest.raises(ValueError, match="needs a CRS"):
        GridDefinition(None, 4, 3, TRANSFORM).to_geozarr_attrs()


@pytest.mark.parametrize(
    "transform",
    [
        TRANSFORM,
        (1.7, 1.5, 5, 1, -2.6, 6),
    ],
)
def test_cell_centres_match_rasterio(transform):
    grid = GridDefinition("EPSG:4326", 10, 5, transform)
    i, j = np.array([0, 9, 3]), np.array([0, 4, 2])

    x, y = grid.cell_centres(i, j)

    expected_x, expected_y = xy(Affine(*transform), j, i)
    np.testing.assert_allclose(x, expected_x)
    np.testing.assert_allclose(y, expected_y)


def test_cell_centres_broadcast():
    grid = GridDefinition(None, 4, 3, (1, 0, 0, 0, -1, 3))

    x, y = grid.cell_centres(np.arange(4), 0)

    assert np.broadcast_to(y, x.shape).tolist() == [2.5] * 4
    assert x.tolist() == [0.5, 1.5, 2.5, 3.5]
