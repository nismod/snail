import os

import pytest
from rasterio.crs import CRS

import snail.intersection
from snail.grid import GridDefinition

GEOZARR = {
    "spatial:dimensions": ["y", "x"],
    "spatial:shape": [3, 4],
    "spatial:transform": [1, 0, 0, 0, -1, 3],
    "proj:code": "EPSG:4326",
}


def test_grid_is_still_importable_from_intersection():
    with pytest.warns(FutureWarning, match="snail.intersection.GridDefinition"):
        assert snail.intersection.GridDefinition is GridDefinition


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
