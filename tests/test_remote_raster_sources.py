"""Opt-in tests for large remote rasters.

These tests sample only a handful of cells and are skipped unless the
SNAIL_TEST_REMOTE_RASTER environment variable is set:

    SNAIL_TEST_REMOTE_RASTER=1 pytest tests/test_remote_raster_sources.py
"""

import asyncio
import os

import gcsfs
import geopandas
import numpy
import pytest
import rasterio
import xarray
from rasterio.transform import xy
from shapely.geometry import Point

from snail.intersection import GridDefinition
from snail.overlay import overlay
from snail.sampling import RasterSampler

TEST_REMOTE_RASTER = os.environ.get("SNAIL_TEST_REMOTE_RASTER", None) is not None


def _gdal_has_driver(name):
    with rasterio.Env() as env:
        return name in env.drivers()


def _sample_cells(width, height, count=5):
    """Choose deterministic, spread-out interior cells."""
    return [
        (round((width - 1) * x), round((height - 1) * y))
        for x, y in ((0.2, 0.2), (0.8, 0.2), (0.5, 0.5), (0.2, 0.8), (0.8, 0.8))[:count]
    ]


def _assert_values_match(actual, expected):
    numpy.testing.assert_allclose(
        numpy.asarray(actual, dtype="float64"),
        numpy.asarray(expected, dtype="float64"),
        rtol=1e-6,
        atol=1e-6,
        equal_nan=True,
    )


@pytest.mark.skipif(
    not TEST_REMOTE_RASTER,
    reason="Environment variable SNAIL_TEST_REMOTE_RASTER not set",
)
@pytest.mark.skipif(
    not _gdal_has_driver("Parquet"),
    reason="GDAL has no Parquet driver, which the GTI index needs (pip wheels omit it)",
)
def test_large_geotiff_source_matches_direct_window_reads():
    source = (
        "GTI:/vsicurl/https://data.source.coop/rebalance-earth/ea-dem/"
        "ea-lidar-fz-dsm-1m-items.parquet"
    )

    with rasterio.open(source) as dataset:
        assert dataset.width > 0 and dataset.height > 0
        band = dataset.indexes[0]
        cells = _sample_cells(dataset.width, dataset.height)
        points = [
            Point(*xy(dataset.transform, row, col, offset="center"))
            for col, row in cells
        ]
        expected = [
            dataset.read(band, window=((row, row + 1), (col, col + 1)))[0, 0]
            for col, row in cells
        ]
        crs = dataset.crs

    features = geopandas.GeoDataFrame(
        {"sample": range(len(points))}, geometry=points, crs=crs
    )
    with RasterSampler(source) as sampler:
        grid = sampler.grid
        bands = numpy.atleast_1d(sampler.sources[0].coords["band"]).tolist()
    assert grid.width > 0 and grid.height > 0
    assert band in bands

    actual = overlay(features, {"sampled": source}, bands=[band])
    assert len(actual) == len(points)
    assert {"cell_i_0", "cell_j_0", "sampled"}.issubset(actual.columns)
    _assert_values_match(actual["sampled"], expected)


def _open_gcs_zarr_dataarray(source, variable):
    # Run through an explicit filesystem that we can close properly
    filesystem = gcsfs.GCSFileSystem(
        token="anon",
        access="read_only",
        asynchronous=True,
        skip_instance_cache=True,
    )
    dataset = None
    try:
        mapper = filesystem.get_mapper(source)
        dataset = xarray.open_zarr(mapper, consolidated=True, decode_coords="all")
        data = dataset[variable]
        x_dim = next(
            dim for dim in data.dims if dim.lower() in ("x", "lon", "longitude")
        )
        y_dim = next(
            dim for dim in data.dims if dim.lower() in ("y", "lat", "latitude")
        )
        data = data.rio.set_spatial_dims(x_dim=x_dim, y_dim=y_dim)
        if data.rio.crs is None and x_dim.lower() in ("lon", "longitude"):
            data = data.rio.write_crs("EPSG:4326")
        # Pick single element from dimension
        for dimension in tuple(data.dims):
            if (
                dimension not in (data.rio.x_dim, data.rio.y_dim)
                and data.sizes[dimension] > 1
            ):
                data = data.isel({dimension: 0})
        return dataset, data.squeeze(drop=True), filesystem
    except Exception:
        try:
            if dataset is not None:
                dataset.close()
        finally:
            _close_gcs_filesystem(filesystem)
        raise


def _close_gcs_filesystem(filesystem):
    """Close the GCS aiohttp session"""
    session = filesystem._session
    if session is None or session.closed:
        return

    loop = session._loop
    if loop.is_running():
        try:
            current_loop = asyncio.get_running_loop()
        except RuntimeError:
            current_loop = None
        if current_loop is loop:
            raise RuntimeError(
                "Close the GCS filesystem from outside its running event loop"
            )
        asyncio.run_coroutine_threadsafe(session.close(), loop).result(timeout=10)
    else:
        loop.run_until_complete(session.close())


@pytest.mark.skipif(
    not TEST_REMOTE_RASTER,
    reason="Environment variable SNAIL_TEST_REMOTE_RASTER not set",
)
def test_large_zarr_source_matches_direct_cell_values():
    source = (
        "gs://cmip6/CMIP6/CMIP/AS-RCEC/TaiESM1/1pctCO2/r1i1p1f1/Amon/hfls/gn/v20200225/"
    )

    dataset = None
    filesystem = None
    try:
        dataset, data, filesystem = _open_gcs_zarr_dataarray(source, "hfls")
        grid = GridDefinition.from_xarray(data)
        cells = _sample_cells(grid.width, grid.height)
        points = [
            Point(
                *(
                    grid.transform[0] * (col + 0.5) + grid.transform[2],
                    grid.transform[4] * (row + 0.5) + grid.transform[5],
                )
            )
            for col, row in cells
        ]
        expected = [
            data.isel({data.rio.x_dim: col, data.rio.y_dim: row}).compute().item()
            for col, row in cells
        ]
        features = geopandas.GeoDataFrame(
            {"sample": range(len(points))}, geometry=points, crs=grid.crs
        )
        actual = overlay(features, {"sampled": data})
        assert len(actual) == len(points)
        assert {"cell_i_0", "cell_j_0", "sampled"}.issubset(actual.columns)
        _assert_values_match(actual["sampled"], expected)
    finally:
        try:
            if dataset is not None:
                dataset.close()
        finally:
            if filesystem is not None:
                _close_gcs_filesystem(filesystem)
