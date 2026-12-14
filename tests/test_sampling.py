import geopandas as gpd
import numpy as np
import pytest
import rasterio
from rasterio._env import get_gdal_config
from rasterio.io import MemoryFile
from rasterio.transform import from_origin
from shapely.geometry import Point

import snail.sampling
from snail.overlay import overlay_raster
from snail.sampling import (
    GDAL_CACHE_MB,
    RasterSampler,
    Sample,
    default_threads,
    sample_cells,
)


def _write(path, data, *, nodata=None, block=64, transform=None, crs="EPSG:4326"):
    count, height, width = data.shape
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        width=width,
        height=height,
        count=count,
        dtype=data.dtype,
        transform=transform or from_origin(0, height * 0.01, 0.01, 0.01),
        crs=crs,
        nodata=nodata,
        tiled=True,
        blockxsize=block,
        blockysize=block,
    ) as dataset:
        dataset.write(data)
    return path


@pytest.fixture
def grid_raster(tmp_path):
    data = np.arange(300 * 200, dtype=np.float32).reshape(1, 200, 300)
    return _write(tmp_path / "grid.tif", data), data[0]


@pytest.fixture
def two_band_raster(tmp_path):
    data = np.stack(
        [np.arange(64 * 64).reshape(64, 64), -np.arange(64 * 64).reshape(64, 64)]
    ).astype(np.int32)
    return _write(tmp_path / "two.tif", data), data


@pytest.mark.parametrize("threads", [1, 4])
def test_sample_matches_direct_reads_with_duplicates_and_invalid_cells(
    grid_raster, threads
):
    path, data = grid_raster
    rng = np.random.default_rng(0)
    i = rng.integers(-5, 305, 3_000)
    j = rng.integers(-5, 205, 3_000)
    i[:100], j[:100] = 7, 9  # many requests for one cell

    sample = sample_cells(path, i, j, threads=threads)

    inside = (i >= 0) & (i < 300) & (j >= 0) & (j < 200)
    assert sample.values.shape == (3_000, 1)
    assert sample.dims == ("band",)
    assert sample.coords["band"].tolist() == [1]
    np.testing.assert_array_equal(sample.values.mask[:, 0], ~inside)
    np.testing.assert_array_equal(
        sample.values.data[inside, 0], data[j[inside], i[inside]]
    )


def test_sample_reads_each_cell_once(grid_raster, monkeypatch):
    path, _ = grid_raster
    planned = []
    plan = snail.sampling.plan_block_windows

    def recording_plan(ii, jj, positions, *args):
        planned.append(len(positions))
        return plan(ii, jj, positions, *args)

    monkeypatch.setattr(snail.sampling, "plan_block_windows", recording_plan)
    sample_cells(path, np.array([3, 3, 3, 4]), np.array([1, 1, 1, 1]), threads=1)

    assert planned == [2]


def test_sampler_reads_several_rasters_and_bands(
    grid_raster, two_band_raster, tmp_path
):
    path, data = two_band_raster
    copy = _write(tmp_path / "copy.tif", data * 2)
    i, j = np.array([0, 63, 5]), np.array([0, 63, 7])

    with RasterSampler([path, copy], threads=2) as sampler:
        assert sampler.keys == ["two", "copy"]
        samples = sampler.sample(i, j)

    np.testing.assert_array_equal(samples["two"].values, data[:, j, i].T)
    np.testing.assert_array_equal(samples["copy"].values, 2 * data[:, j, i].T)
    assert samples["two"].values.dtype == np.int32
    assert samples["two"].coords["band"].tolist() == [1, 2]


def test_sampler_selects_bands(two_band_raster):
    path, data = two_band_raster
    sample = sample_cells(path, [1], [2], bands=[2])
    assert sample.coords["band"].tolist() == [2]
    assert sample.values.tolist() == [[data[1, 2, 1]]]


def test_sampler_rejects_rasters_on_different_grids(grid_raster, two_band_raster):
    with pytest.raises(ValueError, match="one grid"):
        RasterSampler([grid_raster[0], two_band_raster[0]])


@pytest.mark.parametrize(
    ("dtype", "nodata"),
    [
        ("float32", -3.4028234663852886e38),  # float32 lowest, as in JBA rasters
        ("float32", np.nan),
        ("uint8", 255),
        ("int16", -9999),
    ],
)
def test_nodata_is_masked_unless_kept(tmp_path, dtype, nodata):
    data = np.array([[[1, nodata], [2, 3]]]).astype(dtype)
    path = _write(tmp_path / "nodata.tif", data, nodata=nodata)
    i, j = np.array([0, 1, 0]), np.array([0, 0, 1])

    nulled = sample_cells(path, i, j)
    kept = sample_cells(path, i, j, nodata="keep")

    assert nulled.values.mask[:, 0].tolist() == [False, True, False]
    assert not kept.values.mask.any()
    assert kept.values.dtype == np.dtype(dtype)


def test_overlay_attributes_nodata_as_null(tmp_path):
    data = np.array([[[1.5, -9999.0]]], dtype=np.float32)
    path = _write(
        tmp_path / "depth.tif", data, nodata=-9999, transform=from_origin(0, 1, 1, 1)
    )
    points = gpd.GeoDataFrame(
        geometry=[Point(0.5, 0.5), Point(1.5, 0.5)], crs="EPSG:4326"
    )

    result = overlay_raster(points, path)
    kept = overlay_raster(points, path, nodata="keep")

    assert result["depth"].iloc[0] == 1.5
    assert np.isnan(result["depth"].iloc[1])
    assert kept["depth"].tolist() == [1.5, -9999.0]


def test_read_buffers_share_the_memory_budget_across_threads(grid_raster, monkeypatch):
    path, _ = grid_raster
    budgets = []
    plan = snail.sampling.plan_block_windows

    def recording_plan(*args):
        budgets.append(args[-1])
        return plan(*args)

    monkeypatch.setattr(snail.sampling, "plan_block_windows", recording_plan)
    for threads in (1, 4):
        sample_cells(path, [0], [0], threads=threads, max_raster_memory_mb=1)

    # float32: 4 bytes a pixel, the budget split among the reading threads
    assert budgets == [1024 * 1024 // 4, 1024 * 1024 // 4 // 4]


def test_open_dataset_is_reopened_in_reader_threads(grid_raster):
    path, data = grid_raster
    with rasterio.open(path) as dataset, RasterSampler(dataset, threads=2) as sampler:
        assert sampler.sources[0].reopen_name == str(path)
        values = sampler.sample([1, 2], [3, 4])[sampler.keys[0]].values
        assert sampler._opened  # read through datasets opened by the threads
    assert values[:, 0].tolist() == [data[3, 1], data[4, 2]]


def test_in_memory_dataset_is_read_in_calling_thread():
    data = np.arange(16, dtype=np.uint8).reshape(1, 4, 4)
    with MemoryFile() as memory:
        with memory.open(
            driver="GTiff",
            width=4,
            height=4,
            count=1,
            dtype="uint8",
            transform=from_origin(0, 4, 1, 1),
            crs="EPSG:4326",
        ) as dataset:
            dataset.write(data)
        with memory.open() as dataset, RasterSampler(dataset, threads=4) as sampler:
            assert sampler.sources[0].reopen_name is None
            values = sampler.sample([1, 3], [0, 2])[sampler.keys[0]].values
            assert not sampler._opened
    assert values[:, 0].tolist() == [1, 11]


def test_gdal_cache_is_limited_while_sampling_and_restored(grid_raster, monkeypatch):
    monkeypatch.delenv("GDAL_CACHEMAX", raising=False)
    before = get_gdal_config("GDAL_CACHEMAX")
    with RasterSampler(grid_raster[0], threads=1):
        during = get_gdal_config("GDAL_CACHEMAX")
    assert during == min(before, GDAL_CACHE_MB * 1024 * 1024)
    assert get_gdal_config("GDAL_CACHEMAX") == before


def test_gdal_cache_is_left_alone_when_user_set_it(grid_raster, monkeypatch):
    monkeypatch.setenv("GDAL_CACHEMAX", "1024")
    before = get_gdal_config("GDAL_CACHEMAX")
    with RasterSampler(grid_raster[0], threads=1):
        assert get_gdal_config("GDAL_CACHEMAX") == before


def test_sample_to_xarray_labels_bands_and_fills_masked_values():
    values = np.ma.MaskedArray([[1, 2], [3, 4]], mask=[[False, True], [False, False]])
    sample = Sample(values, ("band",), {"band": np.array([1, 2])})

    array = sample.to_xarray()

    assert array.dims == ("cell", "band")
    assert array.band.values.tolist() == [1, 2]
    assert np.isnan(array.values[0, 1])
    assert array.values[1].tolist() == [3, 4]


def test_default_threads_is_between_one_and_four():
    assert 1 <= default_threads() <= 4


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"threads": 0}, "threads"),
        ({"max_raster_memory_mb": 0}, "positive"),
        ({"nodata": "zero"}, "nodata"),
    ],
)
def test_sampler_validates_options(grid_raster, kwargs, message):
    with pytest.raises(ValueError, match=message):
        RasterSampler(grid_raster[0], **kwargs)
