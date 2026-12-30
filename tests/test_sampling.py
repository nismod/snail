from concurrent.futures import ThreadPoolExecutor
from threading import Event

import dask.array as da
import geopandas as gpd
import numpy as np
import pytest
import rasterio
import rioxarray  # noqa: F401  # registers the .rio accessor
import xarray as xr
from rasterio._env import get_gdal_config
from rasterio.io import MemoryFile
from rasterio.transform import from_origin
from shapely.geometry import Point

import snail.sampling
from snail.grid import GridDefinition
from snail.operations import overlay
from snail.sampling import (
    GDAL_CACHE_MB,
    RasterSampler,
    Sample,
    default_threads,
    sample_cells,
)
from snail.tensors import flat_names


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
    # a single band is a scalar, labelled with its band number
    assert sample.values.shape == (3_000,)
    assert sample.dims == ()
    assert sample.coords == {"band": 1}
    np.testing.assert_array_equal(sample.values.mask, ~inside)
    np.testing.assert_array_equal(
        sample.values.data[inside], data[j[inside], i[inside]]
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
    assert sample.coords == {"band": 2}
    assert sample.values.tolist() == [data[1, 2, 1]]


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

    assert nulled.values.mask.tolist() == [False, True, False]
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

    result = overlay(points, path)
    kept = overlay(points, path, nodata="keep")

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
    assert values.tolist() == [data[3, 1], data[4, 2]]


def test_failed_read_waits_for_other_workers_before_closing(grid_raster, monkeypatch):
    path, _ = grid_raster
    started = Event()
    draining = Event()
    release = Event()
    read_window = snail.sampling._RasterioSource.read_window
    wait = snail.sampling.wait

    def read(source, columns, window, dataset):
        if source.key == "failure":
            assert started.wait(5)
            raise OSError("failed raster read")
        started.set()
        assert release.wait(5)
        assert not dataset.closed
        return read_window(source, columns, window, dataset)

    def drain(futures):
        draining.set()
        return wait(futures)

    monkeypatch.setattr(snail.sampling._RasterioSource, "read_window", read)
    monkeypatch.setattr(snail.sampling, "wait", drain)
    sampler = RasterSampler({"failure": path, "blocked": path}, threads=2)
    with ThreadPoolExecutor(2) as pool:
        sampler.open(pool)
        with ThreadPoolExecutor(1) as caller:
            future = caller.submit(sampler.sample, [0], [0])
            try:
                assert draining.wait(5)
                assert not future.done()
                assert all(not dataset.closed for dataset in sampler._opened)
            finally:
                release.set()
            with pytest.raises(OSError, match="failed raster read"):
                future.result(timeout=5)
        sampler.close()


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
    assert values.tolist() == [1, 11]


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


def _cube():
    """A raster with return period and epoch dimensions, on a 3 x 4 grid"""
    values = np.arange(2 * 3 * 3 * 4, dtype=np.float32).reshape(2, 3, 3, 4)
    return xr.DataArray(
        values,
        dims=("epoch", "rp", "y", "x"),
        coords={
            "epoch": [2030, 2050],
            "rp": [10, 100, 1000],
            "y": 2.5 - np.arange(3),
            "x": 0.5 + np.arange(4),
        },
        name="depth",
    ).rio.write_crs("EPSG:4326")


@pytest.mark.parametrize("backing", ["memory", "dask", "lazy"])
def test_array_raster_keeps_its_labelled_dimensions(backing, tmp_path):
    cube = _cube()
    if backing == "dask":
        cube = cube.chunk({"y": 2, "x": 2})
    elif backing == "lazy":
        cube.to_dataset().to_zarr(tmp_path / "cube.zarr", consolidated=False)
        cube = xr.open_zarr(tmp_path / "cube.zarr", chunks=None, consolidated=False)[
            "depth"
        ]
    i, j = np.array([0, 3, 2, 9]), np.array([0, 2, 1, 0])

    sample = sample_cells(cube, i, j, threads=2)

    assert sample.dims == ("epoch", "rp")
    assert sample.coords["epoch"].tolist() == [2030, 2050]
    assert sample.coords["rp"].tolist() == [10, 100, 1000]
    expected = cube.values[:, :, j[:3], i[:3]].transpose(2, 0, 1)
    np.testing.assert_array_equal(sample.values[:3], expected)
    assert sample.values.mask[3].all()  # outside the grid


def test_array_raster_without_a_grid_can_still_be_sampled():
    values = np.arange(12).reshape(3, 4)

    with RasterSampler(values) as sampler:
        assert sampler.grid is None
        sample = sampler.sample([1, 3], [0, 2])[sampler.keys[0]]

    assert sample.values.tolist() == [1, 11]
    assert sample.values.dtype == values.dtype


def test_dask_array_raster_is_read_by_window():
    values = da.from_array(np.arange(2 * 6 * 6).reshape(2, 6, 6), chunks=(2, 3, 3))

    sample = sample_cells(values, [5, 0], [5, 0], threads=2)

    assert sample.dims == ("dim_0",)
    assert sample.values.tolist() == [[35, 71], [0, 36]]


def test_dask_window_can_decode_a_chunk_larger_than_the_window_budget():
    values = np.arange(16 * 16, dtype="uint8").reshape(16, 16)
    decoded_shapes = []

    def record_chunk(chunk):
        decoded_shapes.append(chunk.shape)
        return chunk

    raster = da.from_array(values, chunks=(16, 16)).map_blocks(
        record_chunk, meta=np.empty((0, 0), dtype=values.dtype)
    )

    sample = sample_cells(raster, [1], [2], threads=1, max_raster_memory_mb=16 / 2**20)

    assert sample.values.tolist() == [values[2, 1]]
    assert decoded_shapes == [(16, 16)]


def test_array_raster_masks_nan_and_its_nodata_value():
    cube = _cube().isel(epoch=0, rp=0).astype(np.float32)
    cube[0, 0] = np.nan
    cube[0, 1] = -1
    cube = cube.rio.write_nodata(-1)

    nulled = sample_cells(cube, [0, 1, 2], [0, 0, 0])
    kept = sample_cells(cube, [0, 1, 2], [0, 0, 0], nodata="keep")

    assert nulled.values.mask.tolist() == [True, True, False]
    assert kept.values.mask.tolist() == [False, False, False]


def test_bands_select_along_the_band_dimension():
    cube = _cube().isel(epoch=0).rename(rp="band")

    both = sample_cells(cube, [1], [1], bands=[1000, 10])
    one = sample_cells(cube, [1], [1], bands=[100])

    assert both.dims == ("band",)
    assert both.coords["band"].tolist() == [1000, 10]
    assert one.dims == ()
    assert one.coords == {"band": 100}
    assert one.values.tolist() == [cube.sel(band=100).values[1, 1]]
    with pytest.raises(ValueError, match="does not contain band"):
        sample_cells(cube, [1], [1], bands=[5])


def test_bands_need_a_band_dimension():
    with pytest.raises(ValueError, match="no band dimension"):
        sample_cells(_cube(), [0], [0], bands=[2])


def test_implicit_band_numbers_survive_selection():
    data = _cube().isel(epoch=0).rename(rp="band").drop_vars("band")

    sample = sample_cells(data, [0], [0], bands=[2])

    assert sample.coords == {"band": 2}
    assert sample.values.tolist() == [data.values[1, 0, 0]]


def test_string_band_labels_survive_selection():
    data = _cube().isel(epoch=0).rename(rp="band")
    data = data.assign_coords(band=["red", "01", "blue"])

    sample = sample_cells(data, [0], [0], bands=["01", "red"])

    assert sample.coords["band"].tolist() == ["01", "red"]
    assert sample.values.tolist() == [[data.values[1, 0, 0], data.values[0, 0, 0]]]


def test_array_raster_grid_matches_its_coordinates():
    with RasterSampler(_cube()) as sampler:
        assert sampler.grid.width == 4 and sampler.grid.height == 3
        assert tuple(sampler.grid.transform) == (1, 0, 0, 0, -1, 3)


def test_grid_from_geozarr_attributes():
    cube = _cube().drop_vars(["x", "y", "spatial_ref"])
    cube.attrs = {
        "spatial:dimensions": ["y", "x"],
        "spatial:shape": [3, 4],
        "spatial:transform": [1, 0, 0, 0, -1, 3],
        "proj:code": "EPSG:4326",
    }

    grid = GridDefinition.from_xarray(cube)

    assert (grid.width, grid.height) == (4, 3)
    assert grid.transform == (1, 0, 0, 0, -1, 3)
    assert grid.crs == "EPSG:4326"
    assert sample_cells(cube, [3], [2]).values.shape == (1, 2, 3)


def test_flat_names_label_each_element():
    coords = {
        "rp": np.array([10, 100]),
        "when": np.array(["2030-01-01", "2050-06-01T12:00"], dtype="datetime64[m]"),
        "scenario": np.array(["ssp1 2.6", "1.5"]),
        "fraction": np.array([0.1, 2.0]),
    }

    assert flat_names("depth", (), {}) == ["depth"]
    assert flat_names("depth", ("rp",), coords) == ["depth_rp_10", "depth_rp_100"]
    assert flat_names("x", ("when",), coords) == [
        "x_when_2030-01-01",
        "x_when_2050-06-01T12:00:00",
    ]
    assert flat_names("x", ("scenario", "fraction"), coords) == [
        "x_scenario_ssp1-2.6_fraction_0.1",
        "x_scenario_ssp1-2.6_fraction_2",
        "x_scenario_1.5_fraction_0.1",
        "x_scenario_1.5_fraction_2",
    ]


def test_overlay_attributes_each_element_of_an_array_raster():
    points = gpd.GeoDataFrame(geometry=[Point(1.5, 1.5)], crs="EPSG:4326")

    result = overlay(points, _cube())

    assert "depth_epoch_2050_rp_1000" in result.columns
    assert result["depth_epoch_2050_rp_1000"].item() == _cube().values[1, 2, 1, 1]


def test_raster_file_and_geozarr_array_share_a_grid(grid_raster):
    path = grid_raster[0]
    with rasterio.open(path) as dataset:
        array = xr.DataArray(dataset.read(1), dims=("y", "x"))
        array.attrs = {
            "spatial:dimensions": ["y", "x"],
            "spatial:shape": list(dataset.shape),
            "spatial:transform": list(dataset.transform)[:6],
            "proj:code": dataset.crs.to_string(),
        }

    with RasterSampler({"file": path, "array": array}) as sampler:
        samples = sampler.sample([0, 1], [0, 1])

    np.testing.assert_array_equal(samples["file"].values, samples["array"].values)


def test_rasters_with_rounding_differences_share_a_grid(tmp_path):
    data = np.arange(64 * 64, dtype=np.float32).reshape(1, 64, 64)
    first = _write(
        tmp_path / "first.tif", data, transform=from_origin(5, 1, 0.01, 0.01)
    )
    second = _write(
        tmp_path / "second.tif", data, transform=from_origin(5 + 1e-12, 1, 0.01, 0.01)
    )
    grid = GridDefinition.from_raster(first)
    assert grid != GridDefinition.from_raster(second)

    with RasterSampler([first, second]) as sampler:
        assert sampler.grid == grid

    points = gpd.GeoDataFrame(geometry=[Point(5.005, 0.995)], crs="EPSG:4326")
    pieces = overlay(points, [first, second])
    assert "cell_i_0" in pieces.columns and "cell_i_1" not in pieces.columns
    assert pieces[["first", "second"]].to_numpy().tolist() == [[0, 0]]
