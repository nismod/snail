"""Paired GeoParquet + Zarr output of an overlay"""

import os
import threading

import geopandas as gpd
import numpy as np
import pandas as pd
import pyarrow as pa
import pytest
import rioxarray  # noqa: F401  # registers the .rio accessor
import xarray as xr
from shapely.geometry import LineString

import snail
from snail.cli import snail as snail_cli
from snail.io import read_split_dataset, write_split_dataset


def _cube(name="depth", epochs=(2030, 2050)):
    """Values on a 4 x 4 north-up grid, by epoch and return period"""
    values = np.arange(len(epochs) * 3 * 16, dtype=np.float32).reshape(
        len(epochs), 3, 4, 4
    )
    return xr.DataArray(
        values,
        dims=("epoch", "rp", "y", "x"),
        coords={
            "epoch": list(epochs),
            "rp": [10, 100, 1000],
            "y": 3.5 - np.arange(4),
            "x": 0.5 + np.arange(4),
        },
        name=name,
    ).rio.write_crs("EPSG:4326")


@pytest.fixture
def assets():
    return gpd.GeoDataFrame(
        {"asset": ["a", "b", "c"], "kind": ["road", "rail", "road"]},
        geometry=[
            LineString([(0.5, 3.5), (1.5, 3.5)]),
            # runs off the grid to the east
            LineString([(2.25, 1.5), (5.75, 1.5)]),
            LineString([(3.5, 0.5), (3.5, 1.5)]),
        ],
        crs="EPSG:4326",
    )


def _stream(features, rasters, **kwargs):
    table = pa.table(features.to_arrow(geometry_encoding="WKB"))
    return snail.overlay(table, rasters, **kwargs)


def test_pieces_and_values_are_row_aligned(tmp_path, assets):
    speed = _cube().isel(epoch=0, rp=0).astype(np.int16).rio.write_nodata(-1)
    rasters = {"depth": _cube(), "speed": speed}
    expected = snail.overlay(assets, rasters).reset_index(drop=True)

    rows = write_split_dataset(
        _stream(assets, rasters, batch_size=1),
        tmp_path / "pieces.parquet",
        tmp_path / "values.zarr",
        id_column="asset",
        coords=["kind"],
        chunk_size=2,
    )
    pieces, values = read_split_dataset(tmp_path / "pieces.parquet")

    assert rows == len(expected) == len(pieces) == values.sizes["split"]
    # the values are in the store, not the file
    assert "depth" not in pieces.columns
    assert "depth_epoch_2030_rp_10" not in pieces.columns
    assert pieces["asset"].tolist() == values["asset"].values.tolist()
    assert values["kind"].values.tolist() == pieces["kind"].tolist()
    assert values["split_id"].values.tolist() == expected["split_id"].tolist()
    assert values["cell_i_0"].values.tolist() == expected["cell_i_0"].tolist()
    assert values["depth"].dims == ("split", "epoch", "rp")
    assert values["depth"].dtype == np.float32
    assert values["rp"].values.tolist() == [10, 100, 1000]
    np.testing.assert_array_equal(
        values["depth"].sel(epoch=2050, rp=100).values,
        expected["depth_epoch_2050_rp_100"].to_numpy(),
    )
    # integers keep their nodata as _FillValue, which xarray masks
    assert values["speed"].encoding["_FillValue"] == -1
    np.testing.assert_array_equal(values["speed"].values, expected["speed"].to_numpy())
    assert np.isnan(values["speed"].values).any()


def test_selected_band_is_an_attribute(tmp_path, assets, two_band_raster):
    write_split_dataset(
        _stream(assets, {"band": two_band_raster}, bands=[2]),
        tmp_path / "p.parquet",
        tmp_path / "p.zarr",
        id_column="asset",
    )
    _, values = read_split_dataset(tmp_path / "p.parquet")
    assert values["band"].dims == ("split",)
    assert values["band"].attrs["band"] == 2


def test_dates_label_their_dimension(tmp_path, assets):
    epochs = np.array(["2030-01-01", "2050-06-01"], dtype="datetime64[ns]")
    write_split_dataset(
        _stream(assets, _cube(epochs=epochs)),
        tmp_path / "p.parquet",
        tmp_path / "p.zarr",
        id_column="asset",
    )
    _, values = read_split_dataset(tmp_path / "p.parquet")
    np.testing.assert_array_equal(values["epoch"].values, epochs)


def test_shared_dimensions_must_have_the_same_labels(tmp_path, assets):
    rasters = {"now": _cube(), "later": _cube(epochs=(2070, 2100))}
    with pytest.raises(ValueError, match="different labels along dimension 'epoch'"):
        write_split_dataset(
            _stream(assets, rasters),
            tmp_path / "p.parquet",
            tmp_path / "p.zarr",
            id_column="asset",
        )


def test_needs_values_and_any_label_columns_given(tmp_path, assets):
    grid = snail.GridDefinition("EPSG:4326", 4, 4, (1, 0, 0, 0, -1, 4))
    split = snail.split(pa.table(assets.to_arrow(geometry_encoding="WKB")), grid)
    with pytest.raises(ValueError, match="raster value columns"):
        write_split_dataset(
            split, tmp_path / "p.parquet", tmp_path / "p.zarr", id_column="asset"
        )
    with pytest.raises(ValueError, match="'missing'"):
        write_split_dataset(
            _stream(assets, _cube()),
            tmp_path / "p.parquet",
            tmp_path / "p.zarr",
            id_column="missing",
        )


def test_reader_rejects_files_that_were_not_written_together(tmp_path, assets):
    for name, features in (("all", assets), ("some", assets.iloc[:1])):
        write_split_dataset(
            _stream(features, _cube()),
            tmp_path / f"{name}.parquet",
            tmp_path / f"{name}.zarr",
            id_column="asset",
        )
    with pytest.raises(ValueError, match="was not written with"):
        read_split_dataset(tmp_path / "all.parquet", tmp_path / "some.zarr")
    assets.to_parquet(tmp_path / "plain.parquet")
    with pytest.raises(ValueError, match="paired Zarr store"):
        read_split_dataset(tmp_path / "plain.parquet")


def test_reader_rejects_old_store_after_equal_length_rewrite(tmp_path, assets):
    path = tmp_path / "pieces.parquet"
    old_store = tmp_path / "old.zarr"
    write_split_dataset(_stream(assets, _cube()), path, old_store)
    write_split_dataset(
        _stream(assets.iloc[::-1], _cube()), path, tmp_path / "new.zarr"
    )

    with pytest.raises(ValueError, match="was not written with"):
        read_split_dataset(path, old_store)


def test_pair_paths_are_relative_to_their_targets(tmp_path, assets):
    targets = tmp_path / "targets"
    targets.mkdir()
    path, store = tmp_path / "pieces.parquet", tmp_path / "values.zarr"
    try:
        path.symlink_to(targets / path.name)
        store.symlink_to(targets / store.name, target_is_directory=True)
    except OSError as error:
        pytest.skip(f"Cannot create symlinks: {error}")
    write_split_dataset(_stream(assets, _cube()), path, store, id_column="asset")

    for override in (None, store):
        pieces, values = read_split_dataset(path, override)
        assert pieces["asset"].tolist() == values["asset"].values.tolist()


def test_boolean_values_distinguish_false_from_missing(tmp_path, assets):
    path = tmp_path / "pieces.parquet"
    raster = _cube().isel(epoch=0, rp=0) > 0
    expected = snail.overlay(assets, raster)["depth"].astype(float).to_numpy()
    write_split_dataset(_stream(assets, raster), path, tmp_path / "values.zarr")

    _, values = read_split_dataset(path)
    np.testing.assert_array_equal(values["depth"].values, expected)
    assert set(values["depth"].values[np.isfinite(expected)]) == {0, 1}
    assert np.isnan(values["depth"].values).any()


def test_paired_writer_requires_arrow_input(tmp_path, assets):
    path, store = tmp_path / "pieces.parquet", tmp_path / "values.zarr"
    with pytest.raises(TypeError, match=r"features\.to_arrow\(\)"):
        write_split_dataset(snail.overlay(assets, _cube()), path, store)
    assert not path.exists()
    assert not store.exists()


@pytest.mark.parametrize(
    "dtype",
    [
        "str",
        pytest.param(
            "T",
            marks=pytest.mark.skipif(
                not hasattr(np.dtypes, "StringDType"), reason="requires NumPy 2"
            ),
        ),
    ],
)
def test_paired_writer_preserves_variable_attrs_and_string_coordinates(
    tmp_path, assets, dtype
):
    cube = _cube().assign_coords(epoch=np.array(["baseline", "future"], dtype=dtype))
    cube = cube.assign_attrs(
        units="m", valid_range=np.array([0, 100]), description="depth"
    )
    source = snail.overlay(assets.to_arrow(), cube)
    write_split_dataset(source, tmp_path / "pieces.parquet", tmp_path / "values.zarr")
    _, values = read_split_dataset(tmp_path / "pieces.parquet")
    assert values.epoch.values.tolist() == ["baseline", "future"]
    assert values.depth.attrs["units"] == "m"
    assert values.depth.attrs["valid_range"] == [0, 100]
    assert values.depth.attrs["description"] == "depth"


def test_paired_writer_rejects_overlapping_destinations(tmp_path, assets):
    path = tmp_path / "pieces.parquet"
    for store in (path, path / "nested"):
        with pytest.raises(ValueError, match="distinct and separate"):
            write_split_dataset(_stream(assets, _cube()), path, store)
        assert not path.exists()


def test_failed_publish_restores_existing_outputs(tmp_path, assets, monkeypatch):
    path, store = tmp_path / "previous", tmp_path / "new-directory" / "previous"
    write_split_dataset(_stream(assets, _cube()), path, store, id_column="asset")
    previous_pieces, _ = read_split_dataset(path)
    replace = os.replace

    def fail_new_store(source, destination):
        if destination == store and source.name == "values.zarr":
            raise OSError("could not publish Zarr")
        return replace(source, destination)

    with monkeypatch.context() as patch:
        patch.setattr("snail.io.os.replace", fail_new_store)
        with pytest.raises(OSError, match="could not publish Zarr"):
            write_split_dataset(_stream(assets.iloc[::-1], _cube()), path, store)

    pieces, values = read_split_dataset(path)
    assert pieces.equals(previous_pieces)
    assert values["asset"].values.tolist() == previous_pieces["asset"].tolist()


def test_split_command_writes_paired_output(
    tmp_path, two_band_raster, lines_over_raster
):
    features = tmp_path / "lines.gpkg"
    lines_over_raster.to_file(features)
    output = tmp_path / "pieces.parquet"

    snail_cli(
        [
            "split",
            "--features",
            str(features),
            "--raster",
            str(two_band_raster),
            "--attribute",
            "--output",
            str(output),
            "-z",
            str(tmp_path / "values.zarr"),
            "--id-column",
            "name",
        ]
    )

    pieces, values = read_split_dataset(output)
    assert values["two_band"].dims == ("split", "band")
    assert values["two_band"].sel(band=2).values.tolist() == [100.0, 101.0, 122.0]
    assert values["name"].values.tolist() == pieces["name"].tolist()


def test_process_command_writes_paired_output(
    tmp_path, two_band_raster, lines_over_raster
):
    lines_over_raster.to_file(tmp_path / "lines.gpkg")
    pd.DataFrame(
        {"path": ["lines.gpkg"], "output_path": [str(tmp_path / "out.parquet")]}
    ).to_csv(tmp_path / "features.csv", index=False)
    pd.DataFrame(
        {"path": [str(two_band_raster)], "key": ["flood"], "bands": ["1"]}
    ).to_csv(tmp_path / "rasters.csv", index=False)

    snail_cli(
        [
            "process",
            "--directory",
            str(tmp_path),
            "--features",
            str(tmp_path / "features.csv"),
            "--rasters",
            str(tmp_path / "rasters.csv"),
            "-z",
            "--id-column",
            "name",
        ]
    )

    _, values = read_split_dataset(tmp_path / "out.parquet")
    assert values["flood"].values.tolist() == [0.0, 1.0, 22.0]


def test_paired_output_needs_geoparquet_but_not_an_id_column(
    tmp_path, two_band_raster, lines_over_raster
):
    features = tmp_path / "lines.gpkg"
    lines_over_raster.to_file(features)
    base = [
        "split",
        "-f",
        str(features),
        "-r",
        str(two_band_raster),
        "-a",
        "-z",
        str(tmp_path / "v.zarr"),
    ]
    with pytest.raises(SystemExit, match="GeoParquet"):
        snail_cli([*base, "-o", str(tmp_path / "p.gpkg")])

    snail_cli([*base, "-o", str(tmp_path / "p.parquet")])
    pieces, values = read_split_dataset(tmp_path / "p.parquet")
    assert "name" not in values.coords
    assert values["split_id"].values.tolist() == pieces["split_id"].tolist()


def test_missing_id_column_is_a_cli_error(tmp_path, two_band_raster, lines_over_raster):
    features = tmp_path / "lines.gpkg"
    lines_over_raster.to_file(features)
    with pytest.raises(SystemExit, match=r"Expected feature columns \['asset'\]"):
        snail_cli(
            [
                "split",
                *("-f", str(features), "-r", str(two_band_raster), "-a"),
                *("-o", str(tmp_path / "p.gpq"), "-z", str(tmp_path / "p.zarr")),
                *("--id-column", "asset"),
            ]
        )


def _batches_then(batches, error, read):
    """A stream of the batches, which then fails, counting batches read"""

    def generate():
        for batch in batches:
            read.append(batch)
            yield batch
        if error is not None:
            raise error

    return pa.RecordBatchReader.from_batches(batches[0].schema, generate())


def _read_ahead_running():
    return any(thread.name == "snail-read-ahead" for thread in threading.enumerate())


def test_error_reading_reaches_the_caller(tmp_path, assets):
    batches = list(_stream(assets, _cube(), batch_size=1))
    pieces = _batches_then(batches, RuntimeError("raster unreadable"), [])
    path, store = tmp_path / "p.parquet", tmp_path / "p.zarr"
    write_split_dataset(_stream(assets.iloc[:1], _cube()), path, store)

    with pytest.raises(RuntimeError, match="raster unreadable"):
        write_split_dataset(pieces, path, store, id_column="asset")
    assert not _read_ahead_running()
    previous_pieces, previous_values = read_split_dataset(path)
    assert previous_pieces["asset"].tolist() == ["a", "a"]
    assert previous_values["depth"].sizes["split"] == 2


def test_error_writing_stops_reading_ahead(tmp_path, assets):
    first = next(iter(_stream(assets.iloc[:1], _cube())))
    # a missing label fails the write of the first batch
    broken = first.set_column(
        first.schema.get_field_index("asset"),
        "asset",
        pa.nulls(first.num_rows, pa.string()),
    )
    read = []
    pieces = _batches_then([broken] + [first] * 20, None, read)

    with pytest.raises(ValueError, match="'asset' has missing values"):
        write_split_dataset(
            pieces, tmp_path / "p.parquet", tmp_path / "p.zarr", id_column="asset"
        )
    assert not _read_ahead_running()
    # the thread stopped reading: one batch written, one waiting, one read
    assert len(read) <= 3
