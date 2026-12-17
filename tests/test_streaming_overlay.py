import json
import warnings

import geopandas as gpd
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import rasterio
import rioxarray  # noqa: F401  # registers the .rio accessor
import xarray as xr
from geopandas.testing import assert_geodataframe_equal
from shapely.geometry import LineString, Point

import snail
import snail.splitting
from snail.grid import GridDefinition
from snail.io import write_feature_batches
from snail.sampling import sample_cells
from snail.tensors import COORDS_METADATA, field_coords, flatten_tensors

GRID = GridDefinition("EPSG:4326", 4, 4, (1, 0, 0, 0, -1, 4))


def _reader(frame, batches):
    table = pa.table(frame.to_arrow(geometry_encoding="WKB"))
    return pa.RecordBatchReader.from_batches(table.schema, batches(table))


def _cube():
    """Values on the 4 x 4 grid of the fixtures, by return period and epoch"""
    values = np.arange(2 * 3 * 4 * 4, dtype=np.float32).reshape(2, 3, 4, 4)
    return xr.DataArray(
        values,
        dims=("epoch", "rp", "y", "x"),
        coords={
            "epoch": [2030, 2050],
            "rp": [10, 100, 1000],
            "y": 3.5 - np.arange(4),
            "x": 0.5 + np.arange(4),
        },
        name="depth",
    ).rio.write_crs("EPSG:4326")


def test_overlay_stream_is_lazy_and_preserves_source_batches(
    two_band_raster, lines_over_raster
):
    pulled = []

    def batches(table):
        for position in range(len(table)):
            pulled.append(position)
            yield table.slice(position, 1).to_batches()[0]

    result = snail.overlay(
        _reader(lines_over_raster, batches), two_band_raster, bands=[1], batch_size=1
    )
    assert pulled == []

    output = iter(result)
    first = next(output)
    assert pulled == [0]
    assert first.num_rows == 2  # one feature is never divided between batches
    second = next(output)
    assert pulled == [0, 1]
    assert second.num_rows == 1


def test_stream_and_geodataframe_overlays_are_equivalent(
    two_band_raster, lines_over_raster
):
    stream = snail.overlay(
        pa.table(lines_over_raster.to_arrow(geometry_encoding="WKB")),
        two_band_raster,
        batch_size=1,
    )
    streamed = gpd.GeoDataFrame.from_arrow(flatten_tensors(stream).read_all())

    frame = snail.overlay(lines_over_raster, two_band_raster)

    assert_geodataframe_equal(streamed, frame.reset_index(drop=True))


def test_stream_holds_a_tensor_column_per_raster(lines_over_raster):
    stream = snail.overlay(
        pa.table(lines_over_raster.to_arrow(geometry_encoding="WKB")), _cube()
    )

    field = stream.schema.field("depth")
    assert isinstance(field.type, pa.FixedShapeTensorType)
    assert field.type.shape == [2, 3]
    assert field.type.dim_names == ["epoch", "rp"]
    dims, coords = field_coords(field)
    assert dims == ("epoch", "rp")
    assert coords["rp"].tolist() == [10, 100, 1000]
    tensors = stream.read_all().column("depth").combine_chunks().to_numpy_ndarray()
    # line "a" runs through cells (0, 0) and (1, 0)
    np.testing.assert_array_equal(tensors[0], _cube().values[:, :, 0, 0])
    np.testing.assert_array_equal(tensors[1], _cube().values[:, :, 0, 1])


def test_geodataframe_overlay_flattens_tensors_and_keeps_the_index(
    lines_over_raster,
):
    features = lines_over_raster.set_index(pd.Index([10, 20], name="asset"))

    pieces = snail.overlay(features, {"flood": _cube()})

    assert pieces.index.tolist() == [10, 10, 20]
    assert pieces.index.name == "asset"
    assert "flood" not in pieces.columns
    assert pieces["flood_epoch_2050_rp_100"].tolist() == [
        _cube().sel(epoch=2050, rp=100).values[j, i]
        for i, j in [(0, 0), (1, 0), (2, 2)]
    ]


def test_dataset_variables_are_rasters_keyed_by_name(lines_over_raster):
    cube = _cube()
    dataset = xr.Dataset({"depth": cube, "speed": cube.isel(epoch=0, rp=0) * 2})

    pieces = snail.overlay(lines_over_raster, dataset)

    assert "speed" in pieces.columns
    assert "depth_epoch_2030_rp_10" in pieces.columns
    assert pieces["speed"].tolist() == (2 * pieces["depth_epoch_2030_rp_10"]).tolist()


def test_bands_apply_to_rasters_without_their_own(two_band_raster, lines_over_raster):
    rasters = pd.DataFrame(
        {
            "path": [two_band_raster, two_band_raster],
            "key": ["first", "both"],
            "bands": [None, "1,2"],
        }
    )

    pieces = snail.overlay(lines_over_raster, rasters, bands=[2])

    assert pieces["first"].tolist() == [100.0, 101.0, 122.0]
    assert pieces["both_band_1"].tolist() == [0.0, 1.0, 22.0]


def test_raster_keys_must_be_unique_and_new(two_band_raster, lines_over_raster):
    with pytest.raises(ValueError, match="unique"):
        snail.overlay(
            lines_over_raster,
            pd.DataFrame({"path": [two_band_raster] * 2, "key": ["x", "x"]}),
        )
    with pytest.raises(ValueError, match="already feature column names"):
        snail.overlay(lines_over_raster, {"name": two_band_raster})


def test_overlay_reads_a_path_lazily(tmp_path, two_band_raster, lines_over_raster):
    path = tmp_path / "lines.parquet"
    lines_over_raster.to_parquet(path)

    stream = snail.overlay(path, two_band_raster, bands=[1])

    assert isinstance(stream, pa.RecordBatchReader)
    assert stream.read_all().column("two_band").to_pylist() == [0.0, 1.0, 22.0]


def test_written_streams_hold_flat_columns(tmp_path, lines_over_raster):
    stream = snail.overlay(
        pa.table(lines_over_raster.to_arrow(geometry_encoding="WKB")), _cube()
    )

    write_feature_batches(stream, tmp_path / "pieces.parquet")

    schema = pq.read_schema(tmp_path / "pieces.parquet")
    assert "depth" not in schema.names
    assert "depth_epoch_2030_rp_1000" in schema.names
    assert gpd.read_parquet(tmp_path / "pieces.parquet").crs == "EPSG:4326"


def test_single_band_records_its_band_in_field_metadata(
    two_band_raster, lines_over_raster
):
    stream = snail.overlay(
        pa.table(lines_over_raster.to_arrow(geometry_encoding="WKB")),
        two_band_raster,
        bands=[2],
    )

    field = stream.schema.field("two_band")
    assert field.type == pa.float64()
    assert json.loads(field.metadata[COORDS_METADATA])["coords"]["band"]["values"] == 2


def test_split_takes_several_grids(lines_over_raster):
    fine = GridDefinition("EPSG:4326", 8, 8, (0.5, 0, 0, 0, -0.5, 4))

    pieces = snail.split(lines_over_raster, [GRID, fine])

    assert {"cell_i_0", "cell_j_0", "cell_i_1", "cell_j_1"} <= set(pieces.columns)


def test_split_bounded_leaves_lines_whole_outside_the_grid():
    line = gpd.GeoDataFrame(geometry=[LineString([(-3.5, 0.5), (1.5, 0.5)])])

    unbounded = snail.split(line, GRID)
    bounded = snail.split(line, GRID, bounded=True)

    assert len(unbounded) == 6
    assert bounded.geometry.apply(lambda g: list(g.coords)).tolist() == [
        [(-3.5, 0.5), (0.0, 0.5)],
        [(0.0, 0.5), (1.0, 0.5)],
        [(1.0, 0.5), (1.5, 0.5)],
    ]


def test_split_point_without_crs():
    points = gpd.GeoDataFrame({"sample_id": [0]}, geometry=[Point(0.5, 3.5)])
    grid = GridDefinition(None, 4, 4, (1, 0, 0, 0, -1, 4))

    result = snail.split(points, grid)

    assert result.geometry.iloc[0].equals(Point(0.5, 3.5))
    assert result[["cell_i_0", "cell_j_0"]].values.tolist() == [[0, 0]]


def test_split_stream_has_stable_empty_schema(lines_over_raster):
    table = pa.table(lines_over_raster.iloc[:0].to_arrow(geometry_encoding="WKB"))

    reader = snail.split(table, GRID)

    assert reader.schema.names[-3:] == ["split_id", "cell_i_0", "cell_j_0"]
    assert reader.read_all().num_rows == 0


def test_split_batches_an_input_table(monkeypatch):
    points = gpd.GeoDataFrame(geometry=[Point(0.5, 3.5)] * 5, crs=GRID.crs)
    table = pa.table(points.to_arrow())
    input_batch_sizes = []
    as_wkb = snail.splitting._as_wkb

    def record_input_size(column, field):
        input_batch_sizes.append(len(column))
        return as_wkb(column, field)

    monkeypatch.setattr(snail.splitting, "_as_wkb", record_input_size)

    assert snail.split(table, GRID, batch_size=2).read_all().num_rows == 5
    assert input_batch_sizes == [2, 2, 1]


@pytest.mark.parametrize("name", ["split_id", "cell_i_0", "cell_j_0", "__snail_row__"])
def test_split_rejects_colliding_feature_columns(name):
    points = gpd.GeoDataFrame({name: [10]}, geometry=[Point(0.5, 3.5)], crs=GRID.crs)

    with pytest.raises(ValueError, match=name):
        snail.split(points, GRID)


def test_overlay_rejects_flattened_column_matching_feature_column():
    points = gpd.GeoDataFrame(
        {"depth_rp_10": [10]}, geometry=[Point(0.5, 3.5)], crs=GRID.crs
    )
    data = _cube().isel(epoch=0, drop=True)

    with pytest.raises(ValueError, match="duplicate names.*depth_rp_10"):
        snail.overlay(points, data)


def test_flattened_raster_labels_must_remain_distinct():
    points = gpd.GeoDataFrame(geometry=[Point(0.5, 3.5)], crs=GRID.crs)
    data = _cube().isel(epoch=0, drop=True).assign_coords(rp=["a/b", "a-b", "c"])

    with pytest.raises(ValueError, match="duplicate names.*depth_rp_a-b"):
        snail.overlay(points, data)


def test_split_drops_null_geometries():
    frame = gpd.GeoDataFrame(
        {"name": ["missing", "point"], "geometry": [None, Point(0.5, 0.5)]},
        crs="EPSG:4326",
    )

    result = snail.split(
        pa.table(frame.to_arrow(geometry_encoding="WKB")),
        GridDefinition("EPSG:4326", 2, 2, (1, 0, 0, 0, 1, 0)),
    ).read_all()

    assert result.column("name").to_pylist() == ["point"]


# -- 0.6 functions, deprecated -------------------------------------------------


def test_overlay_raster_warns_and_keeps_its_columns(two_band_raster, lines_over_raster):
    with pytest.warns(FutureWarning, match="snail.overlay_raster is deprecated"):
        pieces = snail.overlay_raster(
            lines_over_raster, two_band_raster, bands=[1], column="sampled"
        )
    with pytest.warns(FutureWarning, match="snail.overlay_rasters"):
        both = snail.overlay_rasters(lines_over_raster, [two_band_raster])
    with pytest.warns(FutureWarning, match="snail.split_features"):
        split = snail.split_features(lines_over_raster, GRID)

    # with 0.6's names for the cell columns
    assert pieces["sampled"].tolist() == [0.0, 1.0, 22.0]
    assert pieces["index_i"].tolist() == [0, 1, 2]
    assert {"i_0", "j_0"} <= set(both.columns)
    assert {"index_i", "index_j"} <= set(split.columns)
    assert both["two_band_band_2"].tolist() == [100.0, 101.0, 122.0]
    assert len(split) == 3


def test_new_functions_do_not_warn(two_band_raster, lines_over_raster):
    with warnings.catch_warnings():
        warnings.simplefilter("error", FutureWarning)
        snail.overlay(lines_over_raster, two_band_raster)
        snail.split(lines_over_raster, GRID)


def test_reader_groups_mixed_dtype_vrt_bands(tmp_path):
    for name, dtype in (("byte.tif", "uint8"), ("float.tif", "float32")):
        with rasterio.open(
            tmp_path / name,
            "w",
            driver="GTiff",
            width=2,
            height=2,
            count=1,
            dtype=dtype,
            crs="EPSG:4326",
            transform=rasterio.transform.from_origin(0, 2, 1, 1),
        ) as dataset:
            dataset.write(np.ones((2, 2), dtype=dtype), 1)

    vrt = tmp_path / "mixed.vrt"
    vrt.write_text(
        """<VRTDataset rasterXSize="2" rasterYSize="2">
  <SRS>EPSG:4326</SRS><GeoTransform>0,1,0,2,0,-1</GeoTransform>
  <VRTRasterBand dataType="Byte" band="1"><SimpleSource>
    <SourceFilename relativeToVRT="1">byte.tif</SourceFilename><SourceBand>1</SourceBand>
    <SrcRect xOff="0" yOff="0" xSize="2" ySize="2"/><DstRect xOff="0" yOff="0" xSize="2" ySize="2"/>
  </SimpleSource></VRTRasterBand>
  <VRTRasterBand dataType="Float32" band="2"><SimpleSource>
    <SourceFilename relativeToVRT="1">float.tif</SourceFilename><SourceBand>1</SourceBand>
    <SrcRect xOff="0" yOff="0" xSize="2" ySize="2"/><DstRect xOff="0" yOff="0" xSize="2" ySize="2"/>
  </SimpleSource></VRTRasterBand>
</VRTDataset>"""
    )
    both = sample_cells(vrt, [0, 1], [0, 1], bands=[1, 2])
    byte = sample_cells(vrt, [0, 1], [0, 1], bands=[1])

    # read in a group per dtype, and given back in a dtype that holds both
    assert both.values.dtype == np.dtype("float32")
    assert both.values.tolist() == [[1.0, 1.0], [1.0, 1.0]]
    assert byte.values.dtype == np.dtype("uint8")
    assert byte.values.tolist() == [1, 1]
