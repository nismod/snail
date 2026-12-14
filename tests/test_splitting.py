import json

import geopandas as gpd
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import shapely
from shapely.geometry import LineString, box

from snail.intersection import GridDefinition
from snail.splitting import number_runs, split_stream

# north up, as most rasters are: rows run southwards from y = 10
GRID = GridDefinition("EPSG:4326", 10, 10, (1, 0, 0, 0, -1, 10))
# half-size cells, offset by a quarter, so its lines fall between GRID's
FINE = GridDefinition("EPSG:4326", 20, 20, (0.5, 0, 0.25, 0, -0.5, 10.25))


def _split(features, grids, **kwargs):
    return gpd.GeoDataFrame.from_arrow(
        split_stream(features, grids, **kwargs).read_all()
    )


def _planar(measure, frame):
    """A measure of each geometry in its own units, as a Series"""
    return pd.Series(measure(frame.geometry.values), index=frame.index)


def _cell(points, grid):
    """The cell of each point, worked out from the grid's transform"""
    a, _, c, _, e, f = grid.transform[:6]
    i = np.floor((shapely.get_x(points) - c) / a).astype(int)
    j = np.floor((shapely.get_y(points) - f) / e).astype(int)
    outside = (i < 0) | (j < 0) | (i >= grid.width) | (j >= grid.height)
    return np.where(outside, -1, i), np.where(outside, -1, j)


@pytest.fixture
def lines():
    rng = np.random.default_rng(1)
    starts = rng.uniform(-1, 11, (40, 2))
    ends = starts + rng.uniform(-3, 3, (40, 2))
    return gpd.GeoDataFrame(
        {"name": [f"line {n}" for n in range(40)]},
        geometry=[LineString([s, e]) for s, e in zip(starts, ends)],
        crs="EPSG:4326",
    )


def test_pieces_are_recorded_in_the_cell_they_lie_in(lines):
    pieces = _split(lines, [GRID])

    midpoints = shapely.line_interpolate_point(
        pieces.geometry.values, 0.5, normalized=True
    )
    i, j = _cell(midpoints, GRID)
    np.testing.assert_array_equal(pieces["cell_i_0"], i)
    np.testing.assert_array_equal(pieces["cell_j_0"], j)
    assert (pieces["cell_i_0"] == -1).any()  # some lines leave the grid


@pytest.mark.parametrize("split_batch_size", [1, 7, 65_536])
def test_split_id_numbers_each_features_pieces_across_grids(lines, split_batch_size):
    pieces = _split(lines, [GRID, FINE], split_batch_size=split_batch_size)

    # numbered from zero, in order, within each feature
    for _, group in pieces.groupby("name", sort=False):
        assert group["split_id"].tolist() == list(range(len(group)))
    # each piece lies within one cell of both grids
    midpoints = shapely.line_interpolate_point(
        pieces.geometry.values, 0.5, normalized=True
    )
    for n, grid in enumerate([GRID, FINE]):
        i, j = _cell(midpoints, grid)
        np.testing.assert_array_equal(pieces[f"cell_i_{n}"], i)
        np.testing.assert_array_equal(pieces[f"cell_j_{n}"], j)
    # and together they are the features
    np.testing.assert_allclose(
        _planar(shapely.length, pieces).groupby(pieces["name"]).sum().sort_index(),
        _planar(shapely.length, lines).set_axis(lines["name"]).sort_index(),
    )


def test_number_runs_carries_a_feature_into_the_next_batch():
    first, carry = number_runs(np.array([0, 0, 1, 1, 1]), (-1, 0))
    second, carry = number_runs(np.array([1, 2, 2]), carry)

    assert first.tolist() == [0, 1, 0, 1, 2]
    assert second.tolist() == [3, 0, 1]
    assert carry == (2, 2)


def test_index_prefix_names_the_cell_columns(lines):
    reader = split_stream(lines, [GRID, FINE], index_prefix="grid_")

    assert reader.schema.names[-5:] == [
        "split_id",
        "grid_i_0",
        "grid_j_0",
        "grid_i_1",
        "grid_j_1",
    ]


def test_polygons_beyond_the_grid_keep_their_area():
    polygons = gpd.GeoDataFrame(
        geometry=[box(-2.5, 4.2, 12.5, 5.8), box(20, 20, 21, 21)], crs="EPSG:4326"
    )

    pieces = _split(polygons, [GRID])

    area = _planar(shapely.area, pieces)
    np.testing.assert_allclose(area.sum(), _planar(shapely.area, polygons).sum())
    outside = pieces["cell_i_0"] == -1
    assert (pieces.loc[outside, "cell_j_0"] == -1).all()
    np.testing.assert_allclose(area[~outside].sum(), 10 * 1.6)


def test_pieces_go_back_to_the_features_crs(lines):
    projected = lines.to_crs("EPSG:3857")

    pieces = _split(projected, [GRID])

    assert pieces.crs == "EPSG:3857"
    midpoints = shapely.line_interpolate_point(
        pieces.geometry.values, 0.5, normalized=True
    )
    in_grid_crs = gpd.GeoSeries(midpoints, crs="EPSG:3857").to_crs("EPSG:4326")
    inside = pieces["cell_i_0"].to_numpy() >= 0
    i, j = _cell(in_grid_crs.values, GRID)
    np.testing.assert_array_equal(pieces["cell_i_0"][inside], i[inside])
    np.testing.assert_array_equal(pieces["cell_j_0"][inside], j[inside])


def test_native_geoarrow_features_are_split(lines):
    native = pa.table(lines.to_arrow(geometry_encoding="geoarrow"))

    pieces = _split(native, [GRID])

    assert len(pieces) == len(_split(lines, [GRID]))
    assert pieces.crs == "EPSG:4326"


def test_covering_columns_are_dropped_and_geo_metadata_describes_pieces(
    lines, tmp_path
):
    path = tmp_path / "lines.parquet"
    lines.to_parquet(path, write_covering_bbox=True)
    source = pq.ParquetFile(path)
    assert "bbox" in source.schema_arrow.names

    reader = split_stream(
        pa.RecordBatchReader.from_batches(source.schema_arrow, source.iter_batches()),
        [GRID],
    )

    assert "bbox" not in reader.schema.names
    geo = json.loads(reader.schema.metadata[b"geo"])
    assert "covering" not in geo["columns"]["geometry"]
    assert geo["columns"]["geometry"]["encoding"] == "WKB"
    # so the pieces written as they come are GeoParquet
    pq.write_table(reader.read_all(), tmp_path / "pieces.parquet")
    pieces = gpd.read_parquet(tmp_path / "pieces.parquet")
    assert len(pieces) > len(lines)
    assert pieces.crs == "EPSG:4326"


def test_null_geometries_are_dropped(lines):
    lines.loc[3, "geometry"] = None

    pieces = _split(lines, [GRID])

    assert "line 3" not in set(pieces["name"])
    assert "line 4" in set(pieces["name"])
