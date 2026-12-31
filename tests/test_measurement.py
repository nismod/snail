import geopandas
import numpy
import pandas
import pyarrow
import pytest
import shapely
from shapely.geometry import LineString, Point, Polygon, box
from shapely.geometry.polygon import orient

from snail.measurement import (
    WGS84_GEOD,
    asset_measures,
    asset_totals,
    conservation_mismatches,
    geodesic_measures,
    measure_geometries,
    measure_splits,
    total_mismatches,
    whole_features,
)


def test_split_measurements_use_parent_totals_and_preserve_split_ids():
    features = geopandas.GeoDataFrame(
        {"asset_id": ["road", "land", "point", "missing"]},
        geometry=[
            LineString([(0, 0), (10, 0)]),
            box(0, 0, 4, 5),
            Point(0, 0),
            LineString([(0, 0), (3, 0)]),
        ],
        crs="EPSG:3857",
    )
    pieces = geopandas.GeoDataFrame(
        {"asset_id": ["road", "road", "land", "point"], "split_id": [3, 4, 0, 0]},
        geometry=[
            LineString([(0, 0), (3, 0)]),
            LineString([(3, 0), (10, 0)]),
            box(0, 0, 2, 5),
            Point(0, 0),
        ],
        crs=features.crs,
    )
    totals = asset_totals(features)
    measured = measure_splits(pieces, totals=totals)
    numpy.testing.assert_array_equal(measured.split_id, [3, 4, 0, 0])
    numpy.testing.assert_allclose(measured.length_m, [3, 7, 0, 0])
    numpy.testing.assert_allclose(measured.area_m2, [0, 0, 10, 0])
    numpy.testing.assert_allclose(measured.share, [0.3, 0.7, 0.5, 1])
    report = conservation_mismatches(totals, measured)
    assert report.index.tolist() == ["missing", "land"]
    numpy.testing.assert_allclose(report.rel_diff, [1, 0.5])


def test_measure_geometries_uses_geodesic_metres_for_geographic_crs():
    geometry = geopandas.GeoSeries(
        [LineString([(0, 0), (1, 0)]), box(0, 0, 1, 1), Point(0, 0), None],
        crs="EPSG:4326",
    )
    lengths, areas = measure_geometries(geometry)
    numpy.testing.assert_allclose(lengths, [111319.49, 0, 0, 0], rtol=1e-6)
    numpy.testing.assert_allclose(areas, [0, 1.23088e10, 0, 0], rtol=1e-5)
    with pytest.raises(ValueError, match="need a CRS"):
        measure_geometries(geopandas.GeoSeries([Point(0, 0)]))


def test_whole_features_preserve_order_across_three_batches_and_an_empty_batch():
    batches = [
        pyarrow.record_batch({"asset_id": pyarrow.array(ids, type=pyarrow.string())})
        for ids in (["a", "b"], ["b"], [], ["b", "c", "c", "d"], ["d"])
    ]
    regrouped = list(whole_features(batches))
    assert [batch.column("asset_id").to_pylist() for batch in regrouped] == [
        ["a"],
        ["b", "b", "b"],
        ["c", "c"],
        ["d", "d"],
    ]


def test_conservation_uses_partial_totals_from_multiple_batches():
    expected = pandas.Series({"road": 10.0, "missing": 5.0})
    actual = [
        asset_measures(
            pandas.DataFrame({"asset_id": ["road"], "length_m": [part], "area_m2": [0]})
        )
        for part in (2.0, 8.0)
    ]
    assert total_mismatches(expected, pandas.concat(actual)).index.tolist() == [
        "missing"
    ]


def _splits():
    # Metre-based CRS so measures are exact
    return geopandas.GeoDataFrame(
        {
            "asset_id": ["a", "a", "b", "c"],
            "geometry": [
                LineString([(0, 0), (300, 0)]),
                LineString([(300, 0), (1000, 0)]),
                box(0, 0, 10, 20),
                Point(0, 0),
            ],
        },
        crs="EPSG:32740",
    )


def test_measure_splits():
    splits = measure_splits(_splits())
    assert splits.split_id.tolist() == [0, 1, 0, 0]
    assert splits.length_m.tolist() == pytest.approx([300, 700, 0, 0])
    assert splits.area_m2.tolist() == pytest.approx([0, 0, 200, 0])
    assert splits.share.tolist() == pytest.approx([0.3, 0.7, 1, 1])
    assert splits.geom_kind.tolist() == ["line", "line", "polygon", "point"]


def test_measure_splits_assigns_zero_share_to_slivers_of_nonzero_assets():
    pieces = geopandas.GeoDataFrame(
        {"asset_id": ["line", "line", "area", "area"]},
        geometry=[
            LineString([(0, 0), (1000, 0)]),
            LineString([(1000, 0), (1000, 0)]),
            box(0, 0, 10, 20),
            box(10, 0, 10, 20),
        ],
        crs="EPSG:32740",
    )
    splits = measure_splits(pieces)
    assert splits.length_m.tolist() == [1000, 0, 0, 0]
    assert splits.area_m2.tolist() == [0, 0, 200, 0]
    assert splits.share.tolist() == [1, 0, 1, 0]
    assert measure_splits(pieces.iloc[[1]]).share.tolist() == [1]


def test_conservation_mismatches():
    features = geopandas.GeoDataFrame(
        {
            "asset_id": ["a", "b", "c", "d", "e"],
            "geometry": [
                LineString([(0, 0), (1000, 0)]),
                LineString([(0, 10), (1000, 10)]),
                box(0, 0, 10, 20),
                Point(0, 0),
                LineString([(0, 20), (100, 20)]),
            ],
        },
        crs="EPSG:32740",
    )
    expected = asset_totals(features)
    assert expected.tolist() == pytest.approx([1000, 1000, 200, 0, 100])
    splits = geopandas.GeoDataFrame(
        {
            "asset_id": ["a", "a", "b", "c", "c", "d"],
            "geometry": [
                LineString([(0, 0), (400, 0)]),
                LineString([(400, 0), (1000, 0)]),
                LineString([(0, 10), (900, 10)]),  # lost 10%
                box(0, 0, 10, 10),
                box(0, 10, 10, 20),
                Point(0, 0),
            ],
        },
        crs="EPSG:32740",
    )
    result = conservation_mismatches(expected, measure_splits(splits))
    # b lost 10%, e has no splits at all
    assert result.index.tolist() == ["e", "b"]
    assert result.rel_diff.tolist() == pytest.approx([1.0, 0.1])
    assert result.actual.tolist() == pytest.approx([0, 900])
    assert conservation_mismatches(expected, measure_splits(splits), rtol=1.0).empty
    # the same from batches of whole assets, totalled as the exposure step does
    measured = measure_splits(splits)
    batches = [measured.iloc[:3], measured.iloc[3:]]
    actual = pandas.concat([asset_measures(batch) for batch in batches])
    pandas.testing.assert_frame_equal(total_mismatches(expected, actual), result)


HOLE = box(57.52, -20.28, 57.54, -20.26)
OUTER = box(57.5, -20.3, 57.6, -20.2)


def test_geodesic_measures():
    geometry = geopandas.GeoSeries(
        [
            LineString([(0, 0), (1, 0)]),  # one degree along the equator
            OUTER,
            Polygon(
                OUTER.exterior.coords, [HOLE.exterior.coords]
            ),  # hole wound the same way as the exterior
            orient(OUTER, -1.0),  # clockwise
            Point(57.5, -20.2),
            LineString(),
        ],
        crs="EPSG:4326",
    )
    length, area = geodesic_measures(geometry)
    assert length.tolist() == pytest.approx([111_319.491, 0, 0, 0, 0, 0])
    _, (outer_area, hole_area) = geodesic_measures(
        geopandas.GeoSeries([OUTER, HOLE], crs="EPSG:4326")
    )
    assert area.tolist() == pytest.approx(
        [0, outer_area, outer_area - hole_area, outer_area, 0, 0]
    )
    assert outer_area == pytest.approx(115_668_102, rel=1e-6)


def test_measure_geometries_planar_in_projected_metres():
    geometry = geopandas.GeoSeries(
        [LineString([(0, 0), (300, 400)]), box(0, 0, 10, 20), Point(0, 0)],
        crs="EPSG:32740",
    )
    length, area = measure_geometries(geometry)
    assert length.tolist() == [500, 0, 0]
    assert area.tolist() == [0, 200, 0]


@pytest.mark.parametrize(
    "crs", ["EPSG:4326", "EPSG:2263"]
)  # degrees, and a projected CRS in US survey feet
def test_measure_geometries_geodesic_otherwise(crs):
    geometry = geopandas.GeoSeries(
        [LineString([(57.5, -20.3), (57.6, -20.2)]), OUTER], crs="EPSG:4326"
    ).to_crs(crs)
    length, area = measure_geometries(geometry)
    expected_length, expected_area = geodesic_measures(geometry)
    assert length == pytest.approx(expected_length)
    assert area == pytest.approx(expected_area)
    assert length[0] == pytest.approx(
        15_340, rel=1e-2
    )  # about 0.1 degrees each way, near 20 S


def test_measures_need_crs():
    geometry = geopandas.GeoSeries([LineString([(0, 0), (1, 0)])])
    with pytest.raises(ValueError, match="CRS"):
        measure_geometries(geometry)
    with pytest.raises(ValueError, match="CRS"):
        geodesic_measures(geometry)


def test_geodesic_measures_match_pyproj_for_each_geometry():
    # exteriors counter-clockwise and holes clockwise, as pyproj expects
    geometries = shapely.from_wkt(
        [
            "LINESTRING (0 0, 1 0, 1 1)",
            "MULTILINESTRING ((0 0, 1 0), (5 5, 6 5))",  # the gap is not measured
            "POLYGON ((0 0, 4 0, 4 4, 0 4, 0 0), (1 1, 1 2, 2 2, 2 1, 1 1))",
            "LINESTRING (179.9 0, -179.9 0)",
            "POLYGON ((179 0, -179 0, -179 1, 179 1, 179 0))",
            "LINESTRING EMPTY",
            "POINT (1 1)",
            "MULTIPOLYGON (((0 0, 1 0, 1 1, 0 0)), ((5 5, 9 5, 9 9, 5 5)))",
            "POLYGON EMPTY",
            "LINESTRING Z (0 0 5, 1 1 9)",
        ]
    )
    is_line = ["LineString" in geometry.geom_type for geometry in geometries]
    expected_length = [
        WGS84_GEOD.geometry_length(geometry) if line else 0
        for geometry, line in zip(geometries, is_line, strict=True)
    ]
    expected_area = [
        0 if line else WGS84_GEOD.geometry_area_perimeter(geometry)[0]
        for geometry, line in zip(geometries, is_line, strict=True)
    ]

    length, area = geodesic_measures(geopandas.GeoSeries(geometries, crs="EPSG:4326"))

    numpy.testing.assert_allclose(length, expected_length, rtol=1e-12)
    numpy.testing.assert_allclose(area, expected_area, rtol=1e-12)


def test_geodesic_measures_of_no_geometries():
    length, area = geodesic_measures(geopandas.GeoSeries([], crs="EPSG:4326"))

    assert length.shape == area.shape == (0,)
