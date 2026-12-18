import geopandas
import numpy
import pandas
import pyarrow
import pytest
from shapely.geometry import LineString, Point, box

from snail.measurement import (
    asset_measures,
    asset_totals,
    conservation_mismatches,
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


def test_whole_features_preserve_order_across_three_batches():
    batches = [
        pyarrow.record_batch({"asset_id": ids})
        for ids in (["a", "b"], ["b"], ["b", "c", "c", "d"], ["d"])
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
