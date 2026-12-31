"""Measure split geometries and compare them with their parent assets."""

from collections.abc import Iterable, Iterator

import geopandas as gpd
import numpy as np
import pandas as pd
import pyarrow
import shapely
from pyproj import Geod

WGS84_GEOD = Geod(ellps="WGS84")
GEOGRAPHIC_CRS = "EPSG:4326"

SPLIT_ID = "split_id"
LENGTH_M = "length_m"
AREA_M2 = "area_m2"
SHARE = "share"
GEOM_KIND = "geom_kind"

GEOMETRY_KINDS = {
    "Point": "point",
    "MultiPoint": "point",
    "LineString": "line",
    "MultiLineString": "line",
    "LinearRing": "line",
    "Polygon": "polygon",
    "MultiPolygon": "polygon",
}


def geometry_kinds(geometry: gpd.GeoSeries) -> pd.Series:
    """Kind of each geometry: "point", "line", "polygon" or "other"."""
    return geometry.geom_type.map(GEOMETRY_KINDS).fillna("other")


def is_metre_projected(crs) -> bool:
    """Whether a CRS is projected, with all axes in metres, so planar measures are in metres."""
    return crs.is_projected and all(
        axis.unit_name in ("metre", "meter") for axis in crs.axis_info
    )


def measure_geometries(geometry: gpd.GeoSeries) -> tuple[np.ndarray, np.ndarray]:
    """Length (lines) and area (polygons) of each geometry, in metres and square metres.

    Measured planar if the CRS is projected with metre units (see
    :func:`is_metre_projected`), otherwise geodesic (see :func:`geodesic_measures`).
    Other geometry kinds, and empty geometries, have length and area 0.
    """
    if geometry.crs is None:
        raise ValueError("Geometries need a CRS to measure lengths and areas")
    if not is_metre_projected(geometry.crs):
        return geodesic_measures(geometry)
    kind = _measured_kinds(geometry)
    length = np.where(kind == "line", geometry.length.to_numpy(), 0.0)
    area = np.where(kind == "polygon", geometry.area.to_numpy(), 0.0)
    return length, area


def _measured_kinds(geometry: gpd.GeoSeries) -> np.ndarray:
    return np.where(
        geometry.is_empty.to_numpy(), "other", geometry_kinds(geometry).to_numpy()
    )


def geodesic_measures(geometry: gpd.GeoSeries) -> tuple[np.ndarray, np.ndarray]:
    """Geodesic length (lines) and area (polygons) of each geometry, in metres and square metres.

    Other geometry kinds have length and area 0. Geometries must have a CRS.
    """
    if geometry.crs is None:
        raise ValueError("Geometries need a CRS to measure geodesic lengths and areas")
    kind = _measured_kinds(geometry)
    # pyproj gives signed areas, and only subtracts holes from polygons that are
    # oriented consistently: exteriors counter-clockwise, interiors clockwise
    lonlat = shapely.orient_polygons(
        geometry.to_crs(GEOGRAPHIC_CRS).to_numpy(), exterior_cw=False
    )
    length = np.zeros(len(lonlat))
    area = np.zeros(len(lonlat))
    is_line, is_polygon = kind == "line", kind == "polygon"
    length[is_line] = _geodesic_lengths(lonlat[is_line])
    area[is_polygon] = _geodesic_areas(lonlat[is_polygon])
    return length, area


def _geodesic_lengths(lines: np.ndarray) -> np.ndarray:
    """Length of each line, from the geodesics between consecutive vertices."""
    # Measure parts, so as not to join the end of one to the start of the next
    parts, line = shapely.get_parts(lines, return_index=True)
    vertices, part = shapely.get_coordinates(parts, return_index=True)
    start = np.flatnonzero(part[:-1] == part[1:])
    _, _, distance = WGS84_GEOD.inv(*vertices[start].T, *vertices[start + 1].T)
    return np.bincount(line[part[start]], weights=distance, minlength=len(lines))


def _geodesic_areas(polygons: np.ndarray) -> np.ndarray:
    """Area of each polygon, whose rings must be oriented consistently."""
    # pyproj measures one ring at a time: extract all coordinates at once first
    parts, polygon = shapely.get_parts(polygons, return_index=True)
    rings, part = shapely.get_rings(parts, return_index=True)
    vertices, ring = shapely.get_coordinates(rings, return_index=True)
    ends = np.cumsum(np.bincount(ring, minlength=len(rings)))
    x, y = vertices.T.copy()
    ring_area = np.zeros(len(rings))
    start = 0
    for k, end in enumerate(ends):
        ring_area[k], _ = WGS84_GEOD.polygon_area_perimeter(x[start:end], y[start:end])
        start = end
    return abs(np.bincount(polygon[part], weights=ring_area, minlength=len(polygons)))


def measure_splits(
    splits: gpd.GeoDataFrame,
    asset_id: str = "asset_id",
    totals: pd.Series | None = None,
) -> gpd.GeoDataFrame:
    """Add split number, geometry kind, length, area and share-of-asset columns to splits.

    Lengths and areas are in metres and square metres (see
    :func:`measure_geometries`). ``share`` is each split's fraction of its
    parent asset's total length (lines) or area (polygons), or one over the
    number of splits (points, or degenerate geometries with zero measure).
    ``geom_kind`` is "point", "line", "polygon" or "other".

    ``totals`` gives the length or area of each unsplit asset, indexed by
    asset identifier (see :func:`asset_totals`). Pass it so that shares are
    of the whole asset even if some pieces have been filtered out.

    When measuring an Arrow stream batch by batch, gather all pieces of
    each asset before calling this function. Without a positive parent
    total, the share uses the sum of measures or the piece count in the
    input frame. An existing ``split_id`` is preserved.
    """
    splits = splits.copy()
    if SPLIT_ID not in splits:
        splits[SPLIT_ID] = (
            splits.groupby(asset_id, sort=False).cumcount().astype("int64")
        )
    if splits.empty:
        splits[GEOM_KIND] = pd.Series(dtype="object")
        splits[LENGTH_M] = pd.Series(dtype="float64")
        splits[AREA_M2] = pd.Series(dtype="float64")
        splits[SHARE] = pd.Series(dtype="float64")
        return splits

    kind = geometry_kinds(splits.geometry).to_numpy()
    is_line = kind == "line"
    is_area = kind == "polygon"
    splits[GEOM_KIND] = kind
    splits[LENGTH_M], splits[AREA_M2] = measure_geometries(splits.geometry)

    measure = pd.Series(
        np.where(is_line, splits[LENGTH_M], np.where(is_area, splits[AREA_M2], 0.0)),
        index=splits.index,
    )
    grouped = measure.groupby(splits[asset_id], sort=False)
    total = grouped.transform("sum")
    count = grouped.transform("size")
    if totals is not None:
        whole = pd.Series(
            splits[asset_id].map(totals).to_numpy(dtype=float), index=splits.index
        )
        # fall back to the split total where the unsplit total is unknown or zero
        total = whole.where(whole > 0, total)
    splits[SHARE] = np.where(
        total > 0, measure / total.where(total > 0, 1.0), 1.0 / count
    )
    return splits


def asset_totals(features: gpd.GeoDataFrame, asset_id: str = "asset_id") -> pd.Series:
    """Length (lines) or area (polygons) of each unsplit asset, in metres or square metres.

    Measured as for :func:`measure_splits` (see :func:`measure_geometries`).

    Points and other geometries have total 0.
    """
    length, area = measure_geometries(features.geometry)
    return pd.Series(length + area, index=features[asset_id].to_numpy(), name="total")


def whole_features(
    batches: Iterable[pyarrow.RecordBatch], column: str = "asset_id"
) -> Iterator[pyarrow.RecordBatch]:
    """Regroup a split stream without dividing the pieces of a feature.

    Pieces must be contiguous by feature and ``column`` must identify distinct
    features. Only the unfinished trailing feature is held across batches.
    A feature with many pieces can exceed the upstream batch size.
    """
    held = []
    last_id = None
    for batch in batches:
        if not batch.num_rows:
            continue
        column_values = batch.column(column)
        if column_values.null_count:
            raise ValueError(f"{column!r} must not contain missing feature identifiers")
        labels = column_values.to_numpy(zero_copy_only=False)
        boundaries = np.flatnonzero(labels[:-1] != labels[1:]) + 1
        start = 0
        if held:
            if labels[0] == last_id:
                if not boundaries.size:
                    held.append(batch)
                    continue
                start = int(boundaries[0])
                held.append(batch.slice(0, start))
            yield _join_pieces(held)
        stop = int(boundaries[-1]) if boundaries.size else 0
        if stop > start:
            yield batch.slice(start, stop - start)
        held = [batch.slice(stop)]
        last_id = labels[-1]
    if held:
        yield _join_pieces(held)


def _join_pieces(batches):
    if len(batches) == 1:
        return batches[0]
    combined = pyarrow.Table.from_batches(batches).combine_chunks().to_batches()
    if len(combined) != 1:
        raise ValueError("This feature exceeds the size of an Arrow record batch")
    return combined[0]


def conservation_mismatches(
    expected: pd.Series,
    splits: pd.DataFrame,
    asset_id: str = "asset_id",
    rtol: float = 1e-3,
) -> pd.DataFrame:
    """Assets whose split lengths/areas do not add up to the unsplit asset's.

    Parameters
    ----------
    expected : pandas.Series
        Unsplit length or area of each asset, indexed by asset id (see
        :func:`asset_totals`).
    splits : pandas.DataFrame
        Measured splits (see :func:`measure_splits`). Each asset's split
        total is its ``length_m`` for lines and ``area_m2`` for polygons.
    rtol : float
        Relative tolerance, default 0.1%.

    Returns
    -------
    pandas.DataFrame
        Columns ``expected``, ``actual`` and ``rel_diff`` (absolute difference
        relative to expected), indexed by asset id, for assets with
        ``rel_diff > rtol`` and positive expected total, worst first. Assets
        with no splits at all have actual total 0.
    """
    return total_mismatches(expected, asset_measures(splits, asset_id), asset_id, rtol)


def asset_measures(splits: pd.DataFrame, asset_id: str = "asset_id") -> pd.Series:
    """Total length or area of each asset's measured splits in this batch."""
    if GEOM_KIND in splits.columns:
        kind = splits[GEOM_KIND]
        measure = np.where(
            kind == "line",
            splits[LENGTH_M],
            np.where(kind == "polygon", splits[AREA_M2], 0.0),
        )
    else:
        measure = splits[LENGTH_M].to_numpy() + splits[AREA_M2].to_numpy()
    return pd.Series(measure, index=splits[asset_id].to_numpy()).groupby(level=0).sum()


def total_mismatches(
    expected: pd.Series,
    actual: pd.Series,
    asset_id: str = "asset_id",
    rtol: float = 1e-3,
) -> pd.DataFrame:
    """Compare parent measures against per-asset totals, summed across batches.

    Concatenate the series returned by ``asset_measures`` for each batch to
    obtain ``actual``. Assets with no pieces have actual total zero.
    """
    actual = (
        actual.groupby(level=0)
        .sum()
        .reindex(expected.index, fill_value=0.0)
        .astype(float)
    )
    expected = expected.astype(float)
    positive = expected > 0
    rel_diff = (actual - expected).abs() / expected.where(positive)
    result = pd.DataFrame(
        {"expected": expected, "actual": actual, "rel_diff": rel_diff}
    )
    result = result[positive & (rel_diff > rtol)]
    result.index.name = asset_id
    return result.sort_values("rel_diff", ascending=False)
