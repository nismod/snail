"""Split GeoDataFrames along a grid, and aggregate values to grid cells

The GeoDataFrame splitters here are deprecated: use :func:`snail.split
<snail.operations.split>`.

:func:`to_geoarrow` and :func:`read_split_stream` feed and read the C++
splitters in :mod:`snail.core.intersections`.

:class:`snail.grid.GridDefinition` is importable here, but deprecated: use
the :mod:`snail.grid` path.
"""

import logging

import geopandas
import numpy
import pandas
import pyarrow
import shapely
import xarray

from snail._deprecation import deprecated
from snail.core.intersections import (
    split_geometries as split_geometries_core,
)
from snail.core.intersections import (
    split_linestrings as split_linestrings_core,
)
from snail.core.intersections import (
    split_polygons as split_polygons_core,
)

# re-exported, as GridDefinition was defined here until 0.7
from snail.grid import GridDefinition as _GridDefinition


def __getattr__(name):
    """Keep the old import working while directing users to ``snail.grid``."""
    if name == "GridDefinition":
        deprecated("snail.intersection.GridDefinition", "snail.grid.GridDefinition")
        return _GridDefinition
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


# Module-level logger
logger = logging.getLogger(__name__)


#: Batch size for splitting an in-memory geometry column.
#:
#: The extension splits one Arrow batch at a time, so an in-memory geometry
#: column is presented to it in batches of this many features: splitting a
#: whole table at once would give no sign of progress on a long job, and
#: would hold every piece of every feature in memory at once. A source that
#: brings its own batching - a GeoParquet reader, a Dataset scan - can be
#: split directly, and keeps whatever batch size it was read with; this only
#: governs the batches :func:`to_geoarrow` slices an in-memory column into.
#:
#: Each batch costs something fixed to set up and read back, so batches much
#: smaller than this measurably slow a large split down; much larger ones buy
#: no more speed and only raise the peak memory.
SPLIT_BATCH_SIZE = 5000


def to_geoarrow(
    geometries: geopandas.GeoSeries,
    batch_size: int = SPLIT_BATCH_SIZE,
    encoding: str = "geoarrow",
):
    """Geometry column as a stream of GeoArrow batches, for the extension

    GeoArrow holds the geometries as flat coordinate and offset buffers,
    which the extension reads directly - no geometry object is built per
    feature on either side of the interface. Batches are zero-copy slices
    of the one Arrow array, and the geometry type travels with them.

    This is what :func:`split_linestrings` and :func:`split_polygons`
    use to feed a geometry column to :func:`snail.core.intersections.split_linestrings`
    or :func:`snail.core.intersections.split_polygons`; call it directly
    only if you are working with those lower-level, Arrow-native functions
    yourself.

    Parameters
    ----------
    geometries: geopandas.GeoSeries
        Column of LineString or Polygon geometries to split.
    batch_size: int
        Number of features per batch. See :data:`SPLIT_BATCH_SIZE`.
    encoding: str
        ``"geoarrow"`` (the default) holds the coordinates in Arrow buffers,
        which the extension reads in place. It requires every geometry in the
        column to be the same, single-part type - geopandas raises
        ``ValueError: Geometry type combination is not supported`` otherwise.
        ``"WKB"`` serialises each geometry to a blob instead, which is slower
        to read but can carry a column of mixed or multi-part geometries;
        that is what :func:`split_geometries` uses.

    Returns
    -------
    pyarrow.Table
        A single-column ``"geometry"`` table, chunked into batches of
        ``batch_size`` features, implementing the Arrow PyCapsule stream
        interface (``__arrow_c_stream__``) that the extension consumes.
    """
    # Import the geometry column through its capsules rather than with
    # pyarrow.array, which would keep the values but drop the GeoArrow
    # extension name: that lives on the Arrow *field*, not on its type, and
    # is what tells the extension - and any later reader - which geometry
    # type these are.
    exported = (
        geometries.to_arrow(geometry_encoding="geoarrow", interleaved=True)
        if encoding == "geoarrow"
        else geometries.to_arrow(geometry_encoding=encoding)
    )
    schema_capsule, array_capsule = exported.__arrow_c_array__()
    field = pyarrow.Field._import_from_c_capsule(schema_capsule).with_name("geometry")
    array = pyarrow.Array._import_from_c_capsule(
        field.__arrow_c_schema__(), array_capsule
    )
    # A table of one column, chunked: only a table carries the field, and so
    # the extension name, through __arrow_c_stream__ to the extension.
    if batch_size <= 0:
        raise ValueError("batch_size must be greater than zero")
    batches = [array.slice(at, batch_size) for at in range(0, len(array), batch_size)]
    return pyarrow.Table.from_arrays(
        [pyarrow.chunked_array(batches, type=array.type)],
        schema=pyarrow.schema([field]),
    )


def read_split_stream(stream) -> tuple[numpy.ndarray, numpy.ndarray]:
    """Read a stream of split pieces from the extension into memory

    The split runs as the stream is read, a batch at a time, but this
    drains the stream fully and concatenates every batch: use it when you
    want the pieces as shapely geometries and are content to hold them all
    at once, which is what :func:`split_linestrings` and
    :func:`split_polygons` do. To keep the streaming memory
    benefit - splitting a source larger than memory, for example - iterate
    the stream yourself instead, e.g. with
    ``pyarrow.RecordBatchReader.from_stream(stream)``,
    and consume each record batch as it arrives.

    Parameters
    ----------
    stream
        A :class:`snail.core.intersections.SplitStream`, or any object
        implementing the Arrow PyCapsule stream interface
        (``__arrow_c_stream__``) with a ``"geometry"`` and a ``"parent"``
        column, such as the result of
        :func:`snail.core.intersections.split_linestrings` or
        :func:`snail.core.intersections.split_polygons`.

    Returns
    -------
    geometry: numpy.ndarray
        The split pieces, as shapely geometries.
    parent: numpy.ndarray
        For each piece, the index of the geometry it was split from.
    """
    geometry, parent, *_ = _read_split_stream(stream)
    return geometry, parent


def _read_split_stream(stream):
    """As :func:`read_split_stream`, also returning each piece's split_id"""
    reader = pyarrow.RecordBatchReader.from_stream(stream)
    geometry = []
    parent = []
    split_id = []
    cell_i = []
    cell_j = []
    for batch in reader:
        # read the batch as a frame rather than picking the geometry column
        # out first: the GeoArrow extension name is on the schema field, and
        # a column taken off a batch no longer carries it
        geometry.append(geopandas.GeoDataFrame.from_arrow(batch).geometry.to_numpy())
        parent.append(batch.column("parent").to_numpy())
        split_id.append(batch.column("split_id").to_numpy())
        cell_i.append(batch.column("cell_i").to_numpy())
        cell_j.append(batch.column("cell_j").to_numpy())
    if not geometry:
        return _no_pieces()
    return (
        numpy.concatenate(geometry),
        numpy.concatenate(parent),
        numpy.concatenate(split_id),
        numpy.concatenate(cell_i),
        numpy.concatenate(cell_j),
    )


def _no_pieces():
    return (
        numpy.empty(0, dtype=object),
        numpy.empty(0, dtype=numpy.int64),
        numpy.empty(0, dtype=numpy.int64),
        numpy.empty(0, dtype=numpy.int64),
        numpy.empty(0, dtype=numpy.int64),
    )


def _splits_frame(features, geometry, parent, split_id, cell_i, cell_j, grid):
    """Assemble split pieces back into a frame beside their parent features

    Each piece carries the attributes of the feature it came from, and a
    "split_id" column numbering that feature's pieces from zero.
    """
    # repeat each parent feature's attributes for each of its pieces
    splits_df = geopandas.GeoDataFrame(features.iloc[parent]).set_crs(
        grid.crs, allow_override=True
    )
    splits_df["split_id"] = split_id
    splits_df["cell_i"] = cell_i
    splits_df["cell_j"] = cell_j
    splits_df.geometry = geometry
    return splits_df


def _split(split_core, geometries, grid, encoding="geoarrow", **split_kwargs):
    """Split a geometry column, streaming batches through the extension"""
    if len(geometries) == 0:
        return _no_pieces()
    # The extension counts rows and columns: nrows spans the grid in y and
    # ncols in x, so they are the grid's height and width respectively.
    # Passed by name - transposing them silently moves the grid bounds,
    # which only shows up on a grid that is not square.
    return _read_split_stream(
        split_core(
            to_geoarrow(geometries, encoding=encoding),
            nrows=grid.height,
            ncols=grid.width,
            transform=grid.transform,
            **split_kwargs,
        )
    )


def _split_linestrings(
    linestring_features: geopandas.GeoDataFrame,
    grid: _GridDefinition,
    bounded=False,
) -> geopandas.GeoDataFrame:
    """Split linestrings along a grid

    Each piece lies within a single grid cell; together the pieces of a
    feature are that feature, cut up, so the split conserves its length.

    A MultiLineString is split part by part, and every piece of it keeps its
    feature's row. The parts are not merged first, even where they join:
    merge them beforehand (for example with :func:`shapely.line_merge`) if
    you want pieces that cross from one part to the next.

    Parameters
    ----------
    linestring_features: geopandas.GeoDataFrame
        Features to split; other columns are carried over onto each piece.
    grid: GridDefinition
        Grid to split along.
    bounded: bool
        If False (the default), a feature is split for its whole length,
        including any part that falls outside the grid. If True, splitting
        stops at the grid's edge: pieces outside the grid are left whole
        rather than cut at every gridline they would otherwise cross.
    """
    if (linestring_features.geometry.geom_type == "MultiLineString").any():
        # only the WKB split takes multi-part geometries
        return _split_geometries(linestring_features, grid, bounded=bounded)
    # split every feature in one call
    geometry, parent, split_id, cell_i, cell_j = _split(
        split_linestrings_core,
        linestring_features.geometry,
        grid,
        bounded=bounded,
    )
    logger.info(f"Split {len(linestring_features)} edges into {len(geometry)} pieces")
    return _splits_frame(
        linestring_features, geometry, parent, split_id, cell_i, cell_j, grid
    )


def _split_polygons(
    polygon_features: geopandas.GeoDataFrame, grid: _GridDefinition
) -> geopandas.GeoDataFrame:
    """Split polygons along a grid using the bounded C++ splitter."""
    # split every feature in one call: crossing into the extension per
    # feature costs far more than the splitting itself
    geometry, parent, split_id, cell_i, cell_j = _split(
        split_polygons_core, polygon_features.geometry, grid
    )
    logger.info(f"Split {len(polygon_features)} features into {len(geometry)} pieces")
    return _splits_frame(
        polygon_features, geometry, parent, split_id, cell_i, cell_j, grid
    )


def _split_geometries(
    features: geopandas.GeoDataFrame,
    grid: _GridDefinition,
    bounded=False,
) -> geopandas.GeoDataFrame:
    """Split features of any geometry type along a grid

    Unlike :func:`split_linestrings` and :func:`split_polygons`,
    this does not require every feature to be the same type. Each is handled
    on its own terms: LineStrings and Polygons are split, Points pass through
    unchanged, multi-part geometries are split part by part, and a
    GeometryCollection is split member by member. Every piece carries the
    attributes of the feature it came from, whatever that feature was, and an
    empty geometry comes back as itself rather than dropping its row.

    This is what to reach for when a layer holds more than one geometry type.
    For a layer that holds only one, the typed functions are cheaper: they
    read and write the coordinates as Arrow buffers, where this serialises
    every geometry through WKB in both directions.

    Parameters
    ----------
    features: geopandas.GeoDataFrame
        Features to split; other columns are carried over onto each piece.
    grid: GridDefinition
        Grid to split along.
    bounded: bool
        As :func:`split_linestrings`. Applies to the LineStrings among the
        features; Polygons are always split for their whole extent.

    Returns
    -------
    geopandas.GeoDataFrame
        One row per piece, with a ``"split_id"`` column numbering each
        feature's pieces from zero.
    """
    geometry, parent, split_id, cell_i, cell_j = _split(
        split_geometries_core,
        features.geometry,
        grid,
        encoding="WKB",
        bounded=bounded,
    )
    logger.info(f"Split {len(features)} features into {len(geometry)} pieces")
    return _splits_frame(features, geometry, parent, split_id, cell_i, cell_j, grid)


def idx_to_ij(idx: int, width: int, height: int) -> tuple[int]:
    return numpy.unravel_index(idx, (height, width))


def ij_to_idx(ij: tuple[int], width: int, height: int):
    return numpy.ravel_multi_index(ij, (height, width))


def aggregate_values_to_grid(
    splits: geopandas.GeoDataFrame,
    value_column: str,
    grid: _GridDefinition,
    index_i: str = "cell_i_0",
    index_j: str = "cell_j_0",
    fill_value: float = 0.0,
    dtype=None,
) -> numpy.ndarray:
    """Aggregate split-geometry attributes onto a raster-shaped array.

    Parameters
    ----------
    splits
        GeoDataFrame containing split geometries and raster index columns.
    value_column
        Name of the column to aggregate per cell (e.g. ``length_km``).
    grid
        A :class:`GridDefinition` that defines the raster bounds.
    index_i, index_j
        Column names storing raster column (``i``) and row (``j``) indices
        (default: the first grid's, as named by :func:`snail.split
        <snail.operations.split>`).
    fill_value
        Initial fill value for cells without observations.
    dtype
        Optional dtype for the resulting array. Defaults to promoting the
        column dtype with the fill value dtype.
    """
    missing = {value_column, index_i, index_j} - set(splits.columns)
    if missing:
        raise KeyError(
            f"Required columns {sorted(missing)} not present in splits dataframe"
        )
    df = (
        splits[[index_i, index_j, value_column]]
        .dropna(subset=(index_i, index_j))
        .copy()
    )

    height = grid.height
    width = grid.width

    df[index_i] = df[index_i].astype(int)
    df[index_j] = df[index_j].astype(int)

    in_bounds = (
        (df[index_i] >= 0)
        & (df[index_i] < width)
        & (df[index_j] >= 0)
        & (df[index_j] < height)
    )
    if not in_bounds.all():
        df = df[in_bounds]

    if df.empty:
        inferred_dtype = (
            numpy.array(fill_value).dtype if dtype is None else numpy.dtype(dtype)
        )
        return numpy.full((height, width), fill_value, dtype=inferred_dtype)

    # Grouby cell index and sum values
    df = df.groupby([index_j, index_i]).sum().reset_index()

    # Infer target dtype
    value_dtype = df[value_column].to_numpy(copy=False).dtype
    fill_dtype = numpy.array(fill_value).dtype
    target_dtype = (
        numpy.promote_types(value_dtype, fill_dtype)
        if dtype is None
        else numpy.dtype(dtype)
    )
    # Set up full result array
    result = numpy.full((height, width), fill_value, dtype=target_dtype)

    # Insert values from splits DataFrame
    rows = df[index_j].to_numpy(dtype=int, copy=False)
    cols = df[index_i].to_numpy(dtype=int, copy=False)
    vals = df[value_column].to_numpy(dtype=target_dtype, copy=False)
    result[(rows, cols)] = vals

    return result


# -- Deprecated in 0.7 -------------------------------------------------------
#
# The 0.6 functions for splitting a GeoDataFrame, and the helpers of its
# materialised overlay, kept for one release. :func:`snail.split <snail.operations.split>` and
# :func:`snail.overlay <snail.operations.overlay>` replace them.


def split_linestrings(linestring_features, grid, bounded=False):
    """Deprecated: use :func:`snail.split <snail.operations.split>`

    Splits as :func:`snail.split <snail.operations.split>`, but keeps the pieces in the grid's CRS,
    and names their cell columns "cell_i" and "cell_j".
    """
    deprecated("snail.intersection.split_linestrings", "snail.split")
    return _split_linestrings(linestring_features, grid, bounded=bounded)


def split_polygons(polygon_features, grid):
    """Deprecated: use :func:`snail.split <snail.operations.split>`, as :func:`split_linestrings`"""
    deprecated("snail.intersection.split_polygons", "snail.split")
    return _split_polygons(polygon_features, grid)


def split_polygons_experimental(polygon_features, grid):
    """Deprecated: use :func:`snail.split <snail.operations.split>`, as :func:`split_linestrings`"""
    deprecated("snail.intersection.split_polygons_experimental", "snail.split")
    return _split_polygons(polygon_features, grid)


def split_geometries(features, grid, bounded=False):
    """Deprecated: use :func:`snail.split <snail.operations.split>`, as :func:`split_linestrings`"""
    deprecated("snail.intersection.split_geometries", "snail.split")
    return _split_geometries(features, grid, bounded=bounded)


def split_points(points, _grid):
    """Deprecated: points need no splitting; :func:`snail.split <snail.operations.split>` takes them"""
    deprecated("snail.intersection.split_points", "snail.split")
    return points


def prepare_points(features):
    """Deprecated: :func:`snail.split <snail.operations.split>` takes multi-part geometries"""
    deprecated("snail.intersection.prepare_points", "snail.split")
    return features.explode(ignore_index=True)


def prepare_linestrings(features):
    """Deprecated: :func:`snail.split <snail.operations.split>` takes multi-part geometries

    Merges the parts of each MultiLineString where they join, then gives
    each part a row of its own, resetting the index.
    """
    deprecated("snail.intersection.prepare_linestrings", "snail.split")
    features.geometry = shapely.line_merge(features.geometry.values)
    return features.explode(ignore_index=True)


def prepare_polygons(features):
    """Deprecated: :func:`snail.split <snail.operations.split>` takes multi-part geometries"""
    deprecated("snail.intersection.prepare_polygons", "snail.split")
    return features.explode(ignore_index=True)


def generate_grid_boxes(grid):
    """Deprecated: a box polygon for each cell of a grid"""
    deprecated("snail.intersection.generate_grid_boxes", "shapely.box")
    a, b, c, d, e, f = grid.transform[:6]
    j, i = numpy.divmod(numpy.arange(grid.width * grid.height), grid.width)
    x = [i * a + j * b + c, (i + 1) * a + (j + 1) * b + c]
    y = [i * d + j * e + f, (i + 1) * d + (j + 1) * e + f]
    return geopandas.GeoDataFrame(
        geometry=shapely.box(
            numpy.minimum(*x), numpy.minimum(*y), numpy.maximum(*x), numpy.maximum(*y)
        ),
        crs=grid.crs,
    )


def split_features_for_rasters(features, grids, split_func=None, index_prefix=""):
    """Deprecated: use :func:`snail.split <snail.operations.split>`, which splits on several grids

    As in 0.6, the cells are in columns "i_{n}" and "j_{n}". ``split_func``
    is ignored: every geometry type is split.
    """
    deprecated("snail.intersection.split_features_for_rasters", "snail.split")
    from snail.operations import split

    return split(features, grids, index_prefix=index_prefix)


def get_raster_values_for_splits(
    splits, data, index_i="index_i", index_j="index_j"
) -> pandas.Series:
    """Deprecated: use :func:`snail.sampling.sample_cells`

    The value of a 2D numpy, dask or xarray raster in each split's cell, as
    in 0.6: nodata values are passed through, and cells outside the raster
    are NaN.
    """
    deprecated(
        "snail.intersection.get_raster_values_for_splits",
        "snail.sampling.sample_cells",
    )
    from snail.sampling import sample_cells

    if isinstance(data, xarray.DataArray):
        data = data.data
    values = sample_cells(data, splits[index_i], splits[index_j], nodata="keep").values
    if numpy.ma.getmaskarray(values).any():
        values = values.astype(numpy.result_type(values.dtype, numpy.float32))
        values = values.filled(numpy.nan)
    return pandas.Series(numpy.ma.getdata(values), index=splits.index)


def _midpoint_cells(geometries, grid) -> tuple[numpy.ndarray, numpy.ndarray]:
    """Cell (i, j) of the bounding-box midpoint of each geometry, as in 0.6

    The midpoint is nudged by machine epsilon, as the C++
    ``get_cell_indices`` did. Cells outside the grid, and empty or missing
    geometries, are (-1, -1).
    """
    bounds = shapely.bounds(numpy.asarray(geometries))
    epsilon = numpy.finfo(numpy.float64).eps
    x = (bounds[:, 2] + bounds[:, 0]) * 0.5 + epsilon
    y = (bounds[:, 3] + bounds[:, 1]) * 0.5 + epsilon
    a, b, c, d, e, f = (float(v) for v in grid.transform[:6])
    ideterminant = 1 / (a * e - b * d)
    inverse_a, inverse_b = e * ideterminant, -b * ideterminant
    inverse_d, inverse_e = -d * ideterminant, a * ideterminant
    inverse_c = -c * inverse_a - f * inverse_b
    inverse_f = -c * inverse_d - f * inverse_e
    with numpy.errstate(invalid="ignore"):
        col = numpy.floor(x * inverse_a + y * inverse_b + inverse_c)
        row = numpy.floor(x * inverse_d + y * inverse_e + inverse_f)
    outside = ~(
        numpy.isfinite(col)
        & numpy.isfinite(row)
        & (col >= 0)
        & (row >= 0)
        & (col < grid.width)
        & (row < grid.height)
    )
    i = numpy.where(outside, -1, numpy.nan_to_num(col)).astype(numpy.int64)
    j = numpy.where(outside, -1, numpy.nan_to_num(row)).astype(numpy.int64)
    return i, j


def apply_indices(features, grid, index_i="index_i", index_j="index_j"):
    """Deprecated: :func:`snail.split <snail.operations.split>` gives each piece its cell"""
    deprecated("snail.intersection.apply_indices", "snail.split")
    i, j = _midpoint_cells(features.geometry.values, grid)
    indexed = features.copy()
    indexed[index_i] = i
    indexed[index_j] = j
    return indexed


def get_indices(geom, grid, index_i="index_i", index_j="index_j") -> pandas.Series:
    """Deprecated: :func:`snail.split <snail.operations.split>` gives each piece its cell"""
    deprecated("snail.intersection.get_indices", "snail.split")
    i, j = _midpoint_cells([geom], grid)
    return pandas.Series(index=(index_i, index_j), data=[i[0], j[0]])
