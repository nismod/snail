"""GeoArrow helpers for the native splitter and aggregation onto grid cells."""

import geopandas
import numpy
import pyarrow

from snail.grid import GridDefinition as _GridDefinition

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

    Use it to feed a geometry column to :func:`snail.core.intersections.split_linestrings`
    or :func:`snail.core.intersections.split_polygons`. Call it directly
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
    at once. To keep the streaming memory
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
    reader = pyarrow.RecordBatchReader.from_stream(stream)
    geometry = []
    parent = []
    for batch in reader:
        # The GeoArrow extension name is on the field, so read the batch
        # before taking out its geometry column.
        geometry.append(geopandas.GeoDataFrame.from_arrow(batch).geometry.to_numpy())
        parent.append(batch.column("parent").to_numpy())
    if not geometry:
        return numpy.empty(0, dtype=object), numpy.empty(0, dtype=numpy.int64)
    return numpy.concatenate(geometry), numpy.concatenate(parent)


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
        A :class:`snail.grid.GridDefinition` that defines the raster bounds.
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
