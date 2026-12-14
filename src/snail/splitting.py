"""Split a stream of vector features along one or more raster grids

The C++ extension does the cutting. For each piece it gives back the index
of the feature it came from, its number among that feature's pieces, and
the grid cell it lies in. This module feeds it Arrow batches and puts each
piece's attributes back beside it, all in Arrow and numpy, without building
a GeoDataFrame.

Pieces stay in the features' CRS. Features are reprojected to a grid's CRS
only to be cut, and only if the two differ.
"""

import json

import numpy
import pyarrow
import pyarrow.compute
import pyproj
import shapely

from snail.core.intersections import split_geometries as _split_geometries_core
from snail.io import _geoparquet_schema

#: Rows in a batch of features read from an in-memory table, and the target
#: number of pieces in a batch of split output. All the pieces of one feature
#: go into the same batch, so a batch can be larger.
STREAM_BATCH_SIZE = 65_536

#: Prefix of the cell index columns: ``cell_i_0`` and ``cell_j_0`` for the
#: first grid, and so on.
INDEX_PREFIX = "cell_"

_WKB_SCHEMA = pyarrow.schema(
    [
        pyarrow.field(
            "geometry",
            pyarrow.binary(),
            nullable=False,
            metadata={b"ARROW:extension:name": b"geoarrow.wkb"},
        )
    ]
)


def index_columns(index_prefix: str, grid_number: int) -> tuple[str, str]:
    """Names of the column and row index columns of the nth grid"""
    return f"{index_prefix}i_{grid_number}", f"{index_prefix}j_{grid_number}"


def arrow_reader(features, batch_size=STREAM_BATCH_SIZE):
    """Normalise an Arrow object or GeoDataFrame to a RecordBatchReader."""
    # imported here: geopandas is heavy, and only this branch needs it
    import geopandas

    if isinstance(features, geopandas.GeoDataFrame):
        table = pyarrow.table(features.to_arrow(geometry_encoding="WKB"))
        return pyarrow.RecordBatchReader.from_batches(
            table.schema,
            table.to_batches(max_chunksize=batch_size),
        )
    if isinstance(features, pyarrow.RecordBatchReader):
        return features
    if isinstance(features, pyarrow.RecordBatch):
        return pyarrow.RecordBatchReader.from_batches(features.schema, [features])
    if isinstance(features, pyarrow.Table):
        return pyarrow.RecordBatchReader.from_batches(
            features.schema, features.to_batches(max_chunksize=batch_size)
        )
    return pyarrow.RecordBatchReader.from_stream(features)


def _extension(field):
    """Extension name and serialized metadata, from a registered type or field metadata"""
    if isinstance(field.type, pyarrow.ExtensionType):
        return (
            field.type.extension_name.encode(),
            field.type.__arrow_ext_serialize__(),
        )
    metadata = field.metadata or {}
    return (
        metadata.get(b"ARROW:extension:name", b""),
        metadata.get(b"ARROW:extension:metadata"),
    )


def geometry_field(schema):
    """The single GeoArrow geometry field of a schema"""
    fields = []
    for field in schema:
        extension, _ = _extension(field)
        if extension.startswith((b"geoarrow.", b"ogc.")):
            fields.append(field)
    if len(fields) != 1:
        raise ValueError("Expected exactly one GeoArrow geometry column")
    return fields[0]


def _wkb_field(field):
    _, extension_metadata = _extension(field)
    metadata = {b"ARROW:extension:name": b"geoarrow.wkb"}
    if extension_metadata is not None:
        metadata[b"ARROW:extension:metadata"] = extension_metadata
    return pyarrow.field(
        field.name, pyarrow.binary(), nullable=False, metadata=metadata
    )


def _field_crs(field):
    """The CRS a GeoArrow field declares, or None"""
    _, extension_metadata = _extension(field)
    if not extension_metadata:
        return None
    crs = json.loads(extension_metadata).get("crs")
    return None if crs is None else pyproj.CRS.from_user_input(crs)


def _covering_columns(schema) -> set[str]:
    """Columns that GeoParquet ``geo`` metadata declares as a covering

    A covering, such as a ``bbox`` column, describes each feature's whole
    geometry, so it is wrong for every piece of it.
    """
    encoded = (schema.metadata or {}).get(b"geo")
    if not encoded:
        return set()
    columns = set()
    for column in json.loads(encoded).get("columns", {}).values():
        for paths in column.get("covering", {}).values():
            for path in paths.values():
                columns.add(path[0])
    return columns


def split_schema(schema, index_names):
    """Schema of a split stream

    The source's columns, less any covering columns, with the geometry as
    WKB, followed by ``split_id`` and the cell index columns of each grid.
    The source's GeoParquet ``geo`` metadata describes the features, not
    their pieces, so it is replaced by metadata describing the pieces, which
    declares no covering.
    """
    geometry = geometry_field(schema)
    replaced = {"split_id", *(name for names in index_names for name in names)}
    dropped = replaced | _covering_columns(schema)
    fields = [
        _wkb_field(field) if field.name == geometry.name else field
        for field in schema
        if field.name not in dropped
    ]
    fields.append(pyarrow.field("split_id", pyarrow.int64(), nullable=False))
    for names in index_names:
        fields.extend(
            pyarrow.field(name, pyarrow.int64(), nullable=False) for name in names
        )
    return _geoparquet_schema(pyarrow.schema(fields, metadata=schema.metadata))


def _storage(array):
    """An array's storage, if it has an extension type, as plain binary"""
    if isinstance(array, pyarrow.ChunkedArray):
        array = array.combine_chunks()
    if isinstance(array, pyarrow.ExtensionArray):
        array = array.storage
    return array


def _as_wkb(column, field):
    """A geometry column as a plain binary array of WKB"""
    extension, _ = _extension(field)
    column = _storage(column)
    if extension.endswith(b"wkb"):
        return column.cast(pyarrow.binary())
    # a native GeoArrow encoding: the extension's WKB split reads only WKB
    import geopandas

    table = pyarrow.Table.from_arrays([column], schema=pyarrow.schema([field]))
    geometries = geopandas.GeoDataFrame.from_arrow(table).geometry.values
    return pyarrow.array(shapely.to_wkb(geometries), pyarrow.binary())


class _Reprojector:
    """Reprojects WKB arrays between CRSs, keeping one transformer for each pair

    A stream reprojects between the same few CRS objects batch after batch,
    so whether two are equal, and the transformer between them, are worked
    out once for each pair.
    """

    def __init__(self):
        self._transformers = {}

    def __call__(self, wkb, source, target):
        if source is None or target is None or source is target:
            return wkb
        key = (id(source), id(target))
        if key not in self._transformers:
            self._transformers[key] = (
                None
                if source == target
                else pyproj.Transformer.from_crs(source, target, always_xy=True)
            )
        transformer = self._transformers[key]
        if transformer is None:
            return wkb

        def transform(xy):
            return numpy.column_stack(transformer.transform(xy[:, 0], xy[:, 1]))

        geometries = shapely.from_wkb(wkb.to_numpy(zero_copy_only=False))
        return pyarrow.array(
            shapely.to_wkb(shapely.transform(geometries, transform)), pyarrow.binary()
        )


def number_runs(feature, carry):
    """Number each piece among its feature's pieces, from zero

    A feature's pieces are contiguous, in order, but may run on from the
    previous batch: ``carry`` is the last feature of the previous batch and
    the number its next piece would take, and the same is returned for this
    batch.
    """
    count = len(feature)
    if count == 0:
        return numpy.empty(0, dtype=numpy.int64), carry
    starts = numpy.empty(count, dtype=bool)
    starts[0] = True
    numpy.not_equal(feature[1:], feature[:-1], out=starts[1:])
    positions = numpy.arange(count, dtype=numpy.int64)
    numbers = positions - numpy.maximum.accumulate(numpy.where(starts, positions, 0))
    last_feature, next_number = carry
    if feature[0] == last_feature:
        later_starts = numpy.flatnonzero(starts[1:])
        first_run = later_starts[0] + 1 if len(later_starts) else count
        numbers[:first_run] += next_number
    return numbers, (feature[-1], numbers[-1] + 1)


class _Splitter:
    """Cuts a WKB array along each grid in turn"""

    def __init__(self, grids, batch_size, bounded=False):
        self.grids = grids
        self.bounded = bounded
        self.grid_crs = [
            None if grid.crs is None else pyproj.CRS.from_user_input(grid.crs)
            for grid in grids
        ]
        self.batch_size = batch_size
        self.reproject = _Reprojector()

    def split(self, wkb, crs, level=0):
        """Yield batches of pieces of ``wkb``, which is in ``crs``

        Each batch is ``(geometry, crs, feature, split_id, cells)``: the
        pieces as WKB in ``crs``, the row of ``wkb`` each came from, its
        number among that row's pieces, and its cell on this grid and each
        later one, as a list of ``(i, j)`` arrays.
        """
        grid = self.grids[level]
        target = self.grid_crs[level]
        if crs is None or target is None:
            target = crs
        wkb = self.reproject(wkb, crs, target)
        stream = _split_geometries_core(
            pyarrow.Table.from_arrays([wkb], schema=_WKB_SCHEMA),
            nrows=grid.height,
            ncols=grid.width,
            transform=grid.transform,
            bounded=self.bounded,
            max_output_rows=self.batch_size,
        )
        for pieces in pyarrow.RecordBatchReader.from_stream(stream):
            geometry = _storage(pieces.column("geometry"))
            parent = pieces.column("parent").to_numpy()
            cell = (
                pieces.column("cell_i").to_numpy(),
                pieces.column("cell_j").to_numpy(),
            )
            if level + 1 == len(self.grids):
                yield (
                    geometry,
                    target,
                    parent,
                    pieces.column("split_id").to_numpy(),
                    [cell],
                )
                continue
            # Cut these pieces along the next grid. Its pieces come back in
            # order, so each feature's are still contiguous, but they can run
            # from one batch into the next.
            carry = (-1, 0)
            for later in self.split(geometry, target, level + 1):
                geometry_later, crs_later, parent_later, _, cells_later = later
                feature = parent[parent_later]
                split_id, carry = number_runs(feature, carry)
                yield (
                    geometry_later,
                    crs_later,
                    feature,
                    split_id,
                    [(cell[0][parent_later], cell[1][parent_later]), *cells_later],
                )


def split_stream(
    features,
    grids,
    *,
    index_prefix: str = INDEX_PREFIX,
    split_batch_size: int = STREAM_BATCH_SIZE,
    bounded: bool = False,
) -> pyarrow.RecordBatchReader:
    """Split a stream of features along every grid, lazily

    Each piece lies in a single cell of every grid. It keeps its feature's
    columns, with the geometry as WKB in the features' CRS, and gains
    ``split_id``, its number among its feature's pieces, and
    ``{index_prefix}i_{n}`` and ``{index_prefix}j_{n}``, its cell on the nth
    grid, or -1 for both outside that grid. Null geometries are dropped.

    With ``bounded=True``, lines are cut only within a grid: a part outside
    it is left whole, not cut at every gridline it would cross.
    """
    if split_batch_size <= 0:
        raise ValueError("split_batch_size must be positive")
    grids = list(grids)
    if not grids:
        raise ValueError("Expected at least one grid to split along")
    source = arrow_reader(features)
    field = geometry_field(source.schema)
    index_names = [index_columns(index_prefix, n) for n in range(len(grids))]
    output_schema = split_schema(source.schema, index_names)
    source_crs = _field_crs(field)
    splitter = _Splitter(grids, split_batch_size, bounded)

    def batches():
        for batch in source:
            column = batch.column(field.name)
            if column.null_count:
                batch = batch.filter(pyarrow.compute.is_valid(column))
            if batch.num_rows == 0:
                continue
            wkb = _as_wkb(batch.column(field.name), field)
            for geometry, crs, feature, split_id, cells in splitter.split(
                wkb, source_crs
            ):
                columns = {
                    field.name: splitter.reproject(geometry, crs, source_crs),
                    "split_id": split_id,
                }
                for names, cell in zip(index_names, cells):
                    columns.update(zip(names, cell))
                indices = pyarrow.array(feature)
                arrays = [
                    pyarrow.array(columns[out.name], type=out.type)
                    if out.name in columns
                    else batch.column(out.name).take(indices)
                    for out in output_schema
                ]
                yield pyarrow.RecordBatch.from_arrays(arrays, schema=output_schema)

    return pyarrow.RecordBatchReader.from_batches(output_schema, batches())
