import json
import logging
import os
import queue
import shutil
import threading
import warnings
from contextlib import contextmanager
from os import PathLike
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

import geopandas
import numpy
import pandas
import pyarrow
import pyarrow.parquet
import pyogrio
import pyproj
import rasterio
import xarray
import zarr

from snail._deprecation import deprecated
from snail.grid import GridDefinition
from snail.tensors import (
    field_attrs,
    field_coords,
    field_nodata,
    flatten_tensors,
    is_tensor,
    is_value,
)

# Module-level logger
logger = logging.getLogger(__name__)

#: Rows in a batch of features read from an in-memory table, and the target
#: number of pieces in a batch of split output. All the pieces of one feature
#: go into the same batch, so a batch can be larger.
STREAM_BATCH_SIZE = 65_536

#: Prefix of the cell index columns: ``cell_i_0`` and ``cell_j_0`` for the
#: first grid, and so on.
INDEX_PREFIX = "cell_"

#: File extensions read and written as GeoParquet
PARQUET_SUFFIXES = (".parquet", ".geoparquet", ".gpq")


#: The first four bytes of a Parquet file: plain, or with an encrypted footer
_PARQUET_MAGIC = (b"PAR1", b"PARE")


def is_parquet(path, *, sniff: bool = False) -> bool:
    """Whether a path is GeoParquet

    By its extension, one of :data:`PARQUET_SUFFIXES`. With ``sniff=True``,
    a local file with any other extension, or none, is GeoParquet if it
    starts with Parquet's magic bytes. Files to be written, directories and
    remote paths go by their extension alone.
    """
    if Path(path).suffix.lower() in PARQUET_SUFFIXES:
        return True
    if not sniff:
        return False
    try:
        with open(path, "rb") as file:
            return file.read(4) in _PARQUET_MAGIC
    except OSError:
        # missing, a directory, a remote or GDAL virtual path: let GDAL try
        return False


def read_features(path, layer=None):
    if is_parquet(path, sniff=True):
        features = geopandas.read_parquet(path)
    else:
        if layer is not None:
            features = geopandas.read_file(path, layer=layer, engine="pyogrio")
        else:
            features = geopandas.read_file(path, engine="pyogrio")

    return features[~features.geometry.isna()]


# -- Arrow streams of features -------------------------------------------------


def index_columns(index_prefix: str, grid_number: int) -> tuple[str, str]:
    """Names of the column and row index columns of the nth grid"""
    return f"{index_prefix}i_{grid_number}", f"{index_prefix}j_{grid_number}"


def arrow_reader(features, batch_size=STREAM_BATCH_SIZE):
    """Normalise an Arrow object or GeoDataFrame to a RecordBatchReader."""
    if isinstance(features, geopandas.GeoDataFrame):
        table = pyarrow.table(features.to_arrow(geometry_encoding="WKB"))
        return pyarrow.RecordBatchReader.from_batches(
            table.schema,
            table.to_batches(max_chunksize=batch_size),
        )
    if isinstance(features, pyarrow.RecordBatchReader):
        reader = features
    elif isinstance(features, pyarrow.RecordBatch):
        reader = pyarrow.RecordBatchReader.from_batches(features.schema, [features])
    elif isinstance(features, pyarrow.Table):
        reader = pyarrow.RecordBatchReader.from_batches(
            features.schema, features.to_batches(max_chunksize=batch_size)
        )
    else:
        reader = pyarrow.RecordBatchReader.from_stream(features)
    return _geoparquet_reader(reader)


def geoarrow_extension(field):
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
        extension, _ = geoarrow_extension(field)
        if extension.startswith((b"geoarrow.", b"ogc.")):
            fields.append(field)
    if len(fields) != 1:
        raise ValueError("Expected exactly one GeoArrow geometry column")
    return fields[0]


def _geoparquet_reader(reader):
    """Expose the primary geometry of GeoParquet as a GeoArrow field."""
    encoded = (reader.schema.metadata or {}).get(b"geo")
    if encoded is None:
        return reader
    geo = json.loads(encoded)
    name = geo["primary_column"]
    index = reader.schema.get_field_index(name)
    field = reader.schema.field(name)
    column = geo["columns"][name]
    encoding = column["encoding"].lower()
    crs = column.get("crs", "OGC:CRS84")
    extension, existing = geoarrow_extension(field)
    extension_metadata = json.loads(existing or b"{}")
    target_extension = f"geoarrow.{encoding}".encode()
    registered = isinstance(field.type, pyarrow.ExtensionType)
    if (
        not registered
        and extension == target_extension
        and "crs" in extension_metadata
        and extension_metadata["crs"] == crs
    ):
        return reader

    # Strip any registered Arrow extension in favour of GeoParquet's
    # declaration, and otherwise keep the physical type and schema metadata.
    extension_metadata["crs"] = crs
    metadata = dict(field.metadata or {})
    metadata[b"ARROW:extension:name"] = target_extension
    metadata[b"ARROW:extension:metadata"] = json.dumps(extension_metadata).encode()
    field_type = field.type.storage_type if registered else field.type
    schema = reader.schema.set(
        index, field.with_type(field_type).with_metadata(metadata)
    )

    def batches():
        for batch in reader:
            columns = batch.columns
            if registered:
                columns[index] = columns[index].storage
            yield pyarrow.RecordBatch.from_arrays(columns, schema=schema)

    return pyarrow.RecordBatchReader.from_batches(schema, batches())


def geoparquet_schema(schema):
    """The schema, with GeoParquet ``geo`` metadata describing its geometry

    Written so that the stream can be written to a Parquet file as it is,
    and read back as GeoParquet.
    """
    geometry = geometry_field(schema)
    extension, extension_metadata = geoarrow_extension(geometry)
    encoding = (
        "WKB" if extension.endswith(b"wkb") else extension.decode().split(".")[-1]
    )
    crs = json.loads(extension_metadata or b"{}").get("crs")
    if crs is not None and not isinstance(crs, dict):
        crs = pyproj.CRS.from_user_input(crs).to_json_dict()
    column = {"encoding": encoding, "geometry_types": [], "crs": crs}
    geo = {
        "primary_column": geometry.name,
        "columns": {geometry.name: column},
        "version": "1.0.0" if encoding == "WKB" else "1.1.0",
        "creator": {"library": "snail"},
    }
    metadata = dict(schema.metadata or {})
    metadata[b"geo"] = json.dumps(geo).encode()
    return schema.with_metadata(metadata)


def arrow_crs(schema: pyarrow.Schema):
    """Read CRS JSON from a GeoArrow geometry field, if present."""
    _, encoded = geoarrow_extension(geometry_field(schema))
    if not encoded:
        return None
    return json.loads(encoded).get("crs")


@contextmanager
def open_feature_batches(path, layer=None, batch_size: int = STREAM_BATCH_SIZE):
    """Open a vector source as a bounded Arrow record-batch stream."""
    if batch_size <= 0:
        raise ValueError("batch_size must be positive")
    if is_parquet(path, sniff=True):
        with pyarrow.parquet.ParquetFile(path) as parquet:
            reader = pyarrow.RecordBatchReader.from_batches(
                parquet.schema_arrow,
                parquet.iter_batches(batch_size=batch_size),
            )
            yield _geoparquet_reader(reader)
        return

    with pyogrio.open_arrow(
        path, layer=layer, batch_size=batch_size, use_pyarrow=True
    ) as (_, reader):
        yield reader


def write_feature_batches(reader, path, layer=None):
    """Write an Arrow stream incrementally, as GeoParquet or through GDAL

    Tensor value columns are flattened into a column per element (see
    :func:`snail.tensors.flatten_tensors`), so that the file reads back
    into a GeoDataFrame as plain columns.
    """
    reader = (
        reader
        if isinstance(reader, pyarrow.RecordBatchReader)
        else pyarrow.RecordBatchReader.from_stream(reader)
    )
    reader = flatten_tensors(reader)
    if is_parquet(path):
        schema = geoparquet_schema(reader.schema)
        with pyarrow.parquet.ParquetWriter(path, schema) as writer:
            for batch in reader:
                writer.write_batch(
                    pyarrow.RecordBatch.from_arrays(batch.columns, schema=schema)
                )
        return

    geometry = geometry_field(reader.schema)
    crs = arrow_crs(reader.schema)
    crs_wkt = None if crs is None else pyproj.CRS.from_user_input(crs).to_wkt()
    pyogrio.write_arrow(
        reader,
        path,
        layer=layer,
        geometry_name=geometry.name,
        geometry_type="Unknown",
        crs=crs_wkt,
    )


def read_layer_names(path) -> list[str]:
    """List the layer names in a vector file"""
    return [name for name, _geometry_type in pyogrio.list_layers(path)]


def write_features(features: geopandas.GeoDataFrame, path, layer=None):
    """Write features to a vector file or GeoParquet, depending on file extension

    Paths ending ".parquet", ".geoparquet" or ".gpq" are written with
    `geopandas.GeoDataFrame.to_parquet`, anything else is passed to
    `geopandas.GeoDataFrame.to_file` (with `layer` if provided, for formats
    such as GeoPackage which support multiple layers).
    """
    if is_parquet(path):
        if layer is not None:
            raise ValueError(
                f"Cannot write layer {layer!r} to {path}: Parquet output does not support layers"
            )
        logger.info("Writing %s", path)
        if logger.getEffectiveLevel() == logging.WARNING:
            print("Writing", path)
        features.to_parquet(path)
    elif layer is not None:
        logger.info("Writing %s:%s", path, layer)
        if logger.getEffectiveLevel() == logging.WARNING:
            print("Writing", f"{path}:{layer}")
        features.to_file(path, layer=layer)
    else:
        logger.info("Writing %s", path)
        if logger.getEffectiveLevel() == logging.WARNING:
            print("Writing", path)
        features.to_file(path)


def write_grid_to_raster(
    array: numpy.ndarray,
    output_path,
    transform,
    crs,
    *,
    nodata=None,
    dtype=None,
    driver: str = "GTiff",
    compress: str = "lzw",
    **profile_kwargs,
):
    """Write a 2D NumPy array to a single-band raster using rasterio."""
    if array.ndim != 2:
        raise ValueError("Only 2D arrays can be written to raster output")

    height, width = array.shape
    target_dtype = numpy.dtype(dtype or array.dtype)
    profile = {
        "driver": driver,
        "height": height,
        "width": width,
        "count": 1,
        "dtype": target_dtype,
        "transform": transform,
        "crs": crs,
    }

    if nodata is not None:
        profile["nodata"] = nodata
    if compress:
        profile["compress"] = compress
    profile.update(profile_kwargs)

    with rasterio.open(output_path, "w", **profile) as dataset:
        dataset.write(array.astype(target_dtype, copy=False), 1)


#: Key, in the GeoParquet file metadata and the Zarr store's attributes, of
#: each file's record of the other
PAIRED_KEY = "snail:paired"
_pair_publish_lock = threading.Lock()


def write_split_dataset(
    pieces,
    path,
    zarr_path,
    *,
    id_column: str | None = None,
    coords=(),
    index_prefix: str = "cell_",
    chunk_size: int = 65_536,
) -> int:
    """Write overlay results as a GeoParquet file and a Zarr store, streaming

    The pieces' geometry and attributes go to the GeoParquet file, one row
    per piece. Each raster's values go to the Zarr store (format 3), as a
    variable with dimensions ``(split, *dims)``, written a batch at a time:
    an overlay of any size can be written in bounded memory. The two are
    row-aligned: the nth piece in the file is ``split = n`` in the store.

    Parameters
    ----------
    pieces
        An Arrow stream from :func:`snail.overlay <snail.operations.overlay>`,
        or an Arrow Table retaining the same value field metadata. It holds
        ``split_id``, the cell index columns and each raster's value column.
    path : str | pathlib.Path
        GeoParquet file to write
    zarr_path : str | pathlib.Path
        Zarr store to write, replacing any already there
    id_column : str, optional
        Column identifying each piece's feature. It labels ``split`` in the
        store, with ``split_id`` and the cell indices, so that values can be
        grouped by feature without reading the GeoParquet file. Without it,
        ``split`` is labelled by ``split_id`` and the cell indices alone.
    coords : sequence of str
        Other columns to label ``split`` with in the store, such as an
        asset type to select damage curves by. They stay in the file too.
    index_prefix : str
        Prefix of the cell index columns (default: ``"cell_"``)
    chunk_size : int
        Length of the store's chunks along ``split``. Chunks are whole along
        every other dimension.

    Returns
    -------
    int
        The number of pieces written

    Notes
    -----
    Integer and floating-point values keep their raster's data type.
    Missing floats are NaN. Missing integers use the raster's nodata value
    (or else the type's minimum, or maximum for unsigned types), recorded as
    ``_FillValue``, which xarray reads as NaN. Boolean values are encoded as int8 (0 for false, 1 for
    true and -1 for missing), so xarray can distinguish all three. A raster's
    JSON-compatible source raster attributes are attached to each variable.
    Scalar coordinates, such as the band a single band was selected from,
    are attributes of its variable. Rasters with a dimension of the same
    name must have the same labels along it.

    Each file records the other's path, relative to its own directory, the
    number of pieces and an identifier shared by the pair.
    Both outputs are written to temporary paths before replacing the destinations.

    The next batch is read from ``pieces`` in a thread while one is written,
    so that an overlay's reads continue while its results are written.
    """

    if isinstance(pieces, geopandas.GeoDataFrame):
        raise TypeError(
            "Expected an Arrow overlay stream or Table with raster value "
            "metadata. Pass Arrow features to snail.overlay for paired output: call features.to_arrow() before overlay."
        )
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    path, zarr_path = _paired_paths(path, zarr_path)
    reader = arrow_reader(pieces)
    schema = reader.schema
    values = [field for field in schema if is_value(field)]
    if not values:
        raise ValueError(
            "Expected raster value columns, as snail.overlay gives; to write "
            "split features alone, use write_feature_batches"
        )
    features = [field for field in schema if not is_value(field)]
    names = {field.name for field in features}
    cells = []
    while index_columns(index_prefix, len(cells) // 2)[0] in names:
        cells.extend(index_columns(index_prefix, len(cells) // 2))
    ids = [] if id_column is None else [id_column]
    labels = list(dict.fromkeys([*ids, "split_id", *cells, *coords]))
    missing = [name for name in labels if name not in names]
    if missing:
        raise ValueError(f"Expected feature columns {missing} to label pieces")

    # dimensions shared by several rasters must be labelled alike
    dimensions = {}
    for field in values:
        dims, field_labels = field_coords(field)
        for dim in dims:
            known = dimensions.setdefault(dim, field_labels[dim])
            if not numpy.array_equal(known, field_labels[dim]):
                raise ValueError(
                    f"Rasters have different labels along dimension {dim!r}: "
                    f"{known.tolist()} and {field_labels[dim].tolist()}"
                )
        if dims and "split" in dims:
            raise ValueError(f"Raster {field.name!r} has a dimension named 'split'")

    zarr_names = [*dimensions, *labels, *(field.name for field in values)]
    if len(set(zarr_names)) != len(zarr_names):
        raise ValueError(
            "Raster, dimension and coordinate names in Zarr must be unique"
        )
    feature_schema = geoparquet_schema(
        pyarrow.schema(features, metadata=schema.metadata)
    )
    pair_id = uuid4().hex
    parquet_metadata = {"zarr": _relative(zarr_path, path.parent), "pair_id": pair_id}
    zarr_metadata = {
        "geoparquet": _relative(path, zarr_path.parent),
        "pair_id": pair_id,
    }
    zarr_path.parent.mkdir(parents=True, exist_ok=True)
    with (
        TemporaryDirectory(prefix=".snail-", dir=path.parent) as parquet_stage,
        TemporaryDirectory(prefix=".snail-", dir=zarr_path.parent) as zarr_stage,
    ):
        staged_path = Path(parquet_stage) / "pieces.parquet"
        staged_zarr = Path(zarr_stage) / "values.zarr"
        rows = _write_split_dataset(
            reader,
            staged_path,
            staged_zarr,
            feature_schema,
            values,
            labels,
            dimensions,
            chunk_size,
            parquet_metadata,
            zarr_metadata,
        )
        _publish_pair(((staged_path, path), (staged_zarr, zarr_path)))
    return rows


def _write_split_dataset(
    reader,
    path,
    zarr_path,
    feature_schema,
    values,
    labels,
    dimensions,
    chunk_size,
    parquet_metadata,
    zarr_metadata,
):
    group = zarr.open_group(zarr_path, mode="w", zarr_format=3)
    for dim, dim_labels in dimensions.items():
        _write_labels(group, dim, dim_labels)

    label_arrays = {}
    for name in labels:
        dtype = _numpy_dtype(feature_schema.field(name).type)
        label_arrays[name] = group.create_array(
            name,
            shape=(0,),
            chunks=(chunk_size,),
            dtype=dtype,
            dimension_names=["split"],
        )

    value_arrays = {}
    for field in values:
        dims, field_labels = field_coords(field)
        if is_tensor(field):
            dtype = numpy.dtype(field.type.value_type.to_pandas_dtype())
            shape = tuple(field.type.shape)
        else:
            dtype = numpy.dtype(field.type.to_pandas_dtype())
            shape = ()
        attrs = field_attrs(field)
        # The paired writer owns coordinate links and missing-value encoding.
        for reserved in (
            "coordinates",
            "_FillValue",
            "missing_value",
            "_ARRAY_DIMENSIONS",
        ):
            attrs.pop(reserved, None)
        attrs["coordinates"] = " ".join(labels)
        if dtype.kind == "f":
            fill = numpy.nan
        elif dtype.kind == "b":
            dtype = numpy.dtype("int8")
            fill = -1
            attrs["_FillValue"] = fill
        else:
            fill = field_nodata(field)
            if fill is None:
                info = numpy.iinfo(dtype)
                fill = info.max if dtype.kind == "u" else info.min
            fill = dtype.type(fill).item()
            attrs["_FillValue"] = fill
        for dim, label in field_labels.items():
            if dim not in dims:
                attrs[dim] = _json_label(label)
        array = group.create_array(
            field.name,
            shape=(0, *shape),
            chunks=(chunk_size, *shape),
            dtype=dtype,
            fill_value=fill,
            dimension_names=["split", *dims],
        )
        array.attrs.update(attrs)
        value_arrays[field.name] = (array, fill)

    rows = 0
    # read the next batch, overlaying it, while this one is written
    with (
        _read_ahead(reader) as batches,
        pyarrow.parquet.ParquetWriter(path, feature_schema) as writer,
    ):
        for batch in batches:
            count = batch.num_rows
            if count == 0:
                continue
            writer.write_batch(
                pyarrow.RecordBatch.from_arrays(
                    [batch.column(field.name) for field in feature_schema],
                    schema=feature_schema,
                )
            )
            region = slice(rows, rows + count)
            for name, array in label_arrays.items():
                column = batch.column(name)
                if column.null_count:
                    raise ValueError(f"Column {name!r} has missing values")
                array.resize((rows + count,))
                array[region] = column.to_numpy(zero_copy_only=False)
            for name, (array, fill) in value_arrays.items():
                column = batch.column(name)
                flat = (
                    column.storage.flatten()
                    if isinstance(column.type, pyarrow.FixedShapeTensorType)
                    else column
                )
                if pyarrow.types.is_boolean(flat.type):
                    flat = flat.cast(pyarrow.int8())
                data = flat.fill_null(pyarrow.scalar(fill, flat.type)).to_numpy(
                    zero_copy_only=False
                )
                array.resize((rows + count, *array.shape[1:]))
                array[region] = data.reshape(count, *array.shape[1:])
            rows += count
        writer.add_key_value_metadata(
            {PAIRED_KEY: json.dumps(dict(parquet_metadata, rows=rows))}
        )
    group.attrs[PAIRED_KEY] = dict(zarr_metadata, rows=rows)
    with warnings.catch_warnings():
        # zarr warns that consolidated metadata is not yet in the Zarr 3
        # spec; xarray reads it, and warns if it is missing
        warnings.simplefilter("ignore", category=UserWarning)
        zarr.consolidate_metadata(zarr_path)
    return rows


def _paired_paths(path, zarr_path):
    path, zarr_path = Path(path).resolve(), Path(zarr_path).resolve()
    if path == zarr_path or path in zarr_path.parents or zarr_path in path.parents:
        raise ValueError(
            "GeoParquet and Zarr destinations must be distinct and separate"
        )
    if path.exists() and not path.is_file():
        raise ValueError(f"Expected a file destination for GeoParquet: {path}")
    if zarr_path.exists() and not zarr_path.is_dir():
        raise ValueError(f"Expected a directory destination for Zarr: {zarr_path}")
    return path, zarr_path


def _publish_pair(outputs):
    """Replace both destinations, restoring the previous outputs if a rename fails."""
    with _pair_publish_lock:
        backups = []
        published = []
        try:
            for staged, destination in outputs:
                if destination.exists():
                    # Outside staging so a failed rollback leaves recoverable data.
                    backup = destination.parent / f".snail-backup-{uuid4().hex}"
                    os.replace(destination, backup)
                    backups.append((backup, destination))
            for staged, destination in outputs:
                os.replace(staged, destination)
                published.append((destination, staged))
        except BaseException as error:
            for destination, staged in reversed(published):
                try:
                    os.replace(destination, staged)
                except OSError as rollback_error:
                    error.add_note(
                        f"Could not remove new output {destination}: {rollback_error}"
                    )
            for backup, destination in reversed(backups):
                try:
                    os.replace(backup, destination)
                except OSError as rollback_error:
                    error.add_note(
                        f"Could not restore {destination} from {backup}: {rollback_error}"
                    )
            raise
        for backup, _ in backups:
            try:
                if backup.is_dir():
                    shutil.rmtree(backup)
                else:
                    backup.unlink()
            except OSError:
                logger.warning("Could not remove paired output backup %s", backup)


def read_split_dataset(path, zarr_path=None):
    """Read a GeoParquet file and Zarr store written by write_split_dataset

    Returns the pieces, as a GeoDataFrame, and their values, as a lazily
    loaded :class:`xarray.Dataset`, row-aligned along ``split``. The store
    is found from the file's record of it, unless ``zarr_path`` is given.
    Raises a ValueError for mismatched pair identifiers or row counts.
    """
    path = Path(path).resolve()
    metadata = pyarrow.parquet.read_metadata(path)
    encoded = (metadata.metadata or {}).get(PAIRED_KEY.encode())
    if encoded is None:
        raise ValueError(f"{path} was not written with a paired Zarr store")
    paired = json.loads(encoded)
    expected_store = path.parent / paired["zarr"]
    zarr_path = (expected_store if zarr_path is None else Path(zarr_path)).resolve()
    dataset = xarray.open_zarr(zarr_path)
    try:
        recorded = dataset.attrs.get(PAIRED_KEY, {})
        partner = zarr_path.parent / recorded.get("geoparquet", "")
        pair_id = paired.get("pair_id")
        if (
            not partner.exists()
            or not partner.samefile(path)
            or pair_id != recorded.get("pair_id")
            or (
                pair_id is None
                and (
                    not expected_store.exists()
                    or not expected_store.samefile(zarr_path)
                )
            )
        ):
            raise ValueError(f"{zarr_path} was not written with {path}")
        rows = dataset.sizes.get("split")
        counts = {metadata.num_rows, paired["rows"], recorded.get("rows"), rows}
        if len(counts) != 1:
            raise ValueError(
                f"{path} and {zarr_path} hold different numbers of pieces: "
                f"{metadata.num_rows} and {rows}"
            )
        return geopandas.read_parquet(path), dataset
    except BaseException:
        dataset.close()
        raise


@contextmanager
def _read_ahead(reader, depth: int = 1):
    """Iterate over a reader's batches, reading ahead in a thread

    Up to ``depth`` batches wait, read, while the caller works on the last
    one. An error reading is raised in the caller. On leaving the context,
    the thread finishes the batch it is reading, if any, and stops.
    """
    ready = queue.Queue(maxsize=depth)
    stop = threading.Event()
    finished = object()

    def put(item) -> bool:
        while not stop.is_set():
            try:
                ready.put(item, timeout=0.1)
                return True
            except queue.Full:
                pass
        return False

    def read():
        try:
            for batch in reader:
                if not put(batch):
                    return
        # anything escaping would leave the caller waiting: raise it there
        except BaseException as error:  # noqa: BLE001
            put(error)
        else:
            put(finished)

    def batches():
        while (item := ready.get()) is not finished:
            if isinstance(item, BaseException):
                raise item
            yield item

    thread = threading.Thread(target=read, name="snail-read-ahead", daemon=True)
    thread.start()
    try:
        yield batches()
    finally:
        stop.set()
        thread.join()


def _relative(target: Path, start: Path) -> str:
    return Path(os.path.relpath(target.resolve(), start.resolve())).as_posix()


def _numpy_dtype(arrow_type) -> numpy.dtype | type:
    if pyarrow.types.is_string(arrow_type) or pyarrow.types.is_large_string(arrow_type):
        return str
    if pyarrow.types.is_dictionary(arrow_type):
        return _numpy_dtype(arrow_type.value_type)
    return numpy.dtype(arrow_type.to_pandas_dtype())


def _json_label(label):
    label = numpy.asarray(label)
    if label.dtype.kind == "M":
        return str(numpy.datetime_as_string(label))
    return label.item()


def _write_labels(group, dim, labels):
    """A dimension coordinate, with CF units for datetimes"""
    labels = numpy.asarray(labels)
    attrs = {}
    if labels.dtype.kind == "M":
        labels = labels.astype("datetime64[ns]").astype("int64")
        attrs = {
            "units": "nanoseconds since 1970-01-01",
            "calendar": "proleptic_gregorian",
        }
    elif labels.dtype.kind in "OU":
        labels = labels.astype(str)
    array = group.create_array(
        dim,
        shape=labels.shape,
        chunks=labels.shape,
        dtype=str if labels.dtype.kind == "U" else labels.dtype,
        dimension_names=[dim],
    )
    array[:] = labels
    array.attrs.update(attrs)


# -- Deprecated in 0.7 -------------------------------------------------------
#
# 0.6's helpers for reading a raster a band at a time, kept for one release.
# snail.overlay and snail.sampling.RasterSampler read rasters of any number of
# bands or dimensions, and GridDefinition.from_raster or .from_xarray gives a
# raster's grid.


def band_column_name(key: str, band_number: int, number_of_bands: int) -> str:
    """Deprecated: :func:`snail.tensors.flat_names` names value columns"""
    deprecated("snail.io.band_column_name", "snail.tensors.flat_names")
    return _band_column_name(key, band_number, number_of_bands)


def read_raster_band_data(source, band_number: int = 1):
    """Deprecated: use :func:`snail.sampling.sample_cells`, or rasterio or xarray

    Reads a single band from a raster path, open rasterio dataset or
    DataArray.
    """
    deprecated("snail.io.read_raster_band_data", "snail.sampling.sample_cells")
    return _read_raster_band_data(source, band_number)


def read_raster_metadata(source):
    """Deprecated: use :meth:`GridDefinition.from_raster` or ``.from_xarray``

    The grid and band numbers of a raster path, open rasterio dataset or
    DataArray.
    """
    deprecated("snail.io.read_raster_metadata", "GridDefinition.from_raster")
    return _read_raster_metadata(source)


def extend_rasters_metadata(rasters):
    """Deprecated: :func:`snail.overlay <snail.operations.overlay>` reads the grid and bands of rasters

    Adds "grid_id" and "bands" columns to a rasters table, and returns it
    with the list of distinct grids.
    """
    deprecated("snail.io.extend_rasters_metadata", "snail.overlay")
    return _extend_rasters_metadata(rasters)


def read_rasters(rasters, lazy: bool = False):
    """Deprecated: use :func:`snail.overlay <snail.operations.overlay>` or :class:`snail.sampling.RasterSampler`

    Yields ``(raster, band_number, data)`` for each band of each raster in
    a table with "path" and "bands" columns.
    """
    deprecated("snail.io.read_rasters", "snail.sampling.RasterSampler")
    for raster in rasters.itertuples():
        source = (
            xarray.open_dataarray(raster.path, engine="rasterio", chunks="auto")
            if lazy
            else raster.path
        )
        try:
            for band_number in raster.bands:
                yield raster, band_number, _read_raster_band_data(source, band_number)
        finally:
            if lazy:
                source.close()


def _band_column_name(key: str, band_number: int, number_of_bands: int) -> str:
    """Name the output column for a raster band.

    Single-band rasters attribute values in a column named by `key`,
    multi-band rasters in a column per band, named "{key}_band_{band_number}".
    """
    if number_of_bands == 1:
        return key
    return f"{key}_band_{band_number}"


def _is_rasterio_dataset(value) -> bool:
    """True for an open rasterio dataset (duck-typed, covers the reader classes)"""
    return isinstance(value, rasterio.DatasetReader) or (
        hasattr(value, "read") and hasattr(value, "transform") and hasattr(value, "crs")
    )


@contextmanager
def _open_raster(raster):
    """Yield a rasterio dataset from either a path or an open dataset"""
    if _is_rasterio_dataset(raster):
        # already open - pass through, the caller owns closing it
        yield raster
    else:
        with rasterio.open(raster) as dataset:
            yield dataset


def _read_raster_band_data(
    source: str | PathLike | xarray.DataArray,
    band_number: int = 1,
) -> numpy.ndarray | xarray.DataArray:
    """Read a single band from a raster path, open rasterio dataset or DataArray"""
    if band_number < 1:
        raise ValueError(f"band_number must be >= 1, got {band_number}")
    if isinstance(source, xarray.DataArray):
        return _select_dataarray_band(source, band_number)

    if _is_rasterio_dataset(source):
        return source.read(band_number)

    if isinstance(source, (str, PathLike)):
        with rasterio.open(source) as dataset:
            return dataset.read(band_number)

    raise TypeError(
        "Unsupported raster source; expected a path-like object, "
        "an open rasterio dataset or an xarray.DataArray."
    )


def _extend_rasters_metadata(
    rasters: pandas.DataFrame,
) -> tuple[pandas.DataFrame, list[GridDefinition]]:
    grids = []
    grid_ids = []
    raster_bands = []

    for raster in rasters.itertuples():
        logger.info("Reading metadata from raster %s", raster.path)
        grid, bands = _read_raster_metadata(raster.path)

        # add transform to list if not present
        if grid not in grids:
            grids.append(grid)

        # record raster/transform details
        grid_id = grids.index(grid)
        grid_ids.append(grid_id)
        raster_bands.append(bands)

    rasters["grid_id"] = grid_ids
    if "bands" in rasters.columns:
        # fill any missing values with all the bands discovered in the raster
        rasters["bands"] = [
            discovered if given is None else given
            for given, discovered in zip(rasters.bands, raster_bands)
        ]
    else:
        rasters["bands"] = raster_bands

    return rasters, grids


def _read_raster_metadata(
    source: str | PathLike | xarray.DataArray,
) -> tuple[GridDefinition, tuple[int]]:
    """Read grid definition and band indexes from a raster path, an open
    rasterio dataset or an xarray DataArray"""
    if isinstance(source, xarray.DataArray):
        return _read_dataarray_metadata(source)

    with _open_raster(source) as dataset:
        bands = dataset.indexes
        grid = GridDefinition.from_rasterio(dataset)
    return grid, bands


def _get_spatial_dims(data_array: xarray.DataArray) -> tuple[str, str]:
    x_dim = data_array.rio.x_dim
    y_dim = data_array.rio.y_dim
    if not x_dim or not y_dim:
        raise ValueError("DataArray lacks named spatial dimensions for x/y.")
    return y_dim, x_dim


def _select_dataarray_band(
    data_array: xarray.DataArray, band_number: int
) -> xarray.DataArray:
    if band_number < 1:
        raise ValueError(f"band_number must be >= 1, got {band_number}")
    spatial_dims = set(_get_spatial_dims(data_array))
    non_spatial_dims = [dim for dim in data_array.dims if dim not in spatial_dims]

    if not non_spatial_dims:
        if band_number != 1:
            raise ValueError("Single-band DataArray only supports band_number=1.")
        return data_array

    if len(non_spatial_dims) > 1:
        raise ValueError(
            "DataArray has multiple non-spatial dimensions; select a single "
            "band or reduce the array before calling read_raster_band_data."
        )

    band_dim = non_spatial_dims[0]
    coord = data_array.coords.get(band_dim)
    try:
        if coord is not None and band_number in coord.values:
            selected = data_array.sel({band_dim: band_number})
        else:
            selected = data_array.isel({band_dim: band_number - 1})
    except (IndexError, KeyError) as exc:
        raise ValueError(
            f"Band index {band_number} is out of range for dimension {band_dim}."
        ) from exc

    return selected.squeeze(drop=True)


def _read_dataarray_metadata(
    data_array: xarray.DataArray,
) -> tuple[GridDefinition, tuple[int]]:
    spatial_dims = set(_get_spatial_dims(data_array))
    non_spatial_dims = [dim for dim in data_array.dims if dim not in spatial_dims]

    grid = GridDefinition.from_xarray(data_array)

    if not non_spatial_dims:
        band_numbers: tuple[int, ...] = (1,)
    elif len(non_spatial_dims) == 1:
        band_dim = non_spatial_dims[0]
        band_size = data_array.sizes[band_dim]
        if band_size < 1:
            raise ValueError(
                f"DataArray dimension '{band_dim}' has no elements to treat as bands."
            )
        band_numbers = tuple(range(1, band_size + 1))
    else:
        raise ValueError(
            "DataArray has multiple non-spatial dimensions; provide a single "
            "band DataArray when reading metadata."
        )

    return grid, band_numbers
