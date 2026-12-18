"""Raster values as Arrow columns: one column per raster key

A raster with no dimensions other than its spatial ones gives a plain column
of values. A raster with others - bands, return periods, epochs - gives an
Arrow ``fixed_shape_tensor`` column, one tensor per piece, with the
dimension names in its type. The labels along each dimension are in the
field metadata, under :data:`COORDS_METADATA`, as JSON::

    {"dims": ["rp"], "coords": {"rp": {"dtype": "int64", "values": [10, 100]}}}

A scalar column has the same metadata, with any scalar coordinates, such as
the band a single band was selected from. The metadata also holds the
raster's nodata value, under ``"nodata"``, and marks the column as a value
column (see :func:`is_value`).

Tables, GeoDataFrames and vector files can't hold tensor columns usefully, so
:func:`flatten_tensors` flattens them into a column per element, named by
:func:`flat_names`.
"""

import datetime
import json
import re
from collections import Counter
from itertools import product

import numpy
import pandas
import pyarrow
import pyarrow.compute

#: Field metadata key of the labels along a value column's dimensions
COORDS_METADATA = b"snail:coords"


def flat_names(key: str, dims: tuple[str, ...], coords: dict) -> list[str]:
    """A name for each element of a raster's values, in C order

    ``{key}`` for a scalar, else ``{key}_{dim}_{value}`` for each dimension
    in turn: ``depth_band_2``, ``depth_rp_100_epoch_2050``. Integers are
    written as they are, floats in their shortest round-trip form, dates in
    ISO form (with the time only if it is not midnight), and strings with
    characters other than letters, digits, ``.``, ``_`` and ``-`` replaced
    by ``-``. Nothing parses these names back: the labels are in ``coords``.
    """
    labels = [[f"{dim}_{_format_label(v)}" for v in coords[dim]] for dim in dims]
    return ["_".join((key, *combination)) for combination in product(*labels)]


def _format_label(value) -> str:
    if isinstance(value, (numpy.datetime64, datetime.datetime, datetime.date)):
        timestamp = pandas.Timestamp(value)
        if timestamp == timestamp.normalize():
            return timestamp.date().isoformat()
        return timestamp.isoformat()
    if isinstance(value, (bool, numpy.bool_)):
        return str(bool(value))
    if isinstance(value, (int, numpy.integer)):
        return str(int(value))
    if isinstance(value, (float, numpy.floating)):
        value = float(value)
        return str(int(value)) if value.is_integer() else repr(value)
    return re.sub(r"[^A-Za-z0-9._-]", "-", str(value))


def _encode_labels(values) -> dict:
    values = numpy.asarray(values)
    if values.dtype.kind == "M":
        return {
            "dtype": str(values.dtype),
            "values": numpy.datetime_as_string(values).tolist(),
        }
    if values.dtype.kind == "T":
        return {"dtype": "str", "values": values.tolist()}
    if values.dtype.kind in "OUS":
        return {"dtype": "str", "values": values.astype(str).tolist()}
    return {"dtype": str(values.dtype), "values": values.tolist()}


def _decode_labels(encoded) -> numpy.ndarray:
    dtype = encoded["dtype"]
    if dtype.startswith("StringDType("):
        dtype = "str"
    return numpy.asarray(encoded["values"], dtype=dtype)


def value_field(
    key: str, dtype, dims=(), coords=None, nodata=None, attrs=None
) -> pyarrow.Field:
    """The Arrow field of a raster's values: scalar, or a tensor of its dims

    The field metadata marks it as a value column, with the labels along
    its dimensions, any scalar coordinates and the raster's nodata value.
    """
    coords = coords or {}
    value_type = pyarrow.from_numpy_dtype(numpy.dtype(dtype))
    if dims:
        shape = tuple(len(coords[dim]) for dim in dims)
        value_type = pyarrow.fixed_shape_tensor(value_type, shape, dim_names=list(dims))
    encoded = {
        "dims": list(dims),
        "coords": {dim: _encode_labels(v) for dim, v in coords.items()},
        "nodata": None if nodata is None else _json_number(nodata),
    }
    if attrs:
        encoded["attrs"] = _encode_attrs(attrs)
    metadata = {COORDS_METADATA: json.dumps(encoded).encode()}
    return pyarrow.field(key, value_type, nullable=True, metadata=metadata)


def _encode_attrs(attrs):
    """Keep raster attrs that can be stored as JSON, including NumPy values."""

    def convert(value):
        if isinstance(value, (numpy.ndarray, numpy.generic)):
            return value.tolist()
        raise TypeError(type(value).__name__)

    encoded = {}
    for name, value in attrs.items():
        try:
            encoded[name] = json.loads(
                json.dumps(value, default=convert, allow_nan=False)
            )
        except (TypeError, ValueError):
            continue
    return encoded


def field_attrs(field: pyarrow.Field) -> dict:
    """Get the source raster attributes recorded in value field metadata."""
    encoded = (field.metadata or {}).get(COORDS_METADATA)
    return json.loads(encoded).get("attrs", {}) if encoded else {}


def _json_number(value):
    value = numpy.asarray(value).item()
    if isinstance(value, float) and not numpy.isfinite(value):
        return str(value)  # "nan", "inf" or "-inf"
    return value


def is_value(field: pyarrow.Field) -> bool:
    """Whether a field holds a raster's values"""
    return COORDS_METADATA in (field.metadata or {})


def field_nodata(field: pyarrow.Field):
    """The nodata value recorded for a value column, or None"""
    encoded = (field.metadata or {}).get(COORDS_METADATA)
    nodata = json.loads(encoded).get("nodata") if encoded else None
    return float(nodata) if isinstance(nodata, str) else nodata


def field_coords(field: pyarrow.Field) -> tuple[tuple[str, ...], dict]:
    """The dimension names and labels of a value column, from its field

    Labels along a dimension are arrays; a scalar coordinate is a 0-d array.
    A tensor field without snail's metadata is labelled 0, 1, 2... along each
    of its dimensions.
    """
    encoded = (field.metadata or {}).get(COORDS_METADATA)
    if encoded:
        decoded = json.loads(encoded)
        coords = {dim: _decode_labels(v) for dim, v in decoded["coords"].items()}
        return tuple(decoded["dims"]), coords
    if isinstance(field.type, pyarrow.FixedShapeTensorType):
        dims = tuple(
            field.type.dim_names or [f"dim_{n}" for n in range(len(field.type.shape))]
        )
        return dims, {
            dim: numpy.arange(size) for dim, size in zip(dims, field.type.shape)
        }
    return (), {}


def value_array(values, field: pyarrow.Field) -> pyarrow.Array:
    """An Arrow array of masked values, shaped ``(n, *field shape)``"""
    if isinstance(field.type, pyarrow.FixedShapeTensorType):
        value_type = field.type.value_type
        size = int(numpy.prod(field.type.shape))
    else:
        value_type = field.type
        size = 1
    data = numpy.ma.getdata(values).reshape(-1)
    child = pyarrow.array(
        data.astype(value_type.to_pandas_dtype(), copy=False),
        mask=numpy.ma.getmaskarray(values).reshape(-1),
        type=value_type,
    )
    if size == 1 and not isinstance(field.type, pyarrow.FixedShapeTensorType):
        return child
    storage = pyarrow.FixedSizeListArray.from_arrays(child, size)
    return pyarrow.ExtensionArray.from_storage(field.type, storage)


def is_tensor(field: pyarrow.Field) -> bool:
    return isinstance(field.type, pyarrow.FixedShapeTensorType)


def flatten_tensors(source) -> pyarrow.RecordBatchReader:
    """Flatten each tensor column into a column per element, lazily

    The element columns are named by :func:`flat_names`, from the column
    name and the labels in its field metadata, and take its place.
    """
    if isinstance(source, pyarrow.Table):
        source = pyarrow.RecordBatchReader.from_batches(
            source.schema, source.to_batches()
        )
    plans = {}
    fields = []
    for field in source.schema:
        if not is_tensor(field):
            fields.append(field)
            continue
        dims, coords = field_coords(field)
        names = flat_names(field.name, dims, coords)
        plans[field.name] = len(names)
        fields.extend(
            pyarrow.field(name, field.type.value_type, nullable=True) for name in names
        )
    if not plans:
        return source
    duplicates = sorted(
        name
        for name, count in Counter(field.name for field in fields).items()
        if count > 1
    )
    if duplicates:
        raise ValueError(f"Flattened tensor columns have duplicate names: {duplicates}")
    schema = pyarrow.schema(fields, metadata=source.schema.metadata)

    def batches():
        for batch in source:
            arrays = []
            for field in batch.schema:
                column = batch.column(field.name)
                if field.name not in plans:
                    arrays.append(column)
                    continue
                size = plans[field.name]
                storage = column.storage if hasattr(column, "storage") else column
                values = storage.flatten()
                start = numpy.arange(batch.num_rows) * size
                arrays.extend(
                    values.take(pyarrow.array(start + element))
                    for element in range(size)
                )
            yield pyarrow.RecordBatch.from_arrays(arrays, schema=schema)

    return pyarrow.RecordBatchReader.from_batches(schema, batches())
