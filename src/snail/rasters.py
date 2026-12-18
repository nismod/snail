"""The rasters to read: a table of each raster, its key and its bands

:func:`snail.overlay <snail.operations.overlay>` and
:class:`snail.sampling.RasterSampler` take rasters in several forms.

:func:`normalise_rasters` turns any of them into one table, with a row per
raster.
"""

import os
from collections.abc import Mapping
from pathlib import Path

import dask.array
import numpy
import pandas
import xarray


def normalise_rasters(rasters, bands=None) -> pandas.DataFrame:
    """A table of rasters, from a raster or any collection of them

    Parameters
    ----------
    rasters
        A raster (a path, an open rasterio dataset, a DataArray, or a numpy
        or dask array), or several: a list, a dict of ``{key: raster}``, an
        xarray Dataset (keyed by variable name), or a DataFrame with a
        ``path`` column of rasters and optional ``key`` and ``bands``
        columns.
    bands : optional
        Bands to read from each raster that doesn't select its own, in a
        ``bands`` column (see :func:`parse_bands`)

    Returns
    -------
    pandas.DataFrame
        A row per raster, with ``path``, a unique ``key``, and ``bands``
        (None for all bands) if any bands are selected.
    """
    if isinstance(rasters, xarray.Dataset):
        rasters = {name: _variable(rasters, name) for name in rasters.data_vars}
    if isinstance(rasters, Mapping):
        df = pandas.DataFrame(
            {"path": object_column(list(rasters.values())), "key": list(rasters)}
        )
    elif isinstance(rasters, pandas.DataFrame):
        df = rasters.copy()
        if "path" not in df.columns:
            raise ValueError("Expected rasters DataFrame to have a 'path' column")
    elif isinstance(
        rasters,
        (str, os.PathLike, xarray.DataArray, numpy.ndarray, dask.array.Array),
    ) or hasattr(rasters, "read"):
        df = pandas.DataFrame({"path": object_column([rasters])})
    else:
        df = pandas.DataFrame({"path": object_column(list(rasters))})

    if "key" not in df.columns:
        colnames = sorted(set(df.columns) - {"path", "bands"})
        df["key"] = [_format_key(row, colnames) for _, row in df.iterrows()]
    duplicated = df["key"][df["key"].duplicated()].unique()
    if len(duplicated):
        raise ValueError(
            f"Raster keys must be unique; repeated: {list(duplicated)}. "
            "Supply explicit, unique keys in a mapping or a 'key' column."
        )

    if "bands" in df.columns:
        df["bands"] = object_column([parse_bands(own) for own in df["bands"]])
    if bands is not None:
        bands = parse_bands(bands)
        given = df["bands"] if "bands" in df.columns else [None] * len(df)
        df["bands"] = object_column([bands if own is None else own for own in given])
    return df


def _variable(dataset: xarray.Dataset, name) -> xarray.DataArray:
    """A Dataset's variable, with any GeoZarr attributes of the Dataset"""
    variable = dataset[name]
    geozarr = {
        key: value
        for key, value in dataset.attrs.items()
        if key.startswith(("spatial:", "proj:")) and key not in variable.attrs
    }
    return variable.assign_attrs(geozarr) if geozarr else variable


def raster_key(raster) -> str:
    """Default key for a raster path or open dataset: its file name stem"""
    name = getattr(raster, "name", None)
    if name is None:
        if isinstance(raster, (str, Path)):
            name = raster
        else:
            return "raster"
    stem = Path(str(name)).stem
    return stem or "raster"


def _format_key(row, colnames):
    if colnames:
        # stitch together from metadata columns
        return "|".join(f"{c}:{row.loc[c]}" for c in colnames)
    # fall back to path as key
    return raster_key(row.loc["path"])


def object_column(values) -> numpy.ndarray:
    """An object array of the values, which may themselves be arrays

    Left to itself, pandas or numpy would read an array raster in a list as
    more rows or columns.
    """
    column = numpy.empty(len(values), dtype=object)
    for position, value in enumerate(values):
        column[position] = value
    return column


def parse_bands(value) -> tuple | None:
    """Parse a single label, a sequence of labels, or comma-separated text

    A list or tuple preserves its labels, including strings such as "01".
    Text such as "1,2,3" is parsed as integer labels, while non-numeric
    tokens such as "red" are kept as strings. Missing inputs mean all bands.
    """
    if value is None or value is pandas.NA:
        return None
    if isinstance(value, (list, tuple)):
        return tuple(value)
    if isinstance(value, (float, numpy.floating)) and pandas.isna(value):
        return None
    if isinstance(value, str):
        if not value.strip():
            return None
        labels = []
        for token in value.split(","):
            token = token.strip()
            try:
                label = int(token)
            except ValueError:
                label = token
            labels.append(label)
        return tuple(labels)
    return (value,)
