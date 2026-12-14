"""Split vector features along raster grids, and attribute raster values

:func:`split` cuts features along one or more grids. :func:`overlay` cuts them
along the grid of every raster, and attributes every raster's values to the
pieces. Both work a batch at a time: :mod:`snail.splitting` cuts, and
:mod:`snail.sampling` reads the rasters.

Given a GeoDataFrame, the functions return one.

Given an Arrow stream (a ``RecordBatchReader``, a Table or anything with
``__arrow_c_stream__``) or a path to a vector file, they return a
``RecordBatchReader``, which splits and reads as its batches are read, so a
layer of any size can be processed in bounded memory.
"""

import logging
import os
from collections.abc import Mapping
from concurrent.futures import ThreadPoolExecutor

import geopandas
import numpy
import pandas
import pyarrow
import xarray

from snail._deprecation import deprecated
from snail.intersection import GridDefinition
from snail.io import (
    INDEX_PREFIX,
    STREAM_BATCH_SIZE,
    index_columns,
    open_feature_batches,
)
from snail.io import arrow_reader as _arrow_reader
from snail.sampling import (
    RasterSampler,
    _Described,
    default_threads,
    describe_rasters,
    normalise_rasters,
    object_column,
    parse_bands,
    raster_key,
)
from snail.splitting import split_stream
from snail.tensors import flatten_tensors, value_array, value_field

# Module-level logger
logger = logging.getLogger(__name__)

#: Column carrying each piece's feature row, so that pieces of a
#: GeoDataFrame's features can be given their feature's index label
_ROW = "__snail_row__"


def split(
    features,
    grid: GridDefinition | list[GridDefinition],
    *,
    bounded: bool = False,
    index_prefix: str = INDEX_PREFIX,
    batch_size: int = STREAM_BATCH_SIZE,
):
    """Split features along one or more grids

    Each piece lies within one cell of every grid. Features are reprojected
    to a grid's CRS to be split, if the two differ, and the pieces are in
    the features' CRS. If either has no CRS, they are taken to share one.

    Parameters
    ----------
    features : geopandas.GeoDataFrame | Arrow stream | path
        Features of any geometry type: points, lines, polygons, multi-part
        geometries (split part by part) or a mix. An Arrow stream needs one
        GeoArrow geometry column; a path is read with
        :func:`snail.io.open_feature_batches`.
    grid : GridDefinition | list of GridDefinition
        Grid, or grids, to split along
    bounded : bool
        If True, lines are cut only within a grid's extent; a part outside
        it is left whole. Points and polygons are not affected.
    index_prefix : str
        Prefix of the cell index columns (default: "cell_")
    batch_size : int
        Rows per batch read from a GeoDataFrame, Table or file, and the
        target number of pieces per output batch

    Returns
    -------
    geopandas.GeoDataFrame | pyarrow.RecordBatchReader
        A GeoDataFrame for a GeoDataFrame, else a lazy stream. Each piece
        keeps its feature's columns (and, in a GeoDataFrame, its index
        label), and gains a "split_id" column numbering its feature's pieces
        from zero, and its cell on the nth grid in columns "cell_i_{n}" and
        "cell_j_{n}" (-1 outside the grid).
    """
    grids = [grid] if isinstance(grid, GridDefinition) else list(grid)

    def stage(source):
        return split_stream(
            source,
            grids,
            index_prefix=index_prefix,
            split_batch_size=batch_size,
            bounded=bounded,
        )

    return _apply(features, stage, batch_size)


def overlay(
    features,
    rasters,
    *,
    bands=None,
    threads: int | None = None,
    max_raster_memory_mb: float = 256,
    nodata: str = "null",
    index_prefix: str = INDEX_PREFIX,
    batch_size: int = STREAM_BATCH_SIZE,
):
    """Split features along the grids of rasters, and attribute their values

    Every feature is split along the grid of every raster (along each
    distinct grid once), and every piece is attributed every raster's values
    in the cell it lies in.

    Parameters
    ----------
    features : geopandas.GeoDataFrame | Arrow stream | path
        Features of any geometry type, as for :func:`split`
    rasters
        A raster, or several. A raster is a file path or URL, an open
        rasterio dataset, an xarray DataArray (in memory, or lazily loaded,
        with or without dask), or a numpy or dask array (sampled, but with no
        grid to split along). Give several as:

        - a list, keyed by file name stem (or DataArray name);
        - a dict of ``{key: raster}``;
        - an xarray Dataset, keyed by variable name;
        - a DataFrame with a ``path`` column of rasters, and optional
          ``key`` and ``bands`` columns.
    bands : optional
        Labels along the ``band`` dimension to read: band numbers for a
        raster file, as a list or as text such as ``"1,2"``. Applies to
        every raster that doesn't select its own, in a ``bands`` column
        (default: all bands).
    threads : int, optional
        Threads reading raster windows (default:
        :func:`snail.sampling.default_threads`)
    max_raster_memory_mb : float
        Total size, in MiB, of the raster read buffers held at once, across
        all threads. The GDAL block cache is separate, and limited to
        :data:`snail.sampling.GDAL_CACHE_MB` unless ``GDAL_CACHEMAX`` is set.
    nodata : {"null", "keep"}
        Whether cells holding a raster's nodata value (or NaN, in a
        DataArray) are attributed as null, the default, or as the value read
    index_prefix : str
        Prefix of the cell index columns (default: "cell_")
    batch_size : int
        Rows per batch read from a GeoDataFrame, Table or file, and the
        target number of pieces per output batch

    Returns
    -------
    geopandas.GeoDataFrame | pyarrow.RecordBatchReader
        Pieces, as from :func:`split`, with the cell indices of each distinct
        grid in order of first appearance, and the values of each raster.

        In a stream, each raster's values are one column, named by its key:
        a plain column for a raster with no dimensions other than its
        spatial ones (or a single band selected), else a
        ``fixed_shape_tensor`` column, whose field metadata holds the labels
        along each dimension (see :mod:`snail.tensors`).

        In a GeoDataFrame, a tensor column is flattened into a column for
        each element, named ``{key}_{dim}_{label}``: ``depth_band_2``, or
        ``depth_rp_100_epoch_2050`` (see :func:`snail.tensors.flat_names`).

        Pieces outside a raster, and cells holding nodata, are null (NaN in
        a GeoDataFrame).
    """
    if max_raster_memory_mb <= 0:
        raise ValueError("max_raster_memory_mb must be positive")
    threads = default_threads() if threads is None else threads

    # one sampler per distinct grid, numbered in order of first appearance
    by_grid = {}
    for source in describe_rasters(_raster_table(rasters, bands)):
        if source.grid is None:
            raise ValueError(
                f"Raster {source.key!r} has no grid to split along: give it a "
                "transform, as x and y coordinates or GeoZarr spatial: "
                "attributes, and a CRS"
            )
        by_grid.setdefault(source.grid, _Described()).append(source)
    samplers = {
        index_columns(index_prefix, grid_number): RasterSampler(
            sources,
            threads=threads,
            max_raster_memory_mb=max_raster_memory_mb,
            nodata=nodata,
        )
        for grid_number, sources in enumerate(by_grid.values())
    }

    def stage(source):
        splits = split_stream(
            source,
            by_grid.keys(),
            index_prefix=index_prefix,
            split_batch_size=batch_size,
        )
        return _sample_stage(splits, samplers, threads=threads)

    return _apply(features, stage, batch_size)


def _apply(features, stage, batch_size):
    """Run a stage on features, giving a GeoDataFrame back for a GeoDataFrame"""
    if isinstance(features, geopandas.GeoDataFrame):
        table = pyarrow.table(features.to_arrow(index=False, geometry_encoding="WKB"))
        table = table.append_column(_ROW, pyarrow.array(numpy.arange(len(features))))
        result = flatten_tensors(stage(_arrow_reader(table, batch_size))).read_all()
        rows = result.column(_ROW).to_numpy()
        frame = geopandas.GeoDataFrame.from_arrow(result.drop_columns([_ROW]))
        frame.index = features.index.take(rows)
        return frame
    if isinstance(features, (str, os.PathLike)):
        features = _read_lazily(features, batch_size)
    return stage(features)


def _read_lazily(path, batch_size) -> pyarrow.RecordBatchReader:
    """Batches of a vector file, holding it open until they are all read"""
    opened = open_feature_batches(path, batch_size=batch_size)
    reader = opened.__enter__()

    def batches():
        try:
            yield from reader
        finally:
            opened.__exit__(None, None, None)

    return pyarrow.RecordBatchReader.from_batches(reader.schema, batches())


def _raster_table(rasters, bands=None) -> pandas.DataFrame:
    """The rasters table, with a key and band selection for each raster"""
    if isinstance(rasters, xarray.Dataset):
        rasters = {name: _variable(rasters, name) for name in rasters.data_vars}
    if isinstance(rasters, Mapping):
        rasters = pandas.DataFrame(
            {"path": object_column(list(rasters.values())), "key": list(rasters)}
        )
    table = normalise_rasters(rasters)
    duplicated = table["key"][table["key"].duplicated()].unique()
    if len(duplicated):
        raise ValueError(f"Raster keys must be unique; repeated: {list(duplicated)}")
    if bands is not None:
        bands = parse_bands(bands)
        given = table["bands"] if "bands" in table else [None] * len(table)
        table["bands"] = object_column([bands if own is None else own for own in given])
    return table


def _variable(dataset: xarray.Dataset, name) -> xarray.DataArray:
    """A Dataset's variable, with any GeoZarr attributes of the Dataset"""
    variable = dataset[name]
    geozarr = {
        key: value
        for key, value in dataset.attrs.items()
        if key.startswith(("spatial:", "proj:")) and key not in variable.attrs
    }
    return variable.assign_attrs(geozarr) if geozarr else variable


def _sample_stage(source, samplers, *, threads) -> pyarrow.RecordBatchReader:
    """Attribute raster values to each batch of splits, lazily

    ``samplers`` maps the names of each grid's index columns, ``(i, j)``, to
    the :class:`RasterSampler` for the rasters on that grid. Only those
    columns are read from a batch; its other columns pass through untouched.
    The samplers are opened when the first batch is read, and closed after
    the last.
    """
    source = _arrow_reader(source)
    values = {
        raster.key: value_field(
            raster.key, raster.dtype, raster.dims, raster.coords, _nodata(raster)
        )
        for sampler in samplers.values()
        for raster in sampler.sources
    }
    clashes = set(values) & set(source.schema.names)
    if clashes:
        raise ValueError(
            f"Raster keys {sorted(clashes)} are already feature column names"
        )
    schema = pyarrow.schema(
        [*source.schema, *values.values()], metadata=source.schema.metadata
    )

    def batches():
        pool = ThreadPoolExecutor(threads, "snail-raster")
        try:
            for sampler in samplers.values():
                sampler.open(pool)
            for batch in source:
                samples = {}
                for (index_i, index_j), sampler in samplers.items():
                    samples.update(
                        sampler.sample(
                            batch.column(index_i).to_numpy(zero_copy_only=False),
                            batch.column(index_j).to_numpy(zero_copy_only=False),
                        )
                    )
                arrays = [
                    *batch.columns,
                    *(value_array(samples[key].values, f) for key, f in values.items()),
                ]
                yield pyarrow.RecordBatch.from_arrays(arrays, schema=schema)
        finally:
            for sampler in samplers.values():
                sampler.close()
            pool.shutdown(wait=True)

    return pyarrow.RecordBatchReader.from_batches(schema, batches())


def _nodata(raster):
    """A raster's nodata value, if it has one shared by all its bands"""
    values = raster.nodata if isinstance(raster.nodata, list) else [raster.nodata]
    # NaN != NaN, so compare their text
    distinct = {None if v is None else repr(float(v)) for v in values}
    if len(distinct) != 1 or None in distinct:
        return None
    value = float(values[0])
    return numpy.dtype(raster.dtype).type(value) if numpy.isfinite(value) else value


# -- Deprecated in 0.7 -------------------------------------------------------
#
# These keep 0.6's names for the cell index columns, unless given an
# index_prefix: "index_i" and "index_j" from a single grid, or "i_{n}" and
# "j_{n}" from several.

_SINGLE_GRID_06_NAMES = {"cell_i_0": "index_i", "cell_j_0": "index_j"}


def _single_grid_06_names(pieces, kwargs):
    if "index_prefix" in kwargs:
        return pieces
    return pieces.rename(columns=_SINGLE_GRID_06_NAMES)


def overlay_raster(
    features: geopandas.GeoDataFrame,
    raster,
    bands: list[int] | None = None,
    column: str | None = None,
    experimental: bool = False,
    lazy: bool = False,
    **kwargs,
) -> geopandas.GeoDataFrame:
    """Deprecated: use :func:`overlay` with ``{column: raster}``

    As in 0.6, the cell is in columns "index_i" and "index_j".
    ``experimental`` and ``lazy`` are ignored.
    """
    deprecated("snail.overlay_raster", "snail.overlay(features, {key: raster})")
    key = raster_key(raster) if column is None else column
    pieces = overlay(features, {key: raster}, bands=bands, **kwargs)
    return _single_grid_06_names(pieces, kwargs)


def overlay_rasters(
    features: geopandas.GeoDataFrame,
    rasters,
    experimental: bool = False,
    lazy: bool = False,
    **kwargs,
) -> geopandas.GeoDataFrame:
    """Deprecated: use :func:`overlay`

    As in 0.6, the cells are in columns "i_{n}" and "j_{n}".
    ``experimental`` and ``lazy`` are ignored.
    """
    deprecated("snail.overlay_rasters", "snail.overlay")
    kwargs.setdefault("index_prefix", "")
    return overlay(features, rasters, **kwargs)


def split_features(
    features: geopandas.GeoDataFrame,
    grid: GridDefinition,
    experimental: bool = False,
    **kwargs,
) -> geopandas.GeoDataFrame:
    """Deprecated: use :func:`split`

    As in 0.6, the cell is in columns "index_i" and "index_j".
    ``experimental`` is ignored.
    """
    deprecated("snail.split_features", "snail.split")
    return _single_grid_06_names(split(features, grid, **kwargs), kwargs)
