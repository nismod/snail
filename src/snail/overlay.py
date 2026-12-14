"""High-level overlay of raster values onto vector features

These functions split features along raster grids with
:mod:`snail.splitting` and attribute raster values to the pieces with
:mod:`snail.sampling`, a batch at a time. They work for features of any
geometry type, rasters of any number of bands or other dimensions, and
implicitly reproject features to a raster's CRS (and back) if they differ.
"""

import logging
from concurrent.futures import ThreadPoolExecutor

import geopandas
import numpy
import pandas
import pyarrow

from snail.intersection import GridDefinition
from snail.sampling import (
    RasterSampler,
    _Described,
    default_threads,
    describe_rasters,
    flat_names,
    object_column,
    parse_bands,  # noqa: F401  # re-exported for the CLI and callers
)
from snail.sampling import normalise_rasters as _normalise_rasters
from snail.sampling import raster_key as _raster_key
from snail.splitting import (
    INDEX_PREFIX,
    STREAM_BATCH_SIZE,
    index_columns,
    split_stream,
)
from snail.splitting import arrow_reader as _arrow_reader

# Module-level logger
logger = logging.getLogger(__name__)


def _sample_arrow_stage(
    source,
    samplers,
    *,
    threads,
):
    """Attribute raster values to each batch of splits, in one pass

    ``samplers`` maps the names of each grid's index columns, ``(i, j)``, to
    the :class:`RasterSampler` for the rasters on that grid. Only those
    columns are read from a batch; its other columns pass through untouched.
    """
    source = _arrow_reader(source)
    # each element of each raster's values becomes a column, flattened
    additions = {}
    for sampler in samplers.values():
        for raster in sampler.sources:
            names = flat_names(raster.key, raster.dims, raster.coords)
            for element, (name, dtype) in enumerate(zip(names, raster.element_dtypes)):
                additions[name] = (
                    raster.key,
                    element,
                    pyarrow.field(name, pyarrow.from_numpy_dtype(dtype), nullable=True),
                )
    fields = [field for field in source.schema if field.name not in additions]
    fields.extend(field for _, _, field in additions.values())
    output_schema = pyarrow.schema(fields, metadata=source.schema.metadata)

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
                arrays = []
                for field in output_schema:
                    if field.name not in additions:
                        arrays.append(batch.column(field.name))
                        continue
                    key, element, _ = additions[field.name]
                    values = samples[key].values.reshape(batch.num_rows, -1)
                    values = values[:, element]
                    arrays.append(
                        pyarrow.array(
                            numpy.ma.getdata(values).astype(
                                field.type.to_pandas_dtype(), copy=False
                            ),
                            mask=numpy.ma.getmaskarray(values),
                            type=field.type,
                        )
                    )
                yield pyarrow.RecordBatch.from_arrays(arrays, schema=output_schema)
        finally:
            for sampler in samplers.values():
                sampler.close()
            pool.shutdown(wait=True)

    return pyarrow.RecordBatchReader.from_batches(output_schema, batches())


def iter_split_features_batches(
    features,
    grid: GridDefinition,
    *,
    split_batch_size: int = STREAM_BATCH_SIZE,
    index_prefix: str = INDEX_PREFIX,
) -> pyarrow.RecordBatchReader:
    """Lazily split an Arrow feature stream and return Arrow result batches.

    See :func:`split_features` for the columns added.
    """
    return split_stream(
        features, [grid], index_prefix=index_prefix, split_batch_size=split_batch_size
    )


def iter_overlay_raster_batches(
    features,
    raster,
    bands: list[int] | None = None,
    column: str | None = None,
    *,
    max_raster_memory_mb: float = 256,
    split_batch_size: int = STREAM_BATCH_SIZE,
    threads: int | None = None,
    nodata: str = "null",
    index_prefix: str = INDEX_PREFIX,
) -> pyarrow.RecordBatchReader:
    """Lazily split Arrow feature batches and attribute one raster.

    See :func:`overlay_raster` for the parameters.
    """
    rasters = pandas.DataFrame(
        {
            "path": object_column([raster]),
            "key": [_raster_key(raster) if column is None else column],
            "bands": [None if bands is None else tuple(map(int, bands))],
        }
    )
    return iter_overlay_rasters_batches(
        features,
        rasters,
        max_raster_memory_mb=max_raster_memory_mb,
        split_batch_size=split_batch_size,
        threads=threads,
        nodata=nodata,
        index_prefix=index_prefix,
    )


def iter_overlay_rasters_batches(
    features,
    rasters: list | pandas.DataFrame,
    *,
    max_raster_memory_mb: float = 256,
    split_batch_size: int = STREAM_BATCH_SIZE,
    threads: int | None = None,
    nodata: str = "null",
    index_prefix: str = INDEX_PREFIX,
) -> pyarrow.RecordBatchReader:
    """Lazily split Arrow batches over all grids and attribute all rasters.

    See :func:`overlay_rasters` for the parameters.
    """
    if max_raster_memory_mb <= 0:
        raise ValueError("max_raster_memory_mb must be positive")
    rasters = _normalise_rasters(rasters)
    threads = default_threads() if threads is None else threads

    # one sampler per distinct grid, numbered in order of first appearance
    by_grid = {}
    for source in describe_rasters(rasters):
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
    splits = split_stream(
        features,
        by_grid.keys(),
        index_prefix=index_prefix,
        split_batch_size=split_batch_size,
    )
    return _sample_arrow_stage(splits, samplers, threads=threads)


def overlay_raster(
    features: geopandas.GeoDataFrame,
    raster,
    bands: list[int] | None = None,
    column: str | None = None,
    max_raster_memory_mb: float = 256,
    threads: int | None = None,
    nodata: str = "null",
    index_prefix: str = INDEX_PREFIX,
) -> geopandas.GeoDataFrame:
    """Split features along a raster grid and attribute cell values

    Parameters
    ----------
    features : geopandas.GeoDataFrame
        Point, LineString or Polygon features, or multi-part or mixed
        geometries, which are split part by part
    raster : str | pathlib.Path | rasterio dataset | xarray.DataArray
        Raster file path, open rasterio dataset or DataArray, defining the
        splitting grid and providing cell values
    bands : list, optional
        Labels of the bands to attribute, along the raster's ``band``
        dimension: band numbers for a raster file (default: all bands)
    column : str, optional
        Key the values are attributed under (default: the raster's file name
        stem, or a DataArray's name)
    max_raster_memory_mb : float
        Total size, in MiB, of the raster read buffers held at once, across
        all threads. The GDAL block cache is separate, and limited to
        :data:`snail.sampling.GDAL_CACHE_MB` unless ``GDAL_CACHEMAX`` is set.
    threads : int, optional
        Threads reading raster windows (default:
        :func:`snail.sampling.default_threads`). See
        :class:`snail.sampling.RasterSampler` for which rasters are read in
        the pool.
    nodata : {"null", "keep"}
        Whether cells holding a raster's nodata value (or NaN, in an xarray
        raster) are attributed as null (NaN in a GeoDataFrame), the default,
        or as the value read.
    index_prefix : str
        Prefix of the cell index columns (default: "cell_")

    Returns
    -------
    geopandas.GeoDataFrame
        Split features in the CRS of the input features. Each piece has a
        "split_id" column numbering its feature's pieces from zero, its grid
        cell in columns "cell_i_0" and "cell_j_0" (-1 outside the raster), and
        the raster's values there. Pieces outside the raster are attributed
        NaN. If the features and raster CRS differ, features are reprojected
        to the raster CRS for splitting and lookup, and the pieces
        reprojected back.

        Values are attributed by raster key: in one column named by the key
        if a raster has no dimensions other than its spatial ones, or one
        band is read; else in a column for each element, named
        "{key}_{dim}_{label}" (as "{key}_band_{n}" for each band n; see
        :func:`snail.sampling.flat_names`).
    """
    return geopandas.GeoDataFrame.from_arrow(
        iter_overlay_raster_batches(
            features,
            raster,
            bands,
            column,
            max_raster_memory_mb=max_raster_memory_mb,
            threads=threads,
            nodata=nodata,
            index_prefix=index_prefix,
        ).read_all()
    )


def overlay_rasters(
    features: geopandas.GeoDataFrame,
    rasters: list | pandas.DataFrame,
    max_raster_memory_mb: float = 256,
    threads: int | None = None,
    nodata: str = "null",
    index_prefix: str = INDEX_PREFIX,
) -> geopandas.GeoDataFrame:
    """Split features along multiple raster grids and attribute cell values

    Every feature is split along the grid of every raster, and attributed the
    values of every raster.

    Parameters
    ----------
    features : geopandas.GeoDataFrame
        Point, LineString or Polygon features, or multi-part or mixed
        geometries, which are split part by part
    rasters : list | pandas.DataFrame
        Either a sequence of rasters (file paths, open rasterio datasets or
        DataArrays), or a DataFrame. Its required ``path`` column holds the
        rasters; optional ``bands`` and ``key`` columns select bands and name
        the values.
    max_raster_memory_mb : float
        Total size, in MiB, of the raster read buffers held at once, across
        all threads. The GDAL block cache is separate, and limited to
        :data:`snail.sampling.GDAL_CACHE_MB` unless ``GDAL_CACHEMAX`` is set.
    threads : int, optional
        Threads reading raster windows (default:
        :func:`snail.sampling.default_threads`). See
        :class:`snail.sampling.RasterSampler` for which rasters are read in
        the pool.
    nodata : {"null", "keep"}
        Whether cells holding a raster's nodata value (or NaN, in an xarray
        raster) are attributed as null (NaN in a GeoDataFrame), the default,
        or as the value read.
    index_prefix : str
        Prefix of the cell index columns (default: "cell_")

    Returns
    -------
    geopandas.GeoDataFrame
        Split features in the CRS of the input features. Each piece has a
        "split_id" column numbering its feature's pieces from zero, its cell
        in columns "cell_i_{n}" and "cell_j_{n}" for each distinct grid n, in
        order of first appearance (-1 outside that grid), and the values of
        every raster there.

        Values are attributed by raster key: in one column named by the key
        if a raster has no dimensions other than its spatial ones, or one
        band is read; else in a column for each element, named
        "{key}_{dim}_{label}" (as "{key}_band_{n}" for each band n; see
        :func:`snail.sampling.flat_names`).
    """
    return geopandas.GeoDataFrame.from_arrow(
        iter_overlay_rasters_batches(
            features,
            rasters,
            max_raster_memory_mb=max_raster_memory_mb,
            threads=threads,
            nodata=nodata,
            index_prefix=index_prefix,
        ).read_all()
    )


def split_features(
    features: geopandas.GeoDataFrame,
    grid: GridDefinition,
    *,
    index_prefix: str = INDEX_PREFIX,
) -> geopandas.GeoDataFrame:
    """Split point, linestring or polygon features along a grid

    Features are implicitly reprojected to the grid CRS for splitting and
    indexing, then returned in their original CRS. If either the features or
    the grid have no CRS defined, they are assumed to share the same CRS.

    Parameters
    ----------
    features : geopandas.GeoDataFrame
        Point, LineString or Polygon features, or multi-part or mixed
        geometries, which are split part by part
    grid : GridDefinition
        Grid to split features along
    index_prefix : str
        Prefix of the cell index columns (default: "cell_")

    Returns
    -------
    geopandas.GeoDataFrame
        Split features, with a "split_id" column numbering each feature's
        pieces from zero, and each piece's grid cell in columns "cell_i_0" and
        "cell_j_0" (-1 for pieces outside the grid)
    """
    return geopandas.GeoDataFrame.from_arrow(
        iter_split_features_batches(
            features, grid, index_prefix=index_prefix
        ).read_all()
    )
