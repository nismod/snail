"""High-level overlay of raster values onto vector features

These functions wrap the lower-level steps in :mod:`snail.intersection`
(prepare, split, index, attribute) into single calls that work for point,
linestring and polygon features, handle single- or multi-band rasters, and
implicitly reproject features to the raster CRS (and back) if they differ.
"""

import logging
from concurrent.futures import ThreadPoolExecutor
from os import PathLike

import geopandas
import numpy
import pandas
import pyarrow

from snail.intersection import (
    GridDefinition,
    get_raster_values_for_splits,
    prepare_linestrings,
    prepare_points,
    prepare_polygons,
    read_raster_values_for_splits,
    split_features_for_rasters,
    split_geometries,
    split_linestrings,
    split_points,
    split_polygons,
)
from snail.io import (
    _is_rasterio_dataset,
    band_column_name,
    extend_rasters_metadata,
    read_raster_band_data,
    read_raster_metadata,
)
from snail.sampling import (
    RasterSampler,
    _Described,
    default_threads,
    describe_rasters,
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
    additions = {}
    for sampler in samplers.values():
        for raster in sampler.sources:
            for band in raster.bands:
                name = band_column_name(raster.key, band, raster.band_count)
                additions[name] = (
                    raster.key,
                    raster.bands.index(band),
                    pyarrow.field(
                        name,
                        pyarrow.from_numpy_dtype(raster.band_dtypes[band]),
                        nullable=True,
                    ),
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
                    key, column, _ = additions[field.name]
                    values = samples[key].values[:, column]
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


def _require_rasterio(rasters):
    if any(
        not (isinstance(path, (str, PathLike)) or _is_rasterio_dataset(path))
        for path in rasters.path
    ):
        raise TypeError(
            "Streaming raster attribution requires rasterio datasets or paths"
        )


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
            "path": [raster],
            "key": [_raster_key(raster) if column is None else column],
            "bands": [None if bands is None else tuple(map(int, bands))],
        }
    )
    _require_rasterio(rasters)
    threads = default_threads() if threads is None else threads
    sampler = RasterSampler(
        rasters,
        threads=threads,
        max_raster_memory_mb=max_raster_memory_mb,
        nodata=nodata,
    )
    splits = split_stream(
        features,
        [sampler.grid],
        index_prefix=index_prefix,
        split_batch_size=split_batch_size,
    )
    return _sample_arrow_stage(
        splits, {index_columns(index_prefix, 0): sampler}, threads=threads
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
    _require_rasterio(rasters)
    threads = default_threads() if threads is None else threads

    # one sampler per distinct grid, numbered in order of first appearance
    by_grid = {}
    for source in describe_rasters(rasters):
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
        Point, LineString or Polygon features (multi-geometries are exploded)
    raster : str | pathlib.Path | rasterio dataset | xarray.DataArray
        Raster file path, open rasterio dataset or DataArray, defining the
        splitting grid and providing cell values
    bands : list of int, optional
        Band numbers to attribute (default: all bands)
    column : str, optional
        Output column name (default: raster filename stem). Values from a
        single band are attributed under this name directly, multiple bands
        under "{column}_band_{n}" for each band n.
    max_raster_memory_mb : float
        Total size, in MiB, of the raster read buffers held at once, across
        all threads. The GDAL block cache is separate, and limited to
        :data:`snail.sampling.GDAL_CACHE_MB` unless ``GDAL_CACHEMAX`` is set.
    threads : int, optional
        Threads reading raster windows (default:
        :func:`snail.sampling.default_threads`). Rasters given as paths, or
        as rasterio datasets that can be reopened by name, are read in the
        pool; others in the calling thread.
    nodata : {"null", "keep"}
        Whether cells holding a band's nodata value are attributed as null
        (NaN in a GeoDataFrame), the default, or as the value read.
    index_prefix : str
        Prefix of the cell index columns (default: "cell_")

    Returns
    -------
    geopandas.GeoDataFrame
        Split features in the CRS of the input features. Each piece has a
        "split_id" column numbering its feature's pieces from zero, its grid
        cell in columns "cell_i_0" and "cell_j_0" (-1 outside the raster), and
        one column of raster values per band. Pieces outside the raster are
        attributed NaN. If the features and raster CRS differ, features are
        reprojected to the raster CRS for splitting and lookup, and the pieces
        reprojected back.
    """
    if isinstance(raster, (str, PathLike)) or _is_rasterio_dataset(raster):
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

    grid, all_bands = read_raster_metadata(raster)
    if bands is None:
        bands = list(all_bands)
    if column is None:
        column = _raster_key(raster)

    splits = split_features(features, grid, index_prefix=index_prefix)
    values = {
        band_number: get_raster_values_for_splits(
            splits,
            read_raster_band_data(raster, int(band_number)),
            *index_columns(index_prefix, 0),
        )
        for band_number in bands
    }
    for band_number in bands:
        band_column = band_column_name(column, band_number, len(all_bands))
        logger.info(
            "Attributing values from %s band %s in column %s",
            _describe_raster(raster),
            band_number,
            band_column,
        )
        splits[band_column] = values[band_number]
    return splits


def overlay_rasters(
    features: geopandas.GeoDataFrame,
    rasters: list | pandas.DataFrame,
    max_raster_memory_mb: float = 256,
    threads: int | None = None,
    nodata: str = "null",
    index_prefix: str = INDEX_PREFIX,
) -> geopandas.GeoDataFrame:
    """Split features along multiple raster grids and attribute cell values

    All features are intersected with all rasters: each raster band
    contributes one column of values to the output.

    Parameters
    ----------
    features : geopandas.GeoDataFrame
        Point, LineString or Polygon features (multi-geometries are exploded)
    rasters : list | pandas.DataFrame
        Either a sequence of raster file paths or open rasterio datasets, or
        a DataFrame. Its required ``path`` column contains a path or dataset;
        optional ``bands`` and ``key`` columns select bands and output names.
    max_raster_memory_mb : float
        Total size, in MiB, of the raster read buffers held at once, across
        all threads. The GDAL block cache is separate, and limited to
        :data:`snail.sampling.GDAL_CACHE_MB` unless ``GDAL_CACHEMAX`` is set.
    threads : int, optional
        Threads reading raster windows (default:
        :func:`snail.sampling.default_threads`). Rasters given as paths, or
        as rasterio datasets that can be reopened by name, are read in the
        pool; others in the calling thread.
    nodata : {"null", "keep"}
        Whether cells holding a band's nodata value are attributed as null
        (NaN in a GeoDataFrame), the default, or as the value read.
    index_prefix : str
        Prefix of the cell index columns (default: "cell_")

    Returns
    -------
    geopandas.GeoDataFrame
        Split features in the CRS of the input features. Each piece has a
        "split_id" column numbering its feature's pieces from zero, its cell
        in columns "cell_i_{n}" and "cell_j_{n}" for each distinct grid n, in
        order of first appearance (-1 outside that grid), and one column of
        raster values per raster band, named by raster key (with a
        "_band_{n}" suffix for each band of a multi-band raster)
    """
    normalised = _normalise_rasters(rasters)
    if all(
        isinstance(path, (str, PathLike)) or _is_rasterio_dataset(path)
        for path in normalised.path
    ):
        return geopandas.GeoDataFrame.from_arrow(
            iter_overlay_rasters_batches(
                features,
                normalised,
                max_raster_memory_mb=max_raster_memory_mb,
                threads=threads,
                nodata=nodata,
                index_prefix=index_prefix,
            ).read_all()
        )

    rasters = normalised
    rasters, grids = extend_rasters_metadata(rasters)
    prepare, split_func = _prepare_and_split_funcs(features)
    prepared = prepare(features)
    splits = split_features_for_rasters(prepared, grids, split_func, index_prefix)

    # to prevent a fragmented dataframe (and a memory explosion), add series to a dict
    # and then concat afterwards -- do not append to an existing dataframe
    raster_data: dict[str, pandas.Series] = {}
    # associate values
    for raster in rasters.itertuples():
        _, all_bands = read_raster_metadata(raster.path)
        if isinstance(raster.path, (str, PathLike)) or _is_rasterio_dataset(
            raster.path
        ):
            values = read_raster_values_for_splits(
                splits,
                raster.path,
                raster.bands,
                *index_columns(index_prefix, raster.grid_id),
                max_raster_memory_mb,
                threads,
                nodata,
            )
        else:
            values = {
                band_number: get_raster_values_for_splits(
                    splits,
                    read_raster_band_data(raster.path, int(band_number)),
                    *index_columns(index_prefix, raster.grid_id),
                )
                for band_number in raster.bands
            }
        for band_number in raster.bands:
            logger.info(
                "Associating values from raster %s grid %s band %s",
                raster.key,
                raster.grid_id,
                band_number,
            )
            column = band_column_name(raster.key, band_number, len(all_bands))
            raster_data[column] = values[band_number]

    raster_data = pandas.DataFrame(raster_data)
    splits = pandas.concat([splits, raster_data], axis="columns")
    return splits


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
        Point, LineString or Polygon features (multi-geometries are exploded)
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


def _prepare_and_split_funcs(features: geopandas.GeoDataFrame):
    """Pick prepare and split functions for the features' geometry type"""
    kinds = _geom_kinds(features)
    if len(kinds) > 1 or "GeometryCollection" in kinds:
        # No typed split can take a layer of several kinds at once, and the
        # first feature's type is no guide to the rest of them
        logger.info("Splitting mixed geometries (%s)", ", ".join(sorted(kinds)))
        # split_geometries explodes multi-part geometries itself, so there is
        # no separate preparation step
        return lambda f: f, split_geometries
    geom_type = _sample_geom_type(features)
    if "Point" in geom_type:
        return prepare_points, split_points
    elif "LineString" in geom_type:
        return prepare_linestrings, split_linestrings
    elif "Polygon" in geom_type:
        return prepare_polygons, split_polygons
    raise ValueError(f"Could not process vector data of type {geom_type}")


def _sample_geom_type(features: geopandas.GeoDataFrame) -> str:
    if features.empty:
        raise ValueError("Expected features, got an empty GeoDataFrame")
    return features.iloc[0].geometry.geom_type


def _geom_kinds(features: geopandas.GeoDataFrame) -> set:
    """What kinds of geometry a layer holds.

    Multi-part types count as their single-part kind, because that is what
    decides how a layer is split: LineStrings and MultiLineStrings together
    are one kind of thing, and prepare_linestrings turns the second into the
    first. LineStrings and Polygons together are two, and no single typed
    split can take them.
    """
    return {
        kind.replace("Multi", "")
        for kind in features.geometry.geom_type.dropna().unique()
    }


def _describe_raster(raster) -> str:
    return str(getattr(raster, "name", raster))
