"""Sample raster cell values in batches, through bounded, threaded window reads

:class:`RasterSampler` reads the values of one or more rasters on one grid at
the cells a caller asks for, one batch of cells at a time. It is what
:func:`snail.overlay.overlay_rasters` uses to attribute split features, and
it can be used directly: open it once, then call :meth:`RasterSampler.sample`
for each batch.

Each call reads each distinct cell once. It plans windows from the raster's
native blocks that hold a requested cell, merged into rectangles no bigger
than the memory budget, and reads them in a thread pool that lives as long
as the sampler, with one open dataset per thread for each raster.
"""

import datetime
import logging
import math
import os
import re
import threading
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass, field
from itertools import pairwise, product
from pathlib import Path

import dask.array
import numpy
import pandas
import rasterio
import rasterio.env
import rasterio.io
import rasterio.windows
import xarray
from rasterio._env import get_gdal_config, set_gdal_config
from rioxarray.exceptions import RioXarrayError

from snail.intersection import GridDefinition

logger = logging.getLogger(__name__)

#: GDAL block cache limit, in MiB, while samplers are open, unless the user
#: has set ``GDAL_CACHEMAX``. GDAL's own default is 5% of RAM: the cache then
#: holds every decoded block of a long stream, and on a large machine
#: dominates peak memory without making reads faster.
GDAL_CACHE_MB = 256

#: Window granularity, as (rows, columns), for a lazily loaded array raster
#: that does not say how it is stored
LAZY_BLOCK_SHAPE = (512, 512)


def default_threads() -> int:
    """Threads to read with, if not given: half the CPUs, between 1 and 4"""
    return max(1, min(4, (os.cpu_count() or 1) // 2))


@dataclass(frozen=True)
class Sample:
    """Values of one raster at a batch of cells

    ``values`` has one row per requested cell and one further axis per entry
    of ``dims``, labelled by ``coords``. A rasterio raster's bands are a
    ``band`` dimension labelled with band numbers; an xarray raster keeps its
    own dimensions other than the spatial ones. When a single band is read,
    there is no ``band`` axis, and ``coords["band"]`` is that band's label.

    Cells outside the grid, and (unless sampled with ``nodata="keep"``) cells
    holding the raster's nodata value, or NaN in an xarray raster, are masked.
    """

    values: numpy.ma.MaskedArray
    dims: tuple[str, ...]
    coords: dict[str, numpy.ndarray] = field(default_factory=dict)

    def to_xarray(self, dim: str = "cell"):
        """The values as an xarray DataArray, masked values as NaN

        Integer values are converted to float when any value is masked.
        """
        values = self.values
        mask = numpy.ma.getmaskarray(values)
        if mask.any():
            data = values.astype(numpy.result_type(values.dtype, numpy.float32))
            data = data.filled(numpy.nan)
        else:
            data = numpy.ma.getdata(values)
        return xarray.DataArray(data, dims=(dim, *self.dims), coords=self.coords)


class RasterSampler:
    """Read values of rasters on one grid, a batch of cells at a time

    Use as a context manager, and call :meth:`sample` once for each batch::

        with RasterSampler(["rp100.tif", "rp500.tif"]) as sampler:
            for i, j in batches_of_cells:
                samples = sampler.sample(i, j)
                depth_rp100 = samples["rp100"].values

    Parameters
    ----------
    rasters
        A raster, a list of them, or a DataFrame with a ``path`` column and
        optional ``key`` and ``bands`` columns, as for
        :func:`snail.overlay.overlay_rasters`. A raster is a path (or GDAL
        dataset name), an open rasterio dataset, an xarray DataArray
        (in memory, lazily loaded, or backed by dask or Zarr), or a numpy or
        dask array whose last two axes are rows and columns. All must share
        one grid.
    bands
        Labels of the bands to read from every raster, along its ``band``
        dimension: band numbers for a rasterio raster (default: all bands, or
        a DataFrame's ``bands`` column).
    threads
        Threads to read with (default: :func:`default_threads`). Paths,
        rasterio datasets that can be reopened by name, and dask-backed
        arrays are read in the pool, rasterio rasters with one open dataset
        per thread. Other lazily loaded rasters are read in the calling
        thread, and arrays in memory are indexed directly.
    max_raster_memory_mb
        Total size of the read buffers held at once, in MiB, across threads.
        The GDAL block cache is separate: see :data:`GDAL_CACHE_MB`.
    nodata
        ``"null"`` (the default) masks cells holding a raster's nodata value,
        and NaN in an xarray raster; ``"keep"`` returns them as read.
    """

    def __init__(
        self,
        rasters,
        *,
        bands=None,
        threads: int | None = None,
        max_raster_memory_mb: float = 256,
        nodata: str = "null",
    ):
        if max_raster_memory_mb <= 0:
            raise ValueError("max_raster_memory_mb must be positive")
        threads = default_threads() if threads is None else threads
        if threads < 1:
            raise ValueError("threads must be at least 1")
        if nodata not in ("null", "keep"):
            raise ValueError('nodata must be "null" or "keep"')
        if isinstance(rasters, _Described):
            self.sources = list(rasters)
        else:
            table = normalise_rasters(rasters)
            if bands is not None:
                table["bands"] = [parse_bands(bands)] * len(table)
            self.sources = describe_rasters(table)
        grids = {source.grid for source in self.sources if source.grid is not None}
        if len(grids) > 1:
            raise ValueError(
                "Rasters sampled together must share one grid; sample rasters "
                "on different grids with one RasterSampler each"
            )
        shapes = {(source.width, source.height) for source in self.sources}
        if len(shapes) > 1:
            raise ValueError("Rasters sampled together must have the same shape")
        self.grid = grids.pop() if grids else None
        self.width = self.sources[0].width
        self.height = self.sources[0].height
        self.threads = threads
        self.nodata = nodata
        self._budget = int(max_raster_memory_mb * 1024 * 1024)
        self._own_pool = True
        self._pool = None
        self._local = threading.local()
        self._opened = []
        self._opened_lock = threading.Lock()
        self._cache = None

    @property
    def keys(self) -> list[str]:
        return [source.key for source in self.sources]

    def __enter__(self):
        self.open()
        return self

    def __exit__(self, *_):
        self.close()

    def open(self, pool: ThreadPoolExecutor | None = None):
        """Start the thread pool and limit the GDAL cache (see :meth:`close`)

        Samplers on several grids can share one ``pool``; whoever made it
        shuts it down.
        """
        if self._cache is None:
            self._cache = _limit_gdal_cache()
            self._cache.__enter__()
        if pool is not None and self._pool is None:
            self._pool, self._own_pool = pool, False
        if self._pool is None and any(s.pooled for s in self.sources):
            self._pool = ThreadPoolExecutor(self.threads, "snail-raster")
        return self

    def close(self):
        """Close datasets opened for reading, and stop the thread pool"""
        if self._own_pool and self._pool is not None:
            self._pool.shutdown(wait=True)
            self._pool = None
        with self._opened_lock:
            opened, self._opened = self._opened, []
        for dataset in opened:
            dataset.close()
        if self._cache is not None:
            cache, self._cache = self._cache, None
            cache.__exit__(None, None, None)

    def sample(self, i, j) -> dict[str, Sample]:
        """Read every raster at cells (i, j): columns i and rows j of the grid

        ``i`` and ``j`` are integer arrays of equal length (floats holding
        whole numbers are accepted; NaN marks a missing cell). Returns a
        :class:`Sample` for each raster, by key, with one row per cell.
        """
        self.open()
        ii, finite_i = _integer_indices(i, "i")
        jj, finite_j = _integer_indices(j, "j")
        if len(ii) != len(jj):
            raise ValueError("i and j must have the same length")
        valid = (
            finite_i
            & finite_j
            & (ii >= 0)
            & (jj >= 0)
            & (ii < self.width)
            & (jj < self.height)
        )
        positions = numpy.flatnonzero(valid)
        cells, inverse = numpy.unique(
            jj[positions] * self.width + ii[positions], return_inverse=True
        )
        cell_j, cell_i = numpy.divmod(cells, self.width)

        # each raster's values as (cell, element): its non-spatial axes
        # flattened, in C order
        cell_values = {
            source.key: numpy.empty((len(cells), source.size), source.dtype)
            for source in self.sources
        }
        if len(cells):
            self._read(cell_i, cell_j, cell_values)

        samples = {}
        for source in self.sources:
            values = numpy.zeros((len(ii), source.size), source.dtype)
            mask = numpy.ones(values.shape, dtype=bool)
            values[positions] = cell_values[source.key][inverse]
            mask[positions] = False
            if self.nodata == "null":
                mask |= source.nodata_mask(values)
            shape = (len(ii), *source.shape)
            samples[source.key] = Sample(
                numpy.ma.MaskedArray(values.reshape(shape), mask.reshape(shape)),
                source.dims,
                source.coords,
            )
        return samples

    def _read(self, cell_i, cell_j, cell_values):
        pooled = self._pool is not None and any(s.pooled for s in self.sources)
        local = any(s.windowed and not s.pooled for s in self.sources)
        buffers = (self.threads if pooled else 0) + (1 if local else 0)
        budget = self._budget // max(buffers, 1)
        all_cells = numpy.arange(len(cell_i))
        out = [cell_values[source.key] for source in self.sources]
        plans = {}
        tasks = []
        for index, source in enumerate(self.sources):
            if not source.windowed:
                out[index][:] = source.read_cells(cell_i, cell_j)
                continue
            for bytes_per_pixel, block_shape, columns in source.read_groups():
                max_pixels = budget // bytes_per_pixel
                if max_pixels < 1:
                    raise ValueError(
                        "max_raster_memory_mb is too small to read one pixel "
                        f"of raster {source.key!r}"
                    )
                key = (block_shape, max_pixels)
                if key not in plans:
                    plans[key] = list(
                        plan_block_windows(
                            cell_i,
                            cell_j,
                            all_cells,
                            self.width,
                            self.height,
                            *block_shape,
                            max_pixels,
                        )
                    )
                for window, cells in plans[key]:
                    tasks.append((index, columns, window, cells))

        def read(task, dataset):
            index, columns, window, cells = task
            data = self.sources[index].read_window(columns, window, dataset)
            rows = cell_j[cells] - int(window.row_off)
            cols = cell_i[cells] - int(window.col_off)
            # windows of one raster and group serve disjoint cells, so
            # threads never write the same elements
            out[index][numpy.ix_(cells, columns)] = data[:, rows, cols].T

        futures = []
        if pooled:
            futures = [
                self._pool.submit(lambda t=task: read(t, self._thread_dataset(t[0])))
                for task in tasks
                if self.sources[task[0]].pooled
            ]
        try:
            for task in tasks:
                source = self.sources[task[0]]
                if not (pooled and source.pooled):
                    read(task, source.calling_thread_dataset())
        finally:
            for future in futures:
                future.result()

    def _thread_dataset(self, index):
        """The dataset a reader thread reads source ``index`` through"""
        reopen_name = getattr(self.sources[index], "reopen_name", None)
        if reopen_name is None:
            return None
        datasets = getattr(self._local, "datasets", None)
        if datasets is None:
            datasets = self._local.datasets = {}
        if index not in datasets:
            dataset = rasterio.open(reopen_name)
            with self._opened_lock:
                self._opened.append(dataset)
            datasets[index] = dataset
        return datasets[index]


class _Described(list):
    """Rasters already described, to build samplers without reopening them"""


def describe_rasters(table: pandas.DataFrame) -> "_Described":
    """Read what a sampler needs to know about each raster in a rasters table"""
    return _Described(
        _describe(row.path, row.key, getattr(row, "bands", None))
        for row in table.itertuples()
    )


def sample_cells(
    raster,
    i,
    j,
    *,
    bands=None,
    threads: int | None = None,
    max_raster_memory_mb: float = 256,
    nodata: str = "null",
) -> Sample:
    """Read one raster at cells (i, j), once: see :class:`RasterSampler`"""
    with RasterSampler(
        [raster],
        bands=bands,
        threads=threads,
        max_raster_memory_mb=max_raster_memory_mb,
        nodata=nodata,
    ) as sampler:
        return sampler.sample(i, j)[sampler.keys[0]]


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


def _describe(raster, key, bands=None):
    """Describe a raster for a sampler, by the kind of raster it is"""
    if isinstance(raster, (str, os.PathLike)) or hasattr(raster, "read"):
        # anything that reads like a rasterio dataset is read as one
        return _RasterioSource.describe(raster, key, bands)
    if isinstance(raster, (xarray.DataArray, numpy.ndarray, dask.array.Array)):
        return _ArraySource.describe(raster, key, bands)
    raise TypeError(
        f"Unsupported raster {raster!r}: expected a path, a rasterio dataset, "
        "an xarray DataArray, or a numpy or dask array"
    )


def _band_selection(labels, bands):
    """Positions of the selected bands among a raster's band labels"""
    if bands is None:
        return list(range(len(labels)))
    labels = list(labels)
    missing = [band for band in bands if band not in labels]
    if missing:
        raise ValueError(f"Raster does not contain band(s) {missing}")
    return [labels.index(band) for band in dict.fromkeys(bands)]


@dataclass
class _RasterioSource:
    """What a sampler needs to know to read one rasterio raster

    Its bands are a ``band`` dimension, and read in groups: rasterio reads
    one data type at a time, and bands with different block layouts need
    different window plans.
    """

    key: str
    dataset: object  # an open dataset given by the caller, or None for a path
    reopen_name: str | None  # name to open in reader threads, if any
    grid: GridDefinition | None
    width: int
    height: int
    bands: list[int]
    band_dtypes: list[numpy.dtype]
    block_shapes: list[tuple[int, int]]
    nodata: list[float | None]

    windowed = True

    @classmethod
    def describe(cls, raster, key, bands=None):
        if isinstance(raster, (str, os.PathLike)):
            with rasterio.open(raster) as dataset:
                return cls._from_dataset(dataset, key, bands, None, str(raster))
        return cls._from_dataset(raster, key, bands, raster, _reopen_name(raster))

    @classmethod
    def _from_dataset(cls, dataset, key, bands, given, reopen_name):
        indexes = tuple(dataset.indexes)
        selected = _band_selection(indexes, bands)
        nodatavals = getattr(dataset, "nodatavals", None) or (None,) * len(indexes)
        grid = None
        if hasattr(dataset, "transform"):
            grid = GridDefinition.from_rasterio(dataset)
        return cls(
            key=key,
            dataset=given,
            reopen_name=reopen_name,
            grid=grid,
            width=dataset.width,
            height=dataset.height,
            bands=[indexes[p] for p in selected],
            band_dtypes=[numpy.dtype(dataset.dtypes[p]) for p in selected],
            block_shapes=[tuple(dataset.block_shapes[p]) for p in selected],
            nodata=[nodatavals[p] for p in selected],
        )

    @property
    def pooled(self) -> bool:
        return self.reopen_name is not None

    @property
    def size(self) -> int:
        return len(self.bands)

    @property
    def shape(self) -> tuple[int, ...]:
        return () if len(self.bands) == 1 else (len(self.bands),)

    @property
    def dims(self) -> tuple[str, ...]:
        return () if len(self.bands) == 1 else ("band",)

    @property
    def coords(self) -> dict:
        if len(self.bands) == 1:
            return {"band": self.bands[0]}
        return {"band": numpy.array(self.bands)}

    @property
    def dtype(self) -> numpy.dtype:
        return numpy.result_type(*self.band_dtypes)

    @property
    def element_dtypes(self) -> list[numpy.dtype]:
        return self.band_dtypes

    def read_groups(self):
        groups = defaultdict(list)
        for column, (dtype, block_shape) in enumerate(
            zip(self.band_dtypes, self.block_shapes)
        ):
            groups[(dtype, block_shape)].append(column)
        for (dtype, block_shape), columns in groups.items():
            yield dtype.itemsize * len(columns), block_shape, columns

    def read_window(self, columns, window, dataset):
        return dataset.read(indexes=[self.bands[c] for c in columns], window=window)

    def nodata_mask(self, values) -> numpy.ndarray:
        mask = numpy.zeros(values.shape, dtype=bool)
        for column, (nodata, dtype) in enumerate(zip(self.nodata, self.band_dtypes)):
            if nodata is not None:
                mask[:, column] = _equals_nodata(values[:, column], nodata, dtype)
        return mask

    def calling_thread_dataset(self):
        if self.dataset is None:
            # a path read in the calling thread: only when there is no pool
            self.dataset = rasterio.open(self.reopen_name)
        return self.dataset


@dataclass
class _ArraySource:
    """What a sampler needs to know to read one array raster

    The array is held as an xarray DataArray with its spatial dimensions
    last. Its other dimensions are the sample's, each labelled by its
    coordinate, or by position where it has none.
    """

    key: str
    data: xarray.DataArray  # (*dims, y, x)
    grid: GridDefinition | None
    width: int
    height: int
    dims: tuple[str, ...]
    coords: dict
    nodata: float | None
    block_shape: tuple[int, int]

    @classmethod
    def describe(cls, raster, key, bands=None):
        if isinstance(raster, xarray.DataArray):
            data = raster
            y_dim, x_dim = spatial_dims(data)
        else:
            if raster.ndim < 2:
                raise ValueError("An array raster needs at least two dimensions")
            names = [f"dim_{n}" for n in range(raster.ndim - 2)]
            y_dim, x_dim = "y", "x"
            data = xarray.DataArray(raster, dims=(*names, y_dim, x_dim))
        scalar_coords = {}
        if bands is not None:
            if "band" not in data.dims:
                if tuple(bands) != (1,):
                    raise ValueError(
                        f"Raster {key!r} has no band dimension to select "
                        f"bands {list(bands)} from; its dimensions are "
                        f"{list(data.dims)}"
                    )
            else:
                labels = (
                    data["band"].values
                    if "band" in data.coords
                    else numpy.arange(1, data.sizes["band"] + 1)
                )
                selected = _band_selection(labels.tolist(), bands)
                data = data.isel(band=selected)
        if "band" in data.dims and data.sizes["band"] == 1:
            label = data["band"].values[0] if "band" in data.coords else 1
            scalar_coords["band"] = label
            data = data.isel(band=0, drop=True)
        dims = tuple(d for d in data.dims if d not in (y_dim, x_dim))
        data = data.transpose(*dims, y_dim, x_dim)
        coords = {
            dim: (
                data[dim].values
                if dim in data.coords
                else numpy.arange(data.sizes[dim])
            )
            for dim in dims
        }
        try:
            grid = GridDefinition.from_xarray(data)
        except (ValueError, KeyError, AttributeError) as error:
            logger.debug("Raster %r has no grid: %s", key, error)
            grid = None
        return cls(
            key=key,
            data=data,
            grid=grid,
            width=data.sizes[x_dim],
            height=data.sizes[y_dim],
            dims=dims,
            coords={**coords, **scalar_coords},
            nodata=_array_nodata(data),
            block_shape=_array_block_shape(data, y_dim, x_dim),
        )

    @property
    def pooled(self) -> bool:
        # dask computes a window in whichever thread asks, so windows of a
        # dask array are read in the pool
        return self.data.chunks is not None

    @property
    def windowed(self) -> bool:
        return not self.data.variable._in_memory

    @property
    def shape(self) -> tuple[int, ...]:
        return self.data.shape[:-2]

    @property
    def size(self) -> int:
        return math.prod(self.shape)

    @property
    def dtype(self) -> numpy.dtype:
        return self.data.dtype

    @property
    def element_dtypes(self) -> list[numpy.dtype]:
        return [self.data.dtype] * self.size

    def read_cells(self, cell_i, cell_j):
        values = numpy.asarray(self.data.data)[..., cell_j, cell_i]
        return values.reshape(self.size, len(cell_i)).T

    def read_groups(self):
        columns = list(range(self.size))
        yield self.data.dtype.itemsize * self.size, self.block_shape, columns

    def read_window(self, columns, window, _dataset):
        y_dim, x_dim = self.data.dims[-2:]
        selected = self.data.isel(
            {
                y_dim: slice(window.row_off, window.row_off + window.height),
                x_dim: slice(window.col_off, window.col_off + window.width),
            }
        )
        if selected.chunks is not None:
            # this thread is one of the sampler's readers already: dask's own
            # thread pool would only compete with it
            selected = selected.compute(scheduler="synchronous")
        values = numpy.asarray(selected.values)
        return values.reshape(self.size, *values.shape[-2:])[columns]

    def nodata_mask(self, values) -> numpy.ndarray:
        if self.data.dtype.kind == "f":
            mask = numpy.isnan(values)
        else:
            mask = numpy.zeros(values.shape, dtype=bool)
        if self.nodata is not None:
            mask |= _equals_nodata(values, self.nodata, self.data.dtype)
        return mask

    def calling_thread_dataset(self):
        return None


def spatial_dims(data) -> tuple[str, str]:
    """Names of the row and column dimensions of an xarray raster

    From GeoZarr ``spatial:dimensions``, if present, else as rioxarray
    finds them.
    """
    dims = data.attrs.get("spatial:dimensions")
    if dims is not None:
        y_dim, x_dim = dims
        return y_dim, x_dim
    try:
        y_dim, x_dim = data.rio.y_dim, data.rio.x_dim
    except RioXarrayError as error:
        raise ValueError(
            f"Could not find the spatial dimensions of {data.dims}: name them "
            "x and y, or set spatial:dimensions"
        ) from error
    if not x_dim or not y_dim:
        raise ValueError(f"Could not find the spatial dimensions of {data.dims}")
    return y_dim, x_dim


def _array_nodata(data):
    """An xarray raster's nodata value, other than NaN, if it declares one"""
    try:
        nodata = data.rio.nodata
    except RioXarrayError:
        nodata = data.attrs.get("_FillValue")
    if nodata is None or numpy.isnan(nodata):
        return None
    return nodata


def _array_block_shape(data, y_dim, x_dim) -> tuple[int, int]:
    """The blocks an array raster is stored in, as (rows, columns)"""
    if data.chunks is not None:
        chunks = dict(zip(data.dims, data.chunks))
        return chunks[y_dim][0], chunks[x_dim][0]
    preferred = data.encoding.get("preferred_chunks") or {}
    if y_dim in preferred and x_dim in preferred:
        return preferred[y_dim], preferred[x_dim]
    return LAZY_BLOCK_SHAPE


def _equals_nodata(values, nodata, dtype) -> numpy.ndarray:
    """Which values are a nodata value, compared in the raster's data type"""
    dtype = numpy.dtype(dtype)
    if numpy.isnan(nodata):
        return (
            numpy.isnan(values)
            if dtype.kind == "f"
            else numpy.zeros(values.shape, bool)
        )
    if dtype.kind in "iu" and not (
        numpy.iinfo(dtype).min <= nodata <= numpy.iinfo(dtype).max
    ):
        return numpy.zeros(values.shape, bool)
    # compare in the raster's own dtype: a float32 nodata such as -3.4e38 is
    # not equal to its float64 approximation
    return values == numpy.array(nodata, dtype=dtype)


def _reopen_name(dataset) -> str | None:
    """Name to reopen an open rasterio dataset with in another thread, if any"""
    if not isinstance(dataset, rasterio.io.DatasetReader) or dataset.closed:
        return None
    name = dataset.name
    if not name or name.startswith("/vsimem/"):
        logger.info(
            "Reading %s in the calling thread: it cannot be reopened by name",
            name or "an in-memory dataset",
        )
        return None
    return name


_cache_lock = threading.Lock()
_cache_users = 0
_cache_previous = None


@contextmanager
def _limit_gdal_cache():
    """Hold the GDAL block cache to GDAL_CACHE_MB while any sampler is open

    GDAL's cache size is global to the process. It is left alone if the user
    set ``GDAL_CACHEMAX``, in the environment or a ``rasterio.Env``.
    """
    global _cache_users, _cache_previous
    user_set = "GDAL_CACHEMAX" in os.environ or (
        rasterio.env.hasenv() and "GDAL_CACHEMAX" in rasterio.env.getenv()
    )
    if user_set:
        yield
        return
    with _cache_lock:
        if _cache_users == 0:
            previous = get_gdal_config("GDAL_CACHEMAX")
            limit = GDAL_CACHE_MB * 1024 * 1024
            if previous is None or previous > limit:
                _cache_previous = previous
                set_gdal_config("GDAL_CACHEMAX", limit)
            else:
                _cache_previous = None
        _cache_users += 1
    try:
        yield
    finally:
        with _cache_lock:
            _cache_users -= 1
            if _cache_users == 0 and _cache_previous is not None:
                set_gdal_config("GDAL_CACHEMAX", _cache_previous)
                _cache_previous = None


def _integer_indices(values, name: str):
    """Integer indices, and a mask of the values that are finite"""
    try:
        if isinstance(values, pandas.Series):
            values = values.to_numpy(dtype="float64", na_value=numpy.nan)
        array = numpy.asarray(values)
        if array.dtype.kind in "iu":
            return array.astype(numpy.int64, copy=False), numpy.ones(len(array), bool)
        numeric = array.astype("float64")
    except (TypeError, ValueError) as error:
        raise ValueError(f"{name} must contain numeric integer indices") from error
    finite = numpy.isfinite(numeric)
    if numpy.any(numeric[finite] != numpy.floor(numeric[finite])):
        raise ValueError(f"{name} must contain integer indices")
    indices = numpy.zeros(len(numeric), dtype=numpy.int64)
    indices[finite] = numeric[finite].astype(numpy.int64)
    return indices, finite


@dataclass
class _BlockRectangle:
    first_row: int
    last_row: int
    first_column: int
    last_column: int
    position_chunks: list[numpy.ndarray]


def _group_positions(row_keys, column_keys, positions):
    """Group positions by a pair of integer raster tile keys."""
    order = numpy.lexsort((column_keys, row_keys))
    ordered_rows = row_keys[order]
    ordered_columns = column_keys[order]
    ordered_positions = positions[order]
    changes = (
        numpy.flatnonzero(
            (ordered_rows[1:] != ordered_rows[:-1])
            | (ordered_columns[1:] != ordered_columns[:-1])
        )
        + 1
    )
    boundaries = numpy.concatenate(([0], changes, [len(order)]))
    return {
        (int(ordered_rows[start]), int(ordered_columns[start])): ordered_positions[
            start:end
        ]
        for start, end in pairwise(boundaries)
    }


def plan_block_windows(
    ii,
    jj,
    positions,
    raster_width,
    raster_height,
    block_height,
    block_width,
    max_pixels,
):
    """Plan windows over the native blocks that hold a position

    Yields ``(window, positions)`` pairs. Occupied blocks are merged into
    rectangles of at most ``max_pixels``: first into horizontal runs along
    each row of blocks, then runs with the same columns in consecutive rows.
    Blocks are what GDAL decodes, so no block is decoded for nothing, and a
    dense batch still merges into a few large windows. A block larger than
    the budget is read in budget-sized tiles.
    """
    native_block_pixels = block_height * block_width
    if native_block_pixels > max_pixels:
        yield from _plan_oversized_block_windows(
            ii,
            jj,
            positions,
            raster_width,
            raster_height,
            block_height,
            block_width,
            max_pixels,
        )
        return

    block_rows = jj[positions] // block_height
    block_columns = ii[positions] // block_width
    grouped = _group_positions(block_rows, block_columns, positions)
    columns_by_row = defaultdict(list)
    for block_row, block_column in grouped:
        columns_by_row[block_row].append(block_column)

    max_blocks = max_pixels // native_block_pixels
    active = {}
    rectangles = []
    previous_row = None
    for block_row in sorted(columns_by_row):
        if previous_row is not None and block_row != previous_row + 1:
            rectangles.extend(active.values())
            active = {}
        runs = _horizontal_block_runs(
            block_row,
            sorted(columns_by_row[block_row]),
            grouped,
            max_blocks,
        )
        next_active = {}
        for run in runs:
            key = (run.first_column, run.last_column)
            rectangle = active.pop(key, None)
            run_width = run.last_column - run.first_column + 1
            if (
                rectangle is not None
                and (rectangle.last_row - rectangle.first_row + 2) * run_width
                <= max_blocks
            ):
                rectangle.last_row = block_row
                rectangle.position_chunks.extend(run.position_chunks)
                next_active[key] = rectangle
            else:
                if rectangle is not None:
                    rectangles.append(rectangle)
                next_active[key] = run
        rectangles.extend(active.values())
        active = next_active
        previous_row = block_row
    rectangles.extend(active.values())

    for rectangle in rectangles:
        row_off = rectangle.first_row * block_height
        col_off = rectangle.first_column * block_width
        row_end = min((rectangle.last_row + 1) * block_height, raster_height)
        col_end = min((rectangle.last_column + 1) * block_width, raster_width)
        yield (
            rasterio.windows.Window(
                col_off, row_off, col_end - col_off, row_end - row_off
            ),
            numpy.concatenate(rectangle.position_chunks),
        )


def _horizontal_block_runs(block_row, columns, grouped, max_blocks):
    """Build contiguous, budget-capped runs for one native block row."""
    runs = []
    start = 0
    while start < len(columns):
        end = start + 1
        while (
            end < len(columns)
            and columns[end] == columns[end - 1] + 1
            and end - start < max_blocks
        ):
            end += 1
        run_columns = columns[start:end]
        runs.append(
            _BlockRectangle(
                block_row,
                block_row,
                run_columns[0],
                run_columns[-1],
                [grouped[(block_row, column)] for column in run_columns],
            )
        )
        start = end
    return runs


def _plan_oversized_block_windows(
    ii,
    jj,
    positions,
    raster_width,
    raster_height,
    block_height,
    block_width,
    max_pixels,
):
    """Subdivide occupied native blocks which exceed the read budget."""
    tile_width = min(block_width, max_pixels)
    tile_height = max(1, min(block_height, max_pixels // tile_width))
    block_rows = jj[positions] // block_height
    block_columns = ii[positions] // block_width
    row_offsets = (
        block_rows * block_height
        + (jj[positions] % block_height // tile_height) * tile_height
    )
    column_offsets = (
        block_columns * block_width
        + (ii[positions] % block_width // tile_width) * tile_width
    )
    grouped = _group_positions(row_offsets, column_offsets, positions)
    for (row_off, col_off), window_positions in sorted(grouped.items()):
        native_row_end = min(
            (row_off // block_height + 1) * block_height, raster_height
        )
        native_col_end = min((col_off // block_width + 1) * block_width, raster_width)
        yield (
            rasterio.windows.Window(
                col_off,
                row_off,
                min(col_off + tile_width, native_col_end) - col_off,
                min(row_off + tile_height, native_row_end) - row_off,
            ),
            window_positions,
        )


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


def normalise_rasters(rasters) -> pandas.DataFrame:
    """Coerce a raster, a sequence of rasters or a DataFrame to a rasters table

    Ensures "path" and "key" columns, and parses any "bands" values.
    """
    if isinstance(rasters, pandas.DataFrame):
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
        keys = [_format_key(row, colnames) for _, row in df.iterrows()]

        if len(set(keys)) != len(keys):
            # duplicate filename stems - fall back to full paths as keys
            keys = [raster_key(p) for p in df.path]
        df["key"] = keys

    if "bands" in df.columns:
        df["bands"] = df["bands"].apply(parse_bands)
    return df


def parse_bands(value) -> tuple | None:
    """Parse a band numbers value to a tuple of ints

    Accepts an int, a comma-separated string ("1,2,3"), or a list/tuple of
    ints. Returns None for missing values (None or NaN), meaning "all bands".
    """
    if value is None:
        return None
    if isinstance(value, (list, tuple)):
        return tuple(int(b) for b in value)
    if isinstance(value, float):
        if pandas.isna(value):
            return None
        return (int(value),)
    if isinstance(value, str) and not value.strip():
        return None
    if isinstance(value, str):
        return tuple(int(b) for b in value.split(","))
    return (int(value),)
