Overlay guide
=============

This guide introduces the raster-vector overlay operation, which splits vector
features along the grids of a raster or rasters, and adds attributes for each
of the raster values.

Why might you want this? It's kind of the opposite of zonal statistics. With
zonal statistics, you ask for a summary of raster values within a polygon, or
intersecting a line, or at a point. With overlay, you get something like a
vector overlay operation, the result of intersecting two sets of vector
features, but interpreting the raster grid as a graticule of rectangular cells.
This raster-vector overlay could be thought of as creating all of the raster
cell boxes as rectangular vector features, with raster values as attributes, and
doing a spatial join. Conceptually, that's pretty much what we do in ``snail``,
but we avoid a lot of the computational work that would involve.

But why would I be interested in lots of split vector features with attributes
relating to raster grids? Here are a couple of examples:

- flood exposure of a road network, overlaying road lines with a stack
  of return-period flood depth hazard maps, which may share the same grid, so we
  can efficienly split features once and look up depth values across all of the
  maps
- land-cover patches within river basins, overlaying the basins polygons with a
  land-cover raster, digital elevation model, soil class raster - where perhaps
  the rasters are provided on different grids, so each patch may be split
  multiple times to pick up the unique combination of raster classes and
  attribute values

How can I use this? ``snail`` provides two main operations:

- :func:`snail.overlay <snail.operations.overlay>` splits features and attributes
  raster values to each piece.
- :func:`snail.split <snail.operations.split>` just splits.

Every split piece lies within one cell of every grid. It keeps the attributes of the
split feature, and gains:

- ``split_id``, numbering a feature's split pieces from zero;
- ``cell_i_{n}`` and ``cell_j_{n}``, column and row on the nth distinct grid (or
  -1 if it lies outside the grid extent).
- a value column for each raster, named by the raster's key.

Pieces outside a raster, and cells holding the raster's nodata value (or NaN in
a DataArray), have null in the value column by default. Pass ``nodata="keep"``
to keep raster nodata values.


Rasters
-------

A raster can be provided as:

- a file path or URL that rasterio (GDAL) can open;
- an open rasterio dataset;
- an xarray DataArray, in memory or lazily loaded from Zarr or NetCDF, with or
  without dask;

Use :func:`snail.sampling.sample_cells` to sample a numpy or dask array
without a grid.

Give several rasters as:

- a list (keyed by file name stem, or DataArray name)
- a dict of ``{key: raster}``
- an xarray Dataset (keyed by variable name)
- :class:`pandas.DataFrame` with a ``path`` column and optional ``key`` and
  ``bands`` columns

If the default keys repeat, give each raster an explicit key in a dict or
the DataFrame's ``key`` column.

For example::

    import snail

    pieces = snail.overlay(
        features,
        {"rp100": "flood_rp100.tif", "rp1000": "flood_rp1000.tif"},
    )

Features are split along each distinct grid once, so rasters that share a grid
don't require repeated work. Grids that differ only by rounding in their
transforms count as one.

A DataArray's grid comes from its GeoZarr ``spatial:`` and ``proj:`` attributes
if it has them, or else from its x and y coordinates and CRS.

Other dimensions are kept: a flood depth DataArray with ``rp`` and ``epoch``
dimensions gives a value for each pair.

Select multiple bands of a raster file with ``bands=[1, 2]``, or default to
using all.


GeoDataFrames and streams
-------------------------

Given a :class:`geopandas.GeoDataFrame`, :func:`snail.overlay
<snail.operations.overlay>` returns a GeoDataFrame. Each piece keeps its feature's
index label. A raster with dimensions besides its spatial ones gives a column
for each element, named ``{key}_{dim}_{label}``: ``depth_band_2``, or
``depth_rp_100_epoch_2050``.

Given an Arrow stream (a :class:`pyarrow.RecordBatchReader` or Table) or a path
to a vector file, :func:`snail.overlay <snail.operations.overlay>` returns a
:class:`pyarrow.RecordBatchReader` instead. Nothing is read, split or sampled
until the reader's batches are read, and only a few batches are held at a time,
so the input can be larger than memory.

In a stream, each raster's values are returned in a single column: either a
plain column for a raster with no other dimensions, or else a
``fixed_shape_tensor`` column whose field metadata holds the labels along each
dimension (see :mod:`snail.tensors`).

Use a GeoDataFrame when the features and their pieces fit comfortably in memory,
and a stream otherwise::

    from snail.io import write_feature_batches

    reader = snail.overlay("roads.parquet", rasters, threads=4)
    write_feature_batches(reader, "pieces.parquet")

or work through the batches yourself::

    for batch in snail.overlay("roads.parquet", rasters):
        ...

To read a GeoParquet file selectively, pass a reader of the batches you want::

    import pyarrow
    import pyarrow.parquet

    source = pyarrow.parquet.ParquetFile("roads.parquet")
    batches = pyarrow.RecordBatchReader.from_batches(
        source.schema_arrow, source.iter_batches(row_groups=[56, 57])
    )
    reader = snail.overlay(batches, rasters)

A stream needs one GeoArrow geometry column, native or WKB. GeoParquet covering
columns, such as ``bbox``, are dropped from the pieces, as they would describe
the feature, not the piece.


Making large overlays fast
--------------------------

Almost all the time of a large overlay currently goes to reading rasters: GDAL
decodes whole blocks (typically 256 or 512 cells square), and decompressing them
costs more than splitting. ``snail`` reads each batch's pieces together, decoding
only the blocks that hold a piece. A fast overlay decodes each block as few
times as it can, on as many threads as help.

For scale: 40,000 roads in Kenya, split into 1.3 million pieces on a 1 arcsecond
grid and attributed six LZW-compressed flood depth GeoTIFFs, take about 100 s
with one thread, 50 s with four and 40 s with eight.

Sort features spatially
~~~~~~~~~~~~~~~~~~~~~~~

Each batch decodes the raster blocks that its split pieces intersect. If
neighbouring features are in the same batch, not many blocks will be decoded
more than once; if features are in random order, every batch spans the whole
raster, and each block is decoded repeatedly for every batch that touches it.

Sort a layer along a space-filling curve before overlaying it, and write it
to GeoParquet in that order::

    features = features.iloc[features.hilbert_distance().argsort()]
    features.to_parquet("roads.parquet")

In the example above, Hilbert-sorted features meant each block was decoded 1.1
times on average.

Batch size
~~~~~~~~~~

``batch_size`` (default 65,536) is the number of vector features read at a time,
and the number of pieces targeted in each output batch. A feature's pieces are
not divided between batches, so one large feature could exceed the target.

Bigger vector feature batches decode a raster block less frequently, where
batches would otherwise share it, and they hold more pieces and values in memory
at once. With spatially sorted features the default seems to be a good balance,
but consider tuning batch size for your use case.

Threads and the memory budget
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

``threads`` sets how many threads read raster windows. The default is half the
CPUs, between 1 and 4. Each thread opens its own handle on a raster file, so
decoding runs in parallel. More threads help until the disk, network or CPUs are
saturated: in the example above, 8 threads took 40 s and 16 threads was not
faster.

Each thread's handles cost memory of their own. A handle on a large tiled
GeoTIFF holds the file's index of tiles, about 16 bytes a tile: 40 MiB for a
1 arcsecond global raster in 512-cell tiles. With six such rasters, each thread
added 250 MB to peak memory.

``max_raster_memory_mb`` (default 256) caps the total size of the planned
windows returned by raster reads across all threads. A backend may decode
larger blocks or chunks to assemble a window. For example, a Dask window
covering part of one chunk can still require the entire chunk in memory.
Changing the budget from 64 to 4,096 MiB made no difference to the example
above.

Reads are planned in windows that fit the memory budget: the tight window around
a batch's pieces if at least half its blocks hold a piece, or else only the
occupied blocks, merged into rectangles.

The GDAL cache
~~~~~~~~~~~~~~

GDAL keeps recently decoded blocks in its block cache, separate from snail's
read buffers. While it reads, snail limits that cache to 256 MiB, unless you
set ``GDAL_CACHEMAX`` yourself. GDAL's own default is 5% of the machine's
memory, which may be several gigabytes held per process.

Peak memory is roughly the read budget, plus the GDAL cache, plus each
thread's raster handles, plus a few batches of features and pieces.


Remote rasters
--------------

Rasters are opened by GDAL if you provide a path, so anything GDAL can read
should work:

- a cloud-optimised GeoTIFF over HTTP: ``"https://example.com/depth.tif"`` or
  ``"/vsicurl/https://..."``, or in object storage: ``"s3://bucket/depth.tif"``;
- a mosaic of many GeoTIFFs, through GDAL's GTI driver:
  ``"GTI:/vsicurl/https://.../index.parquet"``. A GTI index in GeoParquet needs
  GDAL's Parquet driver, which the rasterio wheels from PyPI don't include.
  Install GDAL from conda-forge with ``libgdal-arrow-parquet`` to read one.

Open a Zarr store with xarray, and pass the DataArray or Dataset::

    import xarray

    flood = xarray.open_zarr("s3://bucket/flood.zarr")
    pieces = snail.overlay(features, flood)  # a raster per variable

Remote reads are slower than local ones, and more threads help hide the wait.


.. _overlay-writing-results:

Writing results
---------------

The simplest way to write a stream is a batch at a time with
:func:`snail.io.write_feature_batches`, to GeoParquet or any vector format that
GDAL writes. However, this flattens tensor columns (which hold usefully indexed
values, maybe along multiple dimensions) into a column per element. This can be
great if you want to pass over to GIS or tabular- / vector-oriented way of
working, but it can lead to a lot of column-name-munging (because each column
name is encoding some metadata about the raster, for example "return_period_5"
in our example with flood maps) or very long tidy tables (because with an extra
column for "return_period", each split piece would get multiple rows, one per
overlaid raster).

How can we avoid this and keep multidimensional data multidimensional? As just
explained, rasters with dimensions other than their spatial ones can give many
values per piece.

Write the pieces as a GeoParquet file paired with a Zarr store of their values::

    from snail.io import read_split_dataset, write_split_dataset

    write_split_dataset(
        snail.overlay("assets.parquet", xarray.open_zarr("flood.zarr")),
        "pieces.parquet",
        "values.zarr",
        id_column="asset_id",
    )
    pieces, values = read_split_dataset("pieces.parquet")

The geoparquet file holds the pieces' geometry and attributes, a row per piece.

The zarr store holds a variable per raster, with dimensions ``(split, *dims)``,
row-aligned with the file: the nth piece in the file is ``split = n`` in the
store. The ``split`` dimension is labelled by ``id_column``, if given,
``split_id`` and the raster cell indices, so values can be grouped by feature
without reading the file. Pass ``coords=`` to label it by other columns too, such as an asset type
that might later be used to select damage curves.

Each file records the other's path in their metadata, and
:func:`~snail.io.read_split_dataset` checks that the two were written together.


Splitting alone
---------------

:func:`snail.split <snail.operations.split>` takes a :class:`~snail.grid.GridDefinition`, or a list of
them, in place of rasters::

    from snail.grid import GridDefinition

    grid = GridDefinition.from_raster("flood_rp100.tif")
    pieces = snail.split(features, grid)

Make a grid with :meth:`~snail.grid.GridDefinition.from_extent`, from a rasterio
dataset or a DataArray, or from its CRS, shape and affine transform.

The time to split depends on the features and the cells they cross, not on the
size of the grid. There is no need to cut a continental grid down to a window
around the features, and cell indices are always those of the whole grid.

Pass ``bounded=True`` to cut lines only within the grid's extent, leaving any
part outside it whole.

To call the lower-level splitters directly, see :doc:`splitting`.
