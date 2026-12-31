Changelog
=========

0.7.0 (unreleased)
------------------

snail v0.7 supports overlaying large layers on large rasters in bounded memory,
and simplifies the API.

Added
~~~~~

- :class:`snail.damages.DamageModel` and
  :func:`snail.damages.sample_direct_damages` generate lazy xarray samples
  over asset splits, events and scenario dimensions. Local draws are keyed
  by asset so the same sample can be followed across scenarios.
- :func:`snail.damages.summarise_direct_damages` returns quantiles of split,
  asset, group and total damages from the same samples and skips splits
  with known zero damage before sampling. The damage API also supports
  grouped models, layer namespaces and optional NaN propagation.
- :func:`snail.damages.summarise_event_set` calculates expected annual damage,
  and occurrence and aggregate exceedance, from damage in a simulated event
  set, sample by sample, then optionally takes quantiles.
- :mod:`snail.measurement` measures geometry length and area, calculates
  each split's share of its asset, and checks conservation of split measures.
  :func:`snail.measurement.whole_features` keeps each feature together for
  streaming measurements, and partial asset measures can be summed across
  batches for conservation checks.
- Grouped damage models accept ``None`` for known non-vulnerable types, with
  zero damage at valid intensities and the same NaN policy as other models.
  Pass ``include_totals=False`` to omit cross-group damage totals.
- :func:`snail.split <snail.operations.split>` and :func:`snail.overlay
  <snail.operations.overlay>` split features along grids, and attribute raster
  values, for any geometry type. Given a GeoDataFrame they return a
  GeoDataFrame; given an Arrow stream, Table or vector file path they return a
  lazy :class:`pyarrow.RecordBatchReader`, so inputs can be larger than memory.
- Rasters can be given as paths or URLs, rasterio datasets, xarray DataArrays
  or Datasets (with GeoZarr attributes, and any number of dimensions), or numpy
  or dask arrays; several as a list, a dict of ``{key: raster}`` or a
  DataFrame.
- Raster reads run in several threads (``threads=``). The window size
  budget (``max_raster_memory_mb=``) covers planned read windows across
  threads. Backends can also hold whole decoded blocks or chunks. The
  GDAL block cache is limited to 256 MiB while reading, unless
  ``GDAL_CACHEMAX`` is set.
- :func:`snail.io.write_split_dataset` and :func:`~snail.io.read_split_dataset`
  write and read an overlay as a GeoParquet file of pieces paired with a Zarr
  store of their values. ``snail split`` and ``snail process`` write them with
  ``-z``, ``--id-column`` and ``--coords``. The writer preserves raster variable
  attributes and string dimension labels.
- :class:`snail.sampling.RasterSampler` and :func:`snail.sampling.sample_cells`
  read raster values at given cells.
- ``snail split`` and ``snail process`` take ``--threads``,
  ``--max-raster-memory-mb`` and ``--batch-size``, and stream from input to
  output.
- ``bounded=True`` in :func:`snail.split <snail.operations.split>` cuts lines only
  within a grid's extent.
- :mod:`snail.operations` holds :func:`~snail.operations.split` and
  :func:`~snail.operations.overlay`.
- :meth:`GridDefinition.matches <snail.grid.GridDefinition.matches>` compares
  grids, allowing for rounding in their transforms. Rasters on matching grids
  can be sampled together, and features are split once for all of them.
- :meth:`GridDefinition.to_geozarr_attrs
  <snail.grid.GridDefinition.to_geozarr_attrs>` writes a grid as GeoZarr
  attributes, which can be saved as JSON and read with ``from_geozarr_attrs``.
- :meth:`GridDefinition.cell_centres <snail.grid.GridDefinition.cell_centres>`
  gives the coordinates of cell centres, for any affine transform.
- Helper modules :mod:`snail.grid` (:class:`~snail.grid.GridDefinition`),
  :mod:`snail.rasters` (tables of rasters) and :mod:`snail.tensors` (raster
  value columns in Arrow).

Changed
~~~~~~~

These change results, compared with 0.6:

- Cell index columns are named ``cell_i_{n}`` and ``cell_j_{n}`` for the nth
  grid, including a single grid (this was ``index_i`` and ``index_j`` in 0.6).
  Set the prefix with ``index_prefix=``.
- Each feature's pieces are numbered from zero in a ``split_id`` column (``split``
  in 0.6). With several grids, ``split_id`` numbers a feature's pieces across
  all of them.
- Value columns are named by raster key, without a ``_band_1`` suffix for a
  single band. In a stream, a raster with several bands or other dimensions
  gives one ``fixed_shape_tensor`` column.
- Cells holding a raster's nodata value are null, not the nodata value. Pass
  ``nodata="keep"`` for the values as read.
- The parts of a multi-part line are split separately, and no longer merged
  first where they join - this is up to the caller if it makes sense to first
  merge multi-linestrings where possible.
- A piece's cell comes from the splitter, not the midpoint of its bounding box,
  so a piece lying exactly on a grid line may get a different cell.
- GeoParquet covering columns, such as ``bbox``, are dropped from the splits.
- :class:`~snail.grid.GridDefinition` converts its CRS to a :class:`pyproj.CRS`
  and its transform to six floats, and raises ``ValueError`` if either is
  invalid. Equal grids now have equal hashes, so a GeoTIFF and a GeoZarr array
  on one grid can be sampled together, and are split along once.
- :func:`snail.intersection.aggregate_values_to_grid` reads cell indices from
  ``cell_i_0`` and ``cell_j_0`` by default now; :func:`snail.split
  <snail.operations.split>` used to name them ``index_i`` and ``index_j``.

Removed
~~~~~~~

- ``snail.overlay_raster``, ``snail.overlay_rasters`` and
  ``snail.split_features``: use :func:`snail.overlay <snail.operations.overlay>` and :func:`snail.split <snail.operations.split>`.
- In :mod:`snail.intersection`: ``split_linestrings``, ``split_polygons``,
  ``split_polygons_experimental``, ``split_points``, ``split_geometries``,
  ``split_features_for_rasters``, ``prepare_linestrings``,
  ``prepare_polygons``, ``prepare_points``, ``apply_indices`` and
  ``get_indices``: use :func:`snail.split <snail.operations.split>`. ``get_raster_values_for_splits``:
  use :func:`snail.sampling.sample_cells`. ``generate_grid_boxes``: use
  :func:`shapely.box`.
- In :mod:`snail.io`: ``read_rasters``, ``read_raster_band_data``,
  ``read_raster_metadata``, ``extend_rasters_metadata`` and
  ``band_column_name``: use :func:`snail.overlay <snail.operations.overlay>`,
  :class:`snail.sampling.RasterSampler` or
  :meth:`GridDefinition.from_raster <snail.grid.GridDefinition.from_raster>`.
- ``snail.core.intersections.get_cell_indices`` and its aliases
  ``snail.core.get_cell_indices`` and ``snail.intersection.get_cell_indices``.
  The old function used the midpoint of the geometry's bounding box. Use
  :func:`snail.split <snail.operations.split>` to get the cell of each split piece.
- The ``snail.overlay`` module: import from :mod:`snail.operations`.
- CLI options ``-x/--experimental`` and ``--lazy-rasters``. There is one
  splitter, and rasters are always read in windows.
- ``snail.intersection.GridDefinition``: import
  :class:`snail.grid.GridDefinition` instead.
- ``calculate_direct_damages`` and ``DirectDamageResult`` at the package and
  ``snail.damages`` module levels. Build an exposure dataset with
  ``intensity``, ``quantity`` and ``asset_id`` and call
  :func:`snail.damages.sample_direct_damages` once. Use
  :func:`snail.damages.sum_by_asset` or sum over ``split`` to aggregate samples,
  then call :func:`snail.damages.summarise_samples` for quantiles.
- ``snail.overlay.parse_bands`` moved to :func:`snail.rasters.parse_bands`.
- ``snail.tqdm_standin``, and the ``SNAIL_PROGRESS`` progress bar.
