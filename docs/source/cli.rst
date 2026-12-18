Command line
============

Installing snail installs a ``snail`` command, which splits vector files along
grids and attributes raster values, streaming batches from input to output.
Run ``snail split --help`` or ``snail process --help`` for every option.


Split one layer: ``snail split``
--------------------------------

Split features along a grid given by its affine transform, width and height::

    snail split \
        --features input.shp \
        --transform 1 0 -180 0 -1 90 \
        --width 360 \
        --height 180 \
        --output split.gpkg

Split features along a raster's grid, and with ``--attribute``, add its values
to each piece::

    snail split \
        --features lines.geojson \
        --raster gridded_data.tif \
        --attribute \
        --output split_lines_with_raster_values.parquet

Input features can be in any vector format that geopandas reads (GeoPackage,
Shapefile, GeoJSON, GeoParquet...). The output format follows the output file's
extension: ``.parquet``, ``.geoparquet`` or ``.gpq`` for GeoParquet. Pick a
layer of a multi-layer file with ``--layer NAME``, or split every layer with
``--all-layers``, writing each to a layer of a GeoPackage.

Values are attributed in a column named by ``--column`` (default: the raster's
file name stem).

Select bands with ``--band 1 2`` (default: all bands).

Several bands give a column per band, named ``{column}_band_{n}``.


Split many layers on many rasters: ``snail process``
----------------------------------------------------

``snail process`` splits every vector layer along the grid of every raster,
and attributes every raster's values, writing one output per layer::

    snail process -fs features.csv -rs rasters.csv

Each CSV has a ``path`` column, relative to ``--directory`` if given.

Optional columns in the features CSV:

- ``layer``: the layer to read from a multi-layer file, or ``*`` for every
  layer, each written to its own output.
- ``output_path``: where to write the pieces, in the format its extension
  gives. By default, ``{features_stem}_{layer}__{rasters_csv_stem}.parquet``
  beside the input (without ``_{layer}`` if no layer is given).

Optional columns in the rasters CSV:

- ``bands``: band numbers to attribute, such as ``1`` or ``"1,2,3"`` (default:
  all bands).
- ``key``: the output column name. Several bands give a column per band, named
  ``{key}_band_{n}``. By default, the key is made from the CSV's other columns
  (a ``hazard`` column holding ``flood`` gives ``hazard:flood``), or else from
  the raster's file name.


Paired GeoParquet and Zarr output
---------------------------------

With ``-z``, values go to a Zarr store beside a GeoParquet output, which holds
the pieces (see :ref:`writing results <overlay-writing-results>`)::

    snail split -f assets.gpkg -r flood.tif -a \
        -o pieces.parquet -z values.zarr --id-column asset_id

    snail process -fs features.csv -rs rasters.csv -z --id-column asset_id

``snail process -z`` specifies the output zarr store, with a ``.zarr`` extension.

``--id-column`` specifies an id column used to refer to each feature; without it,
split pieces are only labelled by ``split_id`` and cell indices.

``--coords`` specifies additional columns from the features to include in the zarr
store as coordinates along the split dimension.


Performance options
-------------------

Both commands take:

- ``--threads``: threads reading raster windows (default: half the CPUs,
  between 1 and 4);
- ``--max-raster-memory-mb``: total size of planned raster read windows across
  threads (default: 256 MiB);
- ``--batch-size``: features read at a time, and pieces targeted per batch
  (default: 65,536). A feature's pieces stay in one batch, so one large
  feature can exceed it.

See :doc:`overlay` for how to choose them, and for the GDAL cache, which snail
limits to 256 MiB unless ``GDAL_CACHEMAX`` is set.


The grid transform
------------------

The six numbers of ``--transform`` map a cell's column and row ``(i, j)`` to
coordinates ``(x, y)`` in the CRS of the input and output files. They are the
first two rows of a 3 × 3 matrix:

.. code-block:: text

    | x |   | a  b  c | | i |
    | y | = | d  e  f | | j |
    | 1 |   | 0  0  1 | | 1 |

Without shear or rotation, ``a`` and ``e`` are the cell width and height (``e``
is negative for a grid whose rows run north to south), and ``c`` and ``f`` are
the coordinates of the grid's top-left corner:

.. code-block:: text

    | x_scale 0       x_offset |
    | 0       y_scale y_offset |
    | 0       0       1        |

See `affine <https://github.com/rasterio/affine#usage>`_ and the `GDAL raster
data model <https://gdal.org/user/raster_data_model.html#affine-geotransform>`_.
