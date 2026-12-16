==========================================
spatial networks impact assessment library
==========================================

.. raw:: html

    <div align="center">

.. image:: ../../images/snail.svg
    :alt: snail

.. raw:: html

    </div>


snail is a Python package to help with analysis of the potential impacts of
climate hazards on infrastructure networks.

.. image:: https://img.shields.io/badge/github-snail-brightgreen.svg
    :target: https://github.com/nismod/snail/
    :alt: snail on github

.. image:: https://img.shields.io/pypi/l/nismod-snail.svg
    :target: https://opensource.org/licenses/MIT
    :alt: License

.. image:: https://github.com/nismod/snail/actions/workflows/build.yml/badge.svg
    :target: https://github.com/nismod/snail/actions/workflows/build.yml
    :alt: Build

.. image:: https://img.shields.io/pypi/v/nismod-snail.svg
    :target: https://pypi.org/project/nismod-snail/
    :alt: PyPI version


Installation
------------

Install using pip::

    pip install nismod-snail

This should bring all dependencies with it. If any of these cause difficulties,
try using a `micromamba
<https://mamba.readthedocs.io/en/latest/user_guide/micromamba.html>`_
environment::

    micromamba env create -n snail \
        python=3.13 geopandas shapely rasterio python-igraph
    micromamba activate snail
    pip install nismod-snail

If all worked okay, you should be able to run python and import snail::

    $ python
    >>> import snail
    >>> help(snail)
    Help on package snail:

    NAME
        snail - snail - the spatial networks impact assessment library


Using snail
-----------

:func:`snail.overlay <snail.operations.overlay>` splits vector features (points, lines or polygons) along
the cells of raster grids, and attributes each piece the raster values of its
cell::

    >>> import geopandas
    >>> import snail

    >>> features = geopandas.read_file("roads.gpkg")
    >>> pieces = snail.overlay(
    ...     features, {"rp100": "flood_rp100.tif", "rp1000": "flood_rp1000.tif"}
    ... )

Each piece keeps its feature's columns and index label, and gains a
``split_id`` numbering its feature's pieces, its cell in ``cell_i_0`` and
``cell_j_0``, and a column of values per raster. :func:`snail.split <snail.operations.split>` splits
features along a :class:`~snail.grid.GridDefinition` without reading any
values.

Rasters can be paths or URLs, rasterio datasets, or xarray DataArrays and
Datasets with any number of dimensions. Given a vector file or an Arrow stream,
both functions return a lazy :class:`pyarrow.RecordBatchReader`, to overlay
layers larger than memory. The :doc:`overlay` explains how, and how to make
large overlays fast. The ``snail`` command does the same from the
:doc:`command line <cli>`.


Contents
--------

.. toctree::
    :maxdepth: 2

    setup
    overlay
    cli
    Tutorials <tutorials>
    Splitting <splitting>

.. toctree::
    :maxdepth: 3

    Reference <api/index>

.. toctree::
    :maxdepth: 1

    development
    changelog
    License <license>


Indices and tables
------------------

* :ref:`genindex`
* :ref:`modindex`
* :ref:`search`
