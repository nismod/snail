Development
===========

Setting up
----------

Clone the repository, with the pybind11 submodule::

    git clone --recurse-submodules git@github.com:nismod/snail.git
    cd snail

Install `uv <https://docs.astral.sh/uv/>`_, then sync the locked dependencies
and install snail as an editable package with the packages for testing, docs,
and tutorials::

    uv sync --all-extras

Alternatively, create and activate a conda environment with snail's
dependencies, then install snail as an editable package with the packages for
testing, docs, and tutorials::

    conda env create -f environment.yml
    conda activate snail-dev
    pip install -e .[dev,docs,tutorials]

Installing builds the C++ extension, :mod:`snail.core.intersections`, so reinstall after
changing it.

On Ubuntu, install the system tools and Python headers needed to build the
extension and the C++ library::

    sudo apt update
    sudo apt install build-essential cmake python3-dev

To run the C++ formatting and lint commands below, also install
``clang-format`` and ``clang-tidy`` from apt::

    sudo apt install clang-format clang-tidy


Tests and formatting
--------------------

Run the tests with coverage::

    pytest --cov=snail --cov-report=term-missing

The test configuration turns ``FutureWarning`` into an error, so that snail
can't call its own deprecated functions. Tests of a deprecated function expect
its warning with :func:`pytest.warns`.

Format and lint the Python code::

    ruff format
    ruff check

Large raster integration checks
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

These tests sample a few cells of large remote rasters and check that snail
reads the same values as a direct read. They need network access, so a plain
``pytest`` run skips them. Run them with::

    SNAIL_TEST_REMOTE_RASTER=1 pytest tests/test_remote_raster_sources.py

They read:

- a GeoTIFF mosaic, through GDAL's GTI driver:
  ``GTI:/vsicurl/https://data.source.coop/rebalance-earth/ea-dem/ea-lidar-fz-dsm-1m-items.parquet``.
  Its index is a Parquet file, which needs GDAL's Parquet driver. The rasterio
  wheels from PyPI don't include it, and the test is skipped without it.
  Install GDAL from conda-forge with ``libgdal-arrow-parquet`` to run it.
- a Zarr store, read anonymously from Google Cloud Storage:
  ``gs://cmip6/CMIP6/CMIP/AS-RCEC/TaiESM1/1pctCO2/r1i1p1f1/Amon/hfls/gn/v20200225/``

Command line examples
~~~~~~~~~~~~~~~~~~~~~

``tests/integration/run_examples.sh`` runs ``snail split`` and ``snail
process`` on the small files beside it. Run it from that directory, and compare
the outputs with a previous version's when changing how features are split or
attributed.


Benchmarks
----------

Results depend on the machine: compare changes in the same environment, on the
same workload.

- ``python scripts/make_benchmark_data.py DIR`` makes synthetic flood depth
  rasters and roads, with dense street grids in towns where many pieces share
  a cell. ``python scripts/benchmark_overlay.py DIR`` times an overlay of them,
  with options for threads, batch size and the memory budget. Pass smaller
  ``--width``, ``--height`` and ``--features`` for a quick run.
- ``python scripts/benchmark_split.py`` times :func:`snail.split <snail.operations.split>` on polygon
  workloads, from a GeoDataFrame.
- ``python scripts/benchmark_raster_reads.py`` reports raster windows read,
  buffer bytes and timings for dense, linear, clustered and sparse layouts of
  cells.
- ``python scripts/benchmark_damages.py`` times direct damage calculations.
- The C++ splitting core, without Python, has its own benchmarks (see below).


The C++ library
---------------

The C++ library in ``extension/src`` splits geometries along grids. Its
dependencies are in ``extension/extern``: pybind11 as a git submodule, and
vendored copies of Catch2, geoarrow and nanoarrow, which
``scripts/vendor_*.py`` regenerate.

Build the library, then run its tests and benchmarks::

    cmake -Bbuild ./extension
    cmake --build build
    ./build/run_tests
    ./build/run_benchmarks

Extend the Catch2 tests in ``extension/tests`` with any change to the library.

Format the C++ code::

    clang-format -i extension/src/*.{cpp,hpp}

Run lints and checks::

    clang-tidy --checks 'cppcoreguidelines-*' extension/src/*.{cpp,hpp}

clang-tidy may need include paths for pybind11 and Python, which vary by
installation. For example, with system C++ headers on Linux::

    clang-tidy --checks 'cppcoreguidelines-*' extension/src/* -- \
        -std=c++17 \
        -I/usr/include/x86_64-linux-gnu/c++/11 \
        -I/usr/include/c++/11 \
        -I$PWD/extension/extern/pybind11/include \
        -I/usr/include/python3.12

How Python calls the C++ library
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

:mod:`snail.core.intersections` is the Python extension module built with
pybind11 and `scikit-build-core
<https://scikit-build-core.readthedocs.io/en/latest/>`_:

- ``extension/src/intersections.cpp`` defines the ``intersections`` module
  with ``PYBIND11_MODULE(intersections, m)``. CMake builds it as the
  ``intersections`` target and installs the extension in ``snail/core``, where
  Python imports it as :mod:`snail.core.intersections`;
- ``extension/src/geoarrow.cpp``, ``geoarrow_arrays.cpp``, ``geometry.cpp``
  and ``operations.cpp`` provide implementation code linked into that module;
- ``pyproject.toml`` lists the build requirements, including pybind11 and
  scikit-build-core.


Building the docs
-----------------

The tutorials are kept in ``tutorials/`` and copied into the docs to build
them::

    cp -r tutorials docs/source/
    cd docs
    make html

The API reference is generated from the docstrings, with a page per module
listed in ``docs/source/api/index.rst``. Add a page there for a new module.

Serve the HTML docs locally::

    python -m http.server -d build/html
