<p align="center">
<a href="https://github.com/nismod/snail/tree/main/tutorials">Tutorials</a> |
<a href="https://github.com/nismod/snail/issues">Issues</a>
</p>

<p align="center">
<img src="./images/snail.svg" alt="snail" />
</p>

[![PyPI version](https://img.shields.io/pypi/v/nismod-snail.svg)](https://pypi.org/project/nismod-snail/)
[![Build](https://github.com/nismod/snail/actions/workflows/build.yml/badge.svg)](https://github.com/nismod/snail/actions/workflows/build.yml)
[![License](https://img.shields.io/pypi/l/nismod-snail.svg)](https://opensource.org/licenses/MIT)

# 🤔 What is this?

This is a Python package to help with analysis of the potential impacts of
climate hazards and other perils on infrastructure networks.

## Installation

Install using pip:

    pip install nismod-snail

This should bring all essential dependencies with it.

If any of these cause difficulties, try using a
[conda](https://docs.conda.io/en/latest/miniconda.html) environment:

    conda env create -n snail_env \
        python=3.13 geopandas shapely rasterio python-igraph
    conda activate snail_env
    pip install nismod-snail

If all worked okay, you should be able to run python and import snail:

    $ python
    >>> import snail
    >>> help(snail)
    Help on package snail:

    NAME
        snail - snail - the spatial networks impact assessment library

## Using snail

`snail.overlay` splits vector features (points, lines or polygons) along the
cells of raster grids, and attributes each piece the raster values of its cell:

```python
>>> import geopandas
>>> import snail

>>> features = geopandas.read_file("roads.gpkg")
>>> pieces = snail.overlay(
...     features, {"rp100": "flood_rp100.tif", "rp1000": "flood_rp1000.tif"}
... )
>>> pieces[["split_id", "cell_i_0", "cell_j_0", "rp100", "rp1000"]]
```

Each piece keeps its feature's columns and index label, and gains a `split_id`
numbering its feature's pieces, its cell in `cell_i_0` and `cell_j_0`, and a
column of values per raster. Pieces in nodata cells, or outside a raster, have
null values.

`snail.split` splits features along a `snail.GridDefinition` without reading
any values:

```python
>>> grid = snail.GridDefinition.from_raster("flood_rp100.tif")
>>> pieces = snail.split(features, grid)
```

Rasters can be paths or URLs, rasterio datasets, or xarray DataArrays and
Datasets with any number of dimensions. Given a path to a vector file or an
Arrow stream instead of a GeoDataFrame, both functions return a lazy
`pyarrow.RecordBatchReader`, to overlay layers larger than memory. Raster reads
run in several threads within a memory budget, and results can be written as a
GeoParquet file of pieces paired with a Zarr store of their values.

The same works from the command line:

```bash
snail split --features roads.gpkg --raster flood_rp100.tif --attribute \
    --output pieces.parquet
snail process --features features.csv --rasters rasters.csv
```

See the [documentation](https://nismod.github.io/snail/) for the overlay guide,
the command line, tutorials and the API reference, and the
[changelog](CHANGELOG.rst) for what changed between versions.

## Damage curve library

`snail.damage_library` bundles a curated set of infrastructure damage curves
from [Nirandjan et al. (2023)](https://doi.org/10.5281/zenodo.10203846)
under the terms of the Creative Commons Attribution 4.0 license. The data are
installed alongside the package, so no extra download step is required.

```python
>>> from snail import damage_library
>>> damage_library.available_curves(hazard="flood").head()["curve_id"].tolist()
['F1.1', 'F1.2', 'F1.3', 'F1.4', 'F1.5']
>>> metadata = damage_library.get_metadata("F1.1")
>>> metadata.exposed_element
'Small power plants, capacity <100 MW'
>>> curve = damage_library.load_curve("F1.1")
>>> curve.damage_fraction([0.0, 0.5, 1.0])
array([0.     , 0.410105, 0.82021 ])
```

## Development

See [Development](https://nismod.github.io/snail/development.html) in the
documentation, or `docs/source/development.rst`, to set up, test and benchmark
snail and its C++ library.

## Acknowledgments

> MIT License
>
> Copyright (c) 2020-23 Tom Russell and all [snail contributors](https://github.com/nismod/snail/graphs/contributors)

This library is developed by researchers in the [Oxford Programme for Sustainable
Infrastructure Systems](https://opsis.eci.ox.ac.uk/) at the University of Oxford,
funded by multiple research projects.

This research received funding from the FCDO Climate Compatible Growth Programme.
The views expressed here do not necessarily reflect the UK government's official
policies.
