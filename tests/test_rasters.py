import numpy as np
import pandas as pd
import pytest
import rioxarray  # noqa: F401  # registers the .rio accessor
import xarray as xr

from snail.rasters import normalise_rasters, parse_bands
from snail.sampling import RasterSampler


def _layer(name):
    return xr.DataArray(
        np.zeros((2, 3), dtype=np.float32),
        dims=("y", "x"),
        coords={"y": [1.5, 0.5], "x": [0.5, 1.5, 2.5]},
        name=name,
    ).rio.write_crs("EPSG:4326")


def test_parse_bands():
    assert parse_bands("1,2,3") == (1, 2, 3)
    assert parse_bands("1") == (1,)
    assert parse_bands(2) == (2,)
    assert parse_bands(2.0) == (2,)
    assert parse_bands([1, 2]) == (1, 2)
    assert parse_bands((1, 2)) == (1, 2)
    assert parse_bands(None) is None
    assert parse_bands(float("nan")) is None
    assert parse_bands("") is None


def test_every_form_gives_a_row_per_raster(two_band_raster):
    one = normalise_rasters(two_band_raster)
    several = normalise_rasters([two_band_raster, _layer("depth")])
    keyed = normalise_rasters({"a": two_band_raster, "b": _layer("depth")})

    assert one["key"].tolist() == ["two_band"]
    assert several["key"].tolist() == ["two_band", "depth"]
    assert keyed["key"].tolist() == ["a", "b"]
    assert isinstance(keyed["path"].iloc[1], xr.DataArray)


def test_dataset_variables_keep_its_geozarr_attributes():
    dataset = xr.Dataset({"depth": _layer("depth"), "speed": _layer("speed")})
    dataset.attrs = {"proj:code": "EPSG:4326", "title": "not copied"}

    table = normalise_rasters(dataset)

    assert table["key"].tolist() == ["depth", "speed"]
    assert table["path"].iloc[0].attrs == {"proj:code": "EPSG:4326"}


def test_bands_fill_rows_without_their_own(two_band_raster):
    table = pd.DataFrame(
        {"path": [two_band_raster] * 2, "key": ["own", "default"], "bands": ["1", None]}
    )

    assert normalise_rasters(table, bands=[2])["bands"].tolist() == [(1,), (2,)]


def test_keys_must_be_unique(two_band_raster):
    with pytest.raises(ValueError, match="repeated: \\['x'\\]"):
        normalise_rasters(
            pd.DataFrame({"path": [two_band_raster] * 2, "key": ["x", "x"]})
        )
    with pytest.raises(ValueError, match="'path' column"):
        normalise_rasters(pd.DataFrame({"key": ["x"]}))


def test_duplicate_default_keys_require_explicit_keys():
    with pytest.raises(ValueError, match="Supply explicit, unique keys"):
        normalise_rasters(["a/depth.tif", "b/depth.tif"])


def test_sampler_takes_the_same_forms():
    dataset = xr.Dataset({"depth": _layer("depth"), "speed": _layer("speed")})

    with RasterSampler(dataset) as sampler:
        assert sampler.keys == ["depth", "speed"]
    with RasterSampler({"flood": _layer("depth")}) as sampler:
        assert sampler.keys == ["flood"]
