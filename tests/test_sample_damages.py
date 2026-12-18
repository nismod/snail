"""Test Monte Carlo direct damage sampling"""

import json

import dask
import numpy
import pandas
import pytest
import xarray
from numpy.testing import assert_allclose, assert_array_equal
from scipy.integrate import trapezoid

import snail.damages
from snail.damages import (
    _COUNTER_LOCAL,
    _COUNTER_SYSTEMIC,
    DamageModel,
    PiecewiseLinearDamageCurve,
    _asset_keys,
    _normal_draws,
    _Sampler,
    _uniform_draws,
    curves_from_table,
    expected_annual_damage,
    quantile_column_names,
    sample_direct_damages,
    sum_by_asset,
    summarise_direct_damages,
    summarise_samples,
)

FULL_UNCERTAINTY = {
    "hazard_cv": 0.2,
    "eta_sd": 0.3,
    "cost_asset_cv": 0.3,
    "cost_systemic_cv": 0.2,
}


def _curve(intensity, damage):
    return PiecewiseLinearDamageCurve(
        pandas.DataFrame({"intensity": intensity, "damage": damage})
    )


def _constant_curve(value):
    return _curve([0.0, 1.0], [value, value])


CURVES = {
    "a": _curve([0.0, 1.0, 2.0], [0.0, 0.3, 1.0]),
    "b": _curve([0.0, 1.0, 2.0], [0.0, 0.5, 0.8]),
}
LINEAR = {"linear": _curve([0.0, 10.0], [0.0, 1.0])}


def _model(curves=None, curve_weights=None, cost_mean=10.0, **uncertainty):
    curves = CURVES if curves is None else curves
    if curve_weights is None:
        curve_weights = dict(zip(curves, [1.0, 2.0])) if curves is CURVES else None
        curve_weights = curve_weights or dict.fromkeys(curves, 1.0)
    return DamageModel(
        curves=curves, curve_weights=curve_weights, cost_mean=cost_mean, **uncertainty
    )


def _exposure(intensity, asset_id, quantity, return_periods=None):
    intensity = numpy.asarray(intensity, dtype=float)
    coords = {"asset_id": ("split", list(asset_id))}
    if return_periods is not None:
        coords["return_period"] = ("event", return_periods)
    return xarray.Dataset(
        {
            "intensity": (("split", "event"), intensity),
            "quantity": ("split", numpy.asarray(quantity, dtype=float)),
        },
        coords=coords,
    )


@pytest.fixture
def exposure():
    """Twelve splits of six assets; asset "d" is dry."""
    rng = numpy.random.default_rng(1)
    asset_id = numpy.array(list("aabcccddeeff"))
    intensity = rng.random((len(asset_id), 3)) * 2
    intensity[asset_id == "d"] = 0.0
    intensity[1] = 0.0  # a dry split of an asset with some hazard intensity
    intensity[4, 0] = 0.0
    quantity = rng.random(len(asset_id)) + 0.5
    return _exposure(intensity, asset_id, quantity, [10.0, 100.0, 1000.0])


def _sample(exposure, model=None, n_samples=500, seed=42, **kwargs):
    model = _model(**FULL_UNCERTAINTY) if model is None else model
    return sample_direct_damages(
        exposure, model, n_samples=n_samples, seed=seed, **kwargs
    ).compute()


def test_package_exports_are_defined():
    assert {name for name in snail.__all__ if not hasattr(snail, name)} == set()


def test_curves_from_long_table_keep_point_order_at_repeated_thresholds():
    table = pandas.DataFrame(
        {
            "name": ["a", "b", "a", "a", "a"],
            "x": [1, 1, 0, 1, numpy.nan],
            "y": [0.2, 0.4, 0.0, 0.8, 0.0],
        }
    )
    curves = curves_from_table(
        table, id_column="name", intensity_column="x", damage_column="y"
    )
    assert list(curves) == ["a", "b"]
    assert_allclose(curves["a"].damage_fraction([0, 0.5, 1]), [0, 0.1, 0.8])


def test_quantile_column_names_use_exact_decimal_percentages():
    assert quantile_column_names([0, 0.025, 0.07, 0.5, 1]) == [
        "q_0",
        "q_2.5",
        "q_7",
        "q_50",
        "q_100",
    ]


@pytest.mark.parametrize("knots", [[0.0, 1.0, 1.0, 2.0], [0.0, 0.0, 1.0, 2.0]])
def test_sampled_curve_matches_evaluator_at_repeated_knots(knots):
    curve = _curve(knots, [0.0, 0.2, 0.8, 1.0])
    exposure = _exposure([[0.0, 0.5, 1.0, 1.5, 2.0]], ["a"], [1.0])
    samples = _sample(exposure, _model({"curve": curve}), n_samples=1)
    assert_allclose(
        samples.damage_fraction.isel(sample=0),
        curve.damage_fraction(exposure.intensity.values),
    )


def test_event_dimension_can_be_the_return_period_coordinate(exposure):
    renamed = exposure.swap_dims({"event": "return_period"})
    samples = _sample(renamed, event_dim="return_period")
    reference = _sample(exposure)
    xarray.testing.assert_equal(
        samples.damage_cost, reference.damage_cost.swap_dims({"event": "return_period"})
    )
    xarray.testing.assert_allclose(
        expected_annual_damage(samples.damage_cost, dim="return_period"),
        expected_annual_damage(reference.damage_cost),
    )


def test_key_namespace_changes_local_draws_only(exposure):
    baseline = _sample(exposure, key_namespace="roads")
    rail = _sample(exposure, key_namespace="railway")
    assert not numpy.array_equal(baseline.damage_fraction, rail.damage_fraction)
    assert not numpy.array_equal(baseline.unit_cost, rail.unit_cost)
    assert_array_equal(baseline.asset_id, rail.asset_id)
    assert baseline.attrs["key_namespace"] == "roads"
    xarray.testing.assert_identical(
        baseline.isel(split=[1, 3]),
        _sample(exposure.isel(split=[1, 3]), key_namespace="roads"),
    )

    systemic_model = _model(cost_systemic_cv=0.2)
    assert_array_equal(
        _sample(exposure, systemic_model, key_namespace="roads").damage_cost,
        _sample(exposure, systemic_model, key_namespace="railway").damage_cost,
    )


@pytest.mark.parametrize("chunked", [False, True])
def test_nan_intensity_propagates_through_damage_and_ead(chunked):
    exposure = _exposure([[0, numpy.nan], [1, 2]], ["same", "same"], [1, 1], [10, 100])
    if chunked:
        exposure = exposure.chunk({"split": 1})
    with pytest.raises(ValueError, match="intensity must be finite"):
        _sample(exposure, n_samples=5)
    samples = _sample(exposure, n_samples=5, nan="propagate")
    assert (samples.damage_fraction[0, 0] == 0).all()
    assert numpy.isnan(samples.damage_fraction[0, 1]).all()
    assert numpy.isfinite(samples.unit_cost).all()
    asset = sum_by_asset(samples.damage_cost)
    assert numpy.isfinite(asset.isel(event=0)).all()
    assert numpy.isnan(asset.isel(event=1)).all()
    assert numpy.isnan(summarise_samples(expected_annual_damage(asset))).all()


def test_group_models_preserve_order_and_share_or_separate_systemic_draws():
    source = _exposure([[1], [1], [1], [1]], ["b", "a", "c", "d"], [1, 1, 1, 1])
    source = source.assign_coords(split=["s", "t", "s", "u"])
    source["asset_type"] = ("split", ["rail", "road", "rail", "unknown"])
    rail = _model(LINEAR, cost_systemic_cv=0.4)
    road = _model(LINEAR, cost_mean=20, cost_systemic_cv=0.4)
    models = {"rail": rail, "road": road}
    common = {"models": models, "by": "asset_type", "seed": 1, "n_samples": 50}
    shared = sample_direct_damages(source, **common).compute()
    independent = sample_direct_damages(
        source, **common, systemic_draws="independent"
    ).compute()
    assert_array_equal(shared.split, source.split)
    assert_array_equal(shared.asset_type, source.asset_type)
    assert_array_equal(2 * shared.unit_cost[0], shared.unit_cost[1])
    assert not numpy.array_equal(2 * independent.unit_cost[0], independent.unit_cost[1])
    assert numpy.isnan(independent.damage_cost[3]).all()
    keys = json.loads(independent.attrs["group_systemic_keys"])
    single = _sample(
        source.isel(split=[1]), road, n_samples=50, seed=1, systemic_key=keys["road"]
    )
    assert_array_equal(single.damage_cost, independent.damage_cost.isel(split=[1]))


@pytest.mark.parametrize("all_dry", [False, True])
def test_direct_summaries_match_sample_aggregation(exposure, all_dry):
    if all_dry:
        exposure = exposure.assign(intensity=xarray.zeros_like(exposure.intensity))
    exposure = exposure.assign_coords(split=numpy.arange(100, 112)).chunk({"split": 3})
    samples = _sample(exposure, n_samples=20)
    result = summarise_direct_damages(
        exposure,
        _model(**FULL_UNCERTAINTY),
        seed=42,
        n_samples=20,
        keep_total_samples=True,
    ).compute()
    asset = sum_by_asset(samples.damage_cost).rename(asset_id="asset")
    assert_array_equal(result.split, exposure.split)
    assert_array_equal(result.asset_id, exposure.asset_id)
    assert_array_equal(result.asset, asset.asset)
    assert_allclose(result.split_cost, summarise_samples(samples.damage_cost))
    assert_allclose(result.asset_cost, summarise_samples(asset))
    assert_allclose(result.total_samples, asset.sum("asset", skipna=False))
    assert_allclose(result.asset_ead, summarise_samples(expected_annual_damage(asset)))


def test_group_summaries_keep_dry_groups_and_propagate_unmapped_costs():
    exposure = _exposure([[1], [0], [2]], ["a", "b", "c"], [1, 1, 1], [100])
    exposure["asset_type"] = ("split", ["wet", "dry", "unknown"])
    result = summarise_direct_damages(
        exposure,
        models={"wet": _model(), "dry": _model()},
        by="asset_type",
        seed=42,
        n_samples=5,
        keep_total_samples=True,
    ).compute()
    assert (result.group_cost.sel(model_group="dry") == 0).all()
    assert numpy.isnan(result.group_cost.sel(model_group="unknown")).all()
    assert numpy.isnan(result.total_ead).all()
    assert numpy.isnan(result.total_samples).all()


def test_summaries_keep_dry_rows_when_curve_has_damage_at_zero():
    exposure = _exposure([[0, 0]], ["a"], [1], [10, 100]).swap_dims(
        {"event": "return_period"}
    )
    exposure = exposure.expand_dims(scenario=["base", "future"])
    model = _model({"curve": _constant_curve(0.25)})
    result = summarise_direct_damages(
        exposure, model, seed=42, n_samples=5, event_dim="return_period"
    ).compute()
    assert_array_equal(result.scenario, exposure.scenario)
    assert (result.split_fraction == 0.25).all()
    assert (result.total_ead > 0).all()


def test_missing_scenarios_do_not_send_dry_splits_to_the_sampler(monkeypatch):
    intensity = numpy.zeros((1000, 2))
    intensity[:10, 0] = 1
    exposure = _exposure(intensity, ["a"] * 1000, numpy.ones(1000), [10, 100])
    partial = exposure.copy(deep=True)
    partial.intensity[0, 0] = numpy.nan
    # The dry split contributes unknown cost only for the first event.
    partial.intensity[10, 0] = numpy.nan
    exposure = xarray.concat(
        [exposure, partial, exposure.assign(intensity=exposure.intensity * numpy.nan)],
        dim=xarray.IndexVariable("scenario", ["base", "partial", "missing"]),
        data_vars=["intensity"],
    ).chunk({"split": 20})
    sample = sample_direct_damages

    def track_sizes(active, *args, **kwargs):
        assert active.sizes["split"] == 10
        return sample(active, *args, **kwargs)

    monkeypatch.setattr(snail.damages, "sample_direct_damages", track_sizes)
    result = summarise_direct_damages(
        exposure,
        _model(),
        n_samples=3,
        seed=1,
        nan="propagate",
        keep_total_samples=True,
    ).compute()
    assert numpy.isnan(result.split_cost.sel(scenario="missing")).all()
    assert numpy.isnan(result.total_samples.sel(scenario="missing")).all()
    assert numpy.isnan(result.asset_cost.sel(scenario="partial").isel(event=0)).all()
    assert (result.asset_cost.sel(scenario="partial").isel(event=1) == 0).all()
    assert numpy.isnan(result.asset_ead.sel(scenario="partial")).all()


def test_explicit_zero_group_and_optional_totals():
    exposure = _exposure(
        [[1, 1], [2, numpy.nan], [2, 2]], ["a", "b", "c"], [1, 1, 1], [10, 100]
    ).chunk({"split": 1})
    exposure["asset_type"] = ("split", ["wet", "zero", "unknown"])
    kwargs = {
        "models": {"wet": _model(), "zero": None},
        "by": "asset_type",
        "seed": 42,
        "n_samples": 5,
        "nan": "propagate",
    }
    samples = sample_direct_damages(exposure, **kwargs).compute()
    for name in ("damage_fraction", "damage_cost"):
        assert (samples[name][1, 0] == 0).all()
        assert numpy.isnan(samples[name][1, 1]).all()
    summary = summarise_direct_damages(
        exposure, **kwargs, include_totals=False
    ).compute()
    zero_cost = summary.group_cost.sel(model_group="zero")
    assert (zero_cost.isel(event=0) == 0).all()
    assert numpy.isnan(zero_cost.isel(event=1)).all()
    assert numpy.isnan(summary.group_ead.sel(model_group="zero")).all()
    assert numpy.isnan(summary.group_cost.sel(model_group="unknown")).all()
    assert "total_cost" not in summary


@pytest.mark.parametrize("fn", [sample_direct_damages, summarise_direct_damages])
def test_zero_groups_reject_nan_under_strict_policy(fn):
    exposure = _exposure([[numpy.nan]], ["a"], [1], [10]).chunk()
    exposure["asset_type"] = ("split", ["zero"])
    with pytest.raises(ValueError, match="intensity must be finite"):
        fn(exposure, models={"zero": None}, by="asset_type", seed=1).compute()


def test_returns_lazy_samples_with_documented_dimensions(exposure):
    model = _model(**FULL_UNCERTAINTY)
    lazy = sample_direct_damages(exposure, model, n_samples=500, seed=42)
    for name in ("damage_fraction", "damage_cost", "unit_cost"):
        assert isinstance(lazy[name].data, dask.array.Array)
    samples = lazy.compute()
    assert samples.damage_fraction.dims == ("split", "event", "sample")
    assert samples.damage_cost.dims == ("split", "event", "sample")
    assert samples.unit_cost.dims == ("split", "sample")
    assert samples.damage_cost.shape == (12, 3, 500)
    assert_array_equal(samples.return_period, [10.0, 100.0, 1000.0])
    assert_array_equal(samples.asset_id, exposure.asset_id)
    assert_array_equal(samples.sample, numpy.arange(500))
    assert samples.attrs["seed"] == 42
    assert "systemic_key" not in samples.attrs
    recorded = json.loads(samples.attrs["model"])
    assert recorded["curve_weights"] == pytest.approx({"a": 1 / 3, "b": 2 / 3})
    assert recorded["hazard_cv"] == 0.2
    assert_allclose(
        samples.damage_cost,
        samples.damage_fraction * exposure.quantity * samples.unit_cost,
    )
    assert ((samples.damage_fraction >= 0) & (samples.damage_fraction <= 1)).all()


@pytest.mark.parametrize("n", [1, 2, 7, 1000])
def test_summarise_samples_matches_numpy_quantile(n):
    samples = numpy.random.default_rng(n).lognormal(size=(4, 3, n))
    quantiles = [0.0, 0.05, 0.123, 0.5, 0.95, 1.0]
    expected = numpy.moveaxis(numpy.quantile(samples, quantiles, axis=-1), 0, -1)
    array = xarray.DataArray(samples, dims=("x", "y", "sample"))
    for data in (array, array.chunk(x=1)):
        actual = summarise_samples(data, quantiles)
        assert actual.dims == ("x", "y", "quantile")
        assert_array_equal(actual["quantile"], quantiles)
        assert_allclose(actual, expected, rtol=1e-12)


def test_summarise_samples_propagates_nan():
    samples = xarray.DataArray(
        [[1.0, numpy.nan, 2.0], [1.0, 2.0, 3.0]], dims=("x", "s")
    )
    actual = summarise_samples(samples, [0.5], dim="s")
    assert numpy.isnan(actual[0, 0])
    assert actual[1, 0] == 2.0


def test_draws_depend_only_on_seed_stream_and_key():
    keys = numpy.array([5, 0, 2**63 + 7, 3], dtype=numpy.uint64)
    all_draws = _uniform_draws(11, "cost", keys, 0, 1000)
    assert ((all_draws > 0) & (all_draws < 1)).all()
    subset = _uniform_draws(11, "cost", keys[[3, 0]], 0, 1000)
    assert_array_equal(subset, all_draws[[3, 0]])
    prefix = _uniform_draws(11, "cost", keys, 0, 10)
    assert_array_equal(prefix, all_draws[:, :10])
    assert not (_uniform_draws(12, "cost", keys, 0, 10) == prefix).any()
    assert not (_uniform_draws(11, "hazard", keys, 0, 10) == prefix).any()


@pytest.mark.parametrize(
    "uncertainty",
    [{}, {"hazard_cv": 0.3}, {"eta_sd": 0.4}, FULL_UNCERTAINTY],
)
def test_damage_fractions_follow_model_equations(exposure, uncertainty):
    curves = {
        "a": CURVES["a"],
        "b": _curve([0.0, 0.5], [0.0, 0.6]),  # fewer points, exceeded
        "c": _curve([0.2, 0.7, 1.0, 1.5], [0.4, 0.1, 0.9, 0.3]),  # not monotone
    }
    model = _model(curves, dict.fromkeys(curves, 1.0), **uncertainty)
    actual = _sample(exposure, model, n_samples=200, seed=3).damage_fraction
    # The model's equations in numpy, with the sampler's draws
    sampler = _Sampler(model, 200, 3, None)
    keys = _asset_keys(exposure.asset_id.values)
    x = exposure.intensity.values[:, :, None]
    zeros = numpy.zeros((len(keys), 200))
    z_hazard = sampler._draws("hazard", keys) if "hazard_cv" in uncertainty else zeros
    z_damage = sampler._draws("damage", keys) if "eta_sd" in uncertainty else zeros
    h = numpy.maximum(0.0, x * (1 + model.hazard_cv * z_hazard[:, None, :]))
    h = numpy.broadcast_to(h, actual.shape)
    curve_list = list(curves.values())
    f = numpy.stack(
        [
            curve_list[c].damage_fraction(h[..., j])
            for j, c in enumerate(sampler.choice)
        ],
        axis=-1,
    )
    noise = numpy.exp(model.eta_sd * z_damage - model.eta_sd**2 / 2)[:, None, :]
    expected = numpy.clip(f * noise, 0.0, 1.0)
    assert len(set(sampler.choice)) == 3
    assert_allclose(actual, expected, atol=1e-15)


def test_splits_get_identical_samples_in_subsets_and_any_order(exposure):
    full = _sample(exposure)
    rows = [11, 2, 0, 5, 3, 10, 4]  # assets f, b, a, c in a new order
    part = _sample(exposure.isel(split=rows))
    for name in ("damage_fraction", "damage_cost", "unit_cost"):
        assert_array_equal(part[name], full[name].isel(split=rows))


@pytest.mark.parametrize("chunk_values", [1, 3000, 2**30])
def test_samples_do_not_depend_on_chunks(exposure, monkeypatch, chunk_values):
    reference = _sample(exposure)
    monkeypatch.setattr(snail.damages, "_CHUNK_VALUES", chunk_values)
    lazy = sample_direct_damages(
        exposure, _model(**FULL_UNCERTAINTY), n_samples=500, seed=42
    )
    # Chunks of at least the target size, ending between assets
    sizes = lazy.damage_cost.chunks[0]
    assert min(sizes[:-1], default=12) >= min(12, max(1, chunk_values // 1500))
    ids = exposure.asset_id.values
    assert all(ids[end] != ids[end - 1] for end in numpy.cumsum(sizes)[:-1])
    xarray.testing.assert_identical(lazy.compute(), reference)


def test_total_samples_add_up_across_calls(exposure):
    options = {"systemic_key": 3}
    whole = _sample(exposure, **options).damage_cost.sum("split")
    first = exposure.asset_id.isin(["a", "b", "c"])
    parts = [
        _sample(exposure.where(rows, drop=True), **options).damage_cost.sum("split")
        for rows in (first, ~first)
    ]
    assert_allclose(parts[0] + parts[1], whole, rtol=1e-12)


def test_systemic_key_makes_systemic_draws_independent(exposure):
    model = _model(cost_systemic_cv=0.3)

    def total(**kwargs):
        samples = _sample(exposure, model, **kwargs)
        return samples, samples.damage_cost.sum("split").values

    _, unkeyed = total()
    _, again = total()
    keyed_samples, keyed = total(systemic_key=1)
    _, other = total(systemic_key=2)
    assert_array_equal(unkeyed, again)
    assert keyed_samples.attrs["systemic_key"] == 1
    for a, b in [(unkeyed, keyed), (keyed, other)]:
        assert not numpy.isclose(a, b).all(axis=0).any()
    # With no systemic uncertainty, the key does not affect local draws
    local = _model(curves=LINEAR, cost_asset_cv=0.3, hazard_cv=0.2, eta_sd=0.2)
    a = _sample(exposure, local, systemic_key=1)
    b = _sample(exposure, local, systemic_key=2)
    xarray.testing.assert_equal(a.damage_cost, b.damage_cost)


def test_scenario_dimension_uses_common_random_numbers():
    baseline = numpy.array([[1.0, 2.0], [3.0, 1.5]])
    future = baseline * numpy.array([[2.0, 3.0], [1.5, 2.0]])
    exposure = xarray.Dataset(
        {
            "intensity": (
                ("split", "scenario", "event"),
                numpy.stack([baseline, future], axis=1),
            ),
            "quantity": ("split", [1.0, 1.0]),
        },
        coords={"asset_id": ("split", ["x", "y"]), "scenario": ["base", "future"]},
    )
    model = _model(curves=LINEAR, cost_mean=5.0, cost_asset_cv=0.4, hazard_cv=0.1)
    samples = _sample(exposure, model, n_samples=300)
    assert samples.damage_cost.dims == ("split", "scenario", "event", "sample")
    # Same draws, so each sample scales with the intensity
    base, fut = (
        samples.damage_cost.sel(scenario="base"),
        samples.damage_cost.sel(scenario="future"),
    )
    assert_allclose(fut, base * (future / baseline)[:, :, None], rtol=1e-12)
    # ... and match a separate call per scenario
    for scenario, intensity in [("base", baseline), ("future", future)]:
        alone = _sample(_exposure(intensity, ["x", "y"], [1.0, 1.0]), model, 300)
        assert_array_equal(
            samples.damage_cost.sel(scenario=scenario).values,
            alone.damage_cost.values,
        )


def test_zero_uncertainty_gives_deterministic_values():
    curve = {"c": _curve([0.0, 2.0], [0.0, 1.0])}
    intensity = numpy.array([[0.5, 1.0, 1.5], [1.0, 1.0, 3.0], [0.0, 0.2, 0.4]])
    quantity = numpy.array([2.0, 30.0, 4.0])
    return_periods = numpy.array([2.0, 10.0, 100.0])
    exposure = _exposure(intensity, ["x", "x", "y"], quantity, return_periods)
    samples = _sample(exposure, _model(curves=curve), n_samples=50)
    fraction = numpy.clip(intensity / 2.0, 0, 1)
    split_cost = fraction * quantity[:, None] * 10.0
    asset_cost = numpy.stack([split_cost[:2].sum(axis=0), split_cost[2]])
    assert_allclose(samples.damage_fraction, fraction[..., None].repeat(50, axis=-1))
    assert_allclose(samples.damage_cost, split_cost[..., None].repeat(50, axis=-1))
    asset = sum_by_asset(samples.damage_cost)
    assert_array_equal(asset.asset_id, ["x", "y"])
    assert_allclose(asset, asset_cost[..., None].repeat(50, axis=-1))
    total = samples.damage_cost.sum("split")
    assert_allclose(total[:, 0], asset_cost.sum(axis=0))

    # Independent EAD: damage linear in log(p) between events, constant to p = 0
    def hand_ead(damage):
        p = 1.0 / return_periods
        grid = numpy.geomspace(p.min(), p.max(), 200_001)
        values = numpy.interp(numpy.log(grid), numpy.log(p[::-1]), damage[::-1])
        return trapezoid(values, grid) + p.min() * damage[numpy.argmin(p)]

    for actual, damage in [
        (expected_annual_damage(samples.damage_cost), split_cost),
        (expected_annual_damage(asset), asset_cost),
    ]:
        expected = numpy.array([hand_ead(row) for row in damage])
        assert_allclose(actual, expected[:, None].repeat(50, axis=-1), rtol=1e-8)
    quantiles = summarise_samples(expected_annual_damage(total), (0.0, 1.0))
    assert_allclose(quantiles, hand_ead(asset_cost.sum(axis=0)), rtol=1e-8)


def test_dry_splits_are_exact_zeros_and_do_not_change_others(exposure):
    samples = _sample(exposure)
    dry = (exposure.intensity == 0).all("event")
    assert (samples.damage_cost.where(dry, 0) == 0).all()
    assert (samples.damage_cost[4, 0] == 0).all()
    assert (sum_by_asset(samples.damage_cost).sel(asset_id="d") == 0).all()
    # Without the dry asset, every other sample is unchanged
    wet = exposure.asset_id != "d"
    reduced = _sample(exposure.where(wet, drop=True))
    assert_array_equal(reduced.damage_cost, samples.damage_cost.where(wet, drop=True))


def test_curves_damaging_at_zero_intensity_damage_dry_splits(exposure):
    offset = {"a": CURVES["a"], "b": _curve([0.0, 2.0], [0.1, 0.5])}
    samples = _sample(exposure, _model(curves=offset, curve_weights={"a": 1, "b": 2}))
    dry_asset = sum_by_asset(samples.damage_cost).sel(asset_id="d")
    assert (summarise_samples(dry_asset, [0.95]) > 0).all()


def test_first_samples_do_not_depend_on_n_samples(exposure):
    a = _sample(exposure, n_samples=100)
    b = _sample(exposure, n_samples=300)
    assert_array_equal(a.damage_cost, b.damage_cost.isel(sample=slice(100)))


def test_empty_exposure():
    exposure = _exposure(numpy.zeros((0, 2)), [], [])
    samples = _sample(exposure, n_samples=10)
    assert samples.damage_cost.shape == (0, 2, 10)
    assert (samples.damage_cost.sum("split") == 0).all()


def test_sum_by_asset_matches_numpy_for_dask_and_memory(exposure):
    lazy = sample_direct_damages(exposure, _model(**FULL_UNCERTAINTY), seed=1)
    samples = lazy.compute()
    expected = numpy.stack(
        [
            samples.damage_cost.values[exposure.asset_id.values == asset].sum(axis=0)
            for asset in "abcdef"
        ]
    )
    # Chunking a DataArray also chunks its asset_id coordinate
    chunked = samples.damage_cost.chunk(split=5)
    assert chunked.asset_id.chunks
    for data in (lazy.damage_cost, samples.damage_cost, chunked):
        actual = sum_by_asset(data).compute()
        assert_array_equal(actual.asset_id, list("abcdef"))
        assert_allclose(actual, expected, rtol=1e-12)


def test_curve_draws_are_shared_across_splits():
    exposure = _exposure([[1.0], [1.0]], ["a", "a"], [1.0, 2.0])
    model = _model(
        curves={"low": _constant_curve(0.2), "high": _constant_curve(0.8)},
        curve_weights={"low": 0.6, "high": 0.4},
    )
    asset = sum_by_asset(_sample(exposure, model, n_samples=1000, seed=9).damage_cost)
    actual = summarise_samples(asset, (0.05, 0.5, 0.95)).values[0, 0]
    # 60% low curve, 0.2 * (1 + 2) * 10 = 6; 40% high curve, 0.8 * 3 * 10 = 24
    assert_allclose(actual, [6.0, 6.0, 24.0])


@pytest.mark.parametrize(
    "uncertainty", ["hazard_cv", "eta_sd", "cost_asset_cv", "cost_systemic_cv"]
)
def test_local_draws_are_shared_across_splits(uncertainty):
    model = _model(curves=LINEAR, **{uncertainty: 0.2})
    split = _sample(_exposure([[1.0], [1.0]], ["a", "a"], [1.0, 2.0]), model, 7)
    combined = _sample(_exposure([[1.0]], ["a"], [3.0]), model, 7)
    # Shared per-asset draws make lengths 1 + 2 equivalent to one length-3 split
    assert_allclose(split.damage_cost.sum("split"), combined.damage_cost[0])


def test_curve_draws_are_shared_across_assets():
    exposure = _exposure([[1.0], [1.0]], ["a", "b"], [1.0, 2.0])
    model = _model(
        curves={"low": _constant_curve(0.2), "high": _constant_curve(0.8)},
        curve_weights={"low": 0.5, "high": 0.5},
    )
    cost = _sample(exposure, model, n_samples=50).damage_cost.values[:, 0]
    assert set(numpy.unique(cost[0])) == {2.0, 8.0}  # both curves are chosen
    assert_allclose(cost[1], 2 * cost[0])  # the same curve in each sample


@pytest.mark.parametrize("uncertainty", ["hazard_cv", "eta_sd", "cost_asset_cv"])
def test_local_draws_are_independent_between_assets(uncertainty):
    model = _model(curves=LINEAR, **{uncertainty: 0.2})
    cost = _sample(_exposure([[1.0], [1.0]], ["a", "b"], [1.0, 1.0]), model, 1)
    first, second = cost.damage_cost.values.ravel()
    assert first != pytest.approx(second, rel=1e-12)


def test_draws_are_shared_across_events():
    exposure = _exposure([[1.0, 2.0]], ["a"], [1.0])
    model = _model(
        curves=LINEAR,
        cost_asset_cv=0.2,
        cost_systemic_cv=0.2,
        hazard_cv=0.1,
        eta_sd=0.1,
    )
    cost = _sample(exposure, model, n_samples=10).damage_cost.values[0]
    # Doubling the hazard exactly doubles every sample
    assert_allclose(cost[1], 2.0 * cost[0], rtol=1e-12)


def test_systemic_cost_multipliers_are_shared_across_assets():
    exposure = _exposure([[1.0]] * 3, ["a", "b", "c"], [1.0, 3.0, 2.0])
    curves = {"central": _constant_curve(0.5)}

    def relative_cost(cv):
        samples = _sample(exposure, _model(curves=curves, cost_systemic_cv=cv), 9)
        return (
            samples.damage_cost.values[:, 0]
            / (0.5 * 10.0 * exposure.quantity.values[:, None])
            - 1
        )

    change, doubled = relative_cost(0.05), relative_cost(0.10)
    for row in change:
        assert_allclose(row, change[0], rtol=1e-12)
    # Doubling the CV doubles each relative change when no draw is clamped
    assert_allclose(doubled, 2 * change, rtol=1e-12)
    assert change[0].min() < 0 < change[0].max()


def test_both_cost_stages_are_clamped():
    n = 2000
    model = _model(
        curves={"central": _constant_curve(0.5)},
        cost_mean=1.0,
        cost_systemic_cv=1.0,
        cost_asset_cv=1.0,
    )
    samples = _sample(_exposure([[1.0]], ["a"], [2.0]), model, n_samples=n, seed=0)
    # Reproduce the keyed draws: the systemic draw, and asset a's cost draw
    key = pandas.util.hash_array(numpy.array(["a"]))
    z_system = _normal_draws(
        0, "system", numpy.zeros(1, numpy.uint64), _COUNTER_SYSTEMIC, n
    )[0]
    z_cost = _normal_draws(0, "cost", key, _COUNTER_LOCAL, n)[0]
    both_clamped = numpy.maximum(0.0, numpy.maximum(0.0, 1 + z_system) * (1 + z_cost))
    final_clamped = numpy.maximum(0.0, (1 + z_system) * (1 + z_cost))
    # Damage = 0.5 * 2 * cost
    assert_allclose(samples.damage_cost.values[0, 0], both_clamped)
    assert_allclose(samples.unit_cost.values[0], both_clamped)
    # Two negative factors would otherwise give a positive cost
    assert not numpy.allclose(both_clamped, final_clamped)


@pytest.mark.parametrize(
    "change, message",
    [
        ({"curves": {}}, "curves"),
        ({"curves": {"a": object()}}, "curves"),
        ({"curve_weights": {"a": 1.0}}, "curve_weights keys must match curves"),
        ({"curve_weights": {"a": 0.0, "b": 0.0}}, "positive sum"),
        ({"curve_weights": {"a": 1.0, "b": -1.0}}, "curve_weights"),
        ({"cost_mean": numpy.nan}, "cost_mean"),
        ({"cost_mean": None}, "cost_mean"),
        ({"cost_systemic_cv": -0.1}, "cost_systemic_cv"),
        ({"cost_asset_cv": numpy.inf}, "cost_asset_cv"),
        ({"hazard_cv": -1}, "hazard_cv"),
        ({"eta_sd": None}, "eta_sd"),
    ],
)
def test_damage_model_validates_inputs(change, message):
    arguments = {"curves": CURVES, "curve_weights": {"a": 1, "b": 1}, "cost_mean": 1.0}
    arguments.update(change)
    with pytest.raises(ValueError, match=message):
        DamageModel(**arguments)


def _rename(name, new):
    return lambda e: e.rename_vars({name: new})


@pytest.mark.parametrize(
    "change, message",
    [
        (lambda e: e.drop_vars("quantity"), "exposure must have a quantity"),
        (_rename("intensity", "depth"), "exposure must have a intensity"),
        (lambda e: e.drop_vars("asset_id"), "exposure must have a asset_id"),
        (lambda e: e.rename_dims(event="rp"), "dimensions split and event"),
        (
            lambda e: e.assign(quantity=e.quantity * e.intensity),
            "quantity dimensions",
        ),
        (
            lambda e: e.assign_coords(asset_id=("event", ["a", "b"])),
            "asset_id must have dimension split",
        ),
        (
            lambda e: e.assign(intensity=e.intensity.where(e.intensity > 1)),
            "intensity must be finite and non-negative",
        ),
        (lambda e: e.assign(intensity=-e.intensity), "intensity must be finite"),
        (lambda e: e.assign(quantity=-e.quantity), "quantity must be finite"),
        (
            lambda e: e.assign_coords(asset_id=("split", ["a", None])),
            "asset_id must not be missing",
        ),
        (
            lambda e: e.assign_coords(
                asset_id=("split", numpy.array([1, "1"], dtype=object))
            ),
            "distinct keys",
        ),
    ],
)
def test_sample_direct_damages_validates_exposure(change, message):
    exposure = _exposure([[1.0, 2.0], [0.0, 0.5]], ["a", "b"], [1.0, 2.0])
    with pytest.raises(ValueError, match=message):
        sample_direct_damages(change(exposure), _model(), seed=0)


@pytest.mark.parametrize(
    "change, message",
    [
        ({"n_samples": 0}, "n_samples"),
        ({"n_samples": True}, "n_samples"),
        ({"n_samples": 1.0}, "n_samples"),
        ({"seed": 2**64}, "seed"),
        ({"seed": -1}, "seed"),
        ({"systemic_key": "a"}, "systemic_key"),
        ({"model": {"cost_mean": 1.0}}, "model"),
    ],
)
def test_sample_direct_damages_validates_arguments(change, message):
    arguments = {"model": _model(), "seed": 0} | change
    exposure = _exposure([[1.0]], ["a"], [1.0])
    with pytest.raises(ValueError, match=message):
        sample_direct_damages(exposure, **arguments)


def test_sample_direct_damages_requires_seed():
    with pytest.raises(ValueError, match="seed"):
        sample_direct_damages(_exposure([[1.0]], ["a"], [1.0]), _model())


def test_lazy_values_are_checked_when_computed():
    exposure = _exposure([[1.0], [numpy.nan]], ["a", "b"], [1.0, 1.0]).chunk()
    samples = sample_direct_damages(exposure, _model(), seed=0)
    with pytest.raises(ValueError, match="intensity must be finite"):
        samples.damage_cost.compute()


@pytest.mark.parametrize(
    "call, message",
    [
        (
            lambda: summarise_samples(xarray.DataArray(numpy.zeros((2, 0))), [0.5]),
            "at least one sample",
        ),
        (
            lambda: summarise_samples(
                xarray.DataArray([1.0], dims="sample"), quantiles=[2.0]
            ),
            "quantiles",
        ),
        (
            lambda: summarise_samples(
                xarray.DataArray([1.0], dims="sample"), [0.5, 0.5]
            ),
            "unique",
        ),
        (
            lambda: expected_annual_damage(xarray.DataArray([1.0], dims="event")),
            "return_period coordinate on event",
        ),
        (
            lambda: expected_annual_damage(
                xarray.DataArray(
                    [1.0, 2.0],
                    dims="event",
                    coords={"return_period": ("event", [10.0, 10.0])},
                )
            ),
            "unique",
        ),
        (
            lambda: expected_annual_damage(
                xarray.DataArray(
                    [1.0], dims="event", coords={"return_period": ("event", [0.5])}
                )
            ),
            "return_periods",
        ),
    ],
)
def test_helpers_validate_inputs(call, message):
    with pytest.raises(ValueError, match=message):
        call()
