"""Test expected annual damage and exceedance from simulated event sets"""

import numpy
import pandas
import pytest
import xarray
from numpy.testing import assert_allclose, assert_array_equal

from snail.damages import (
    DamageModel,
    PiecewiseLinearDamageCurve,
    sample_direct_damages,
    sum_by_asset,
    summarise_event_set,
    summarise_samples,
)

EVENTS = ["a", "b", "c", "d"]


@pytest.fixture
def damage():
    return xarray.DataArray([4.0, 3.0, 2.0, 1.0], coords={"event": EVENTS})


@pytest.fixture
def event_year():
    # in another order to damage, with an event which causes no damage
    return xarray.DataArray(
        [7, 9, 7, 3, 1], coords={"event": ["d", "c", "b", "a", "dry"]}, dims="event"
    )


def test_event_set_by_hand(damage, event_year):
    result = summarise_event_set(
        damage, n_years=10, probabilities=[0.1, 0.2, 0.3, 0.4], event_year=event_year
    )

    assert result.ead == 1.0
    # totals: 4 in year 3 (a), 3 + 1 in year 7 (b, d), 2 in year 9 (c), then zero
    assert_array_equal(result.aggregate_exceedance, [4, 4, 2, 0])
    # -10 ln(1 - p) is 1.05, 2.23, 3.57 and 5.11
    assert_array_equal(result.occurrence_exceedance, [4, 3, 2, 0])
    assert_allclose(result.return_period, [10, 5, 10 / 3, 2.5])
    assert result.return_period.dims == ("probability",)


def test_event_set_takes_larger_damage_between_ranks(damage, event_year):
    result = summarise_event_set(
        damage, n_years=10, probabilities=[0.29], event_year=event_year
    )

    # rank 2.9 of the annual totals, and 3.4 of the events
    assert result.aggregate_exceedance.item() == 4
    assert result.occurrence_exceedance.item() == 2


@pytest.mark.parametrize("chunks", [None, {"event": 50, "group": 1}])
def test_event_set_matches_all_simulated_years(chunks):
    rng = numpy.random.default_rng(0)
    n_years, n_event = 1000, 200
    values = rng.lognormal(size=(3, 5, n_event)) * (rng.random((3, 5, n_event)) > 0.3)
    events = rng.permutation(n_event)
    years = rng.integers(0, n_years, n_event)
    probabilities = numpy.array([0.5, 0.1, 0.02, 1 / 150, 0.001])
    totals = numpy.zeros((3, 5, n_years))
    for k, year in enumerate(years):
        totals[..., year] += values[..., k]
    totals = numpy.sort(totals)[..., ::-1]
    ranks = [500, 100, 20, 6, 1]
    damage = xarray.DataArray(
        values, dims=("group", "sample", "event"), coords={"event": events}
    )
    if chunks:
        damage = damage.chunk(chunks)

    result = summarise_event_set(
        damage.transpose("event", "group", "sample"),
        n_years=n_years,
        probabilities=probabilities,
        event_year=xarray.DataArray(years, coords={"event": events}, dims="event"),
    )

    assert bool(result.chunks) == bool(chunks)
    assert_allclose(result.ead, totals.mean(axis=-1))
    assert_allclose(
        result.aggregate_exceedance.transpose("group", "sample", "probability"),
        totals[..., [k - 1 for k in ranks]],
    )


def test_event_set_takes_quantiles_last(event_year):
    rng = numpy.random.default_rng(0)
    damage = xarray.DataArray(
        rng.lognormal(size=(2, 50, 4)),
        dims=("group", "sample", "event"),
        coords={"event": EVENTS},
    )
    options = {"n_years": 10, "probabilities": [0.1, 0.2], "event_year": event_year}

    samples = summarise_event_set(damage, **options)
    result = summarise_event_set(damage, quantiles=[0.05, 0.95], **options)

    xarray.testing.assert_identical(result, summarise_samples(samples, [0.05, 0.95]))
    assert result.aggregate_exceedance.dims == ("group", "probability", "quantile")


def test_event_set_without_years_has_no_aggregate_exceedance(damage):
    result = summarise_event_set(damage, n_years=10, probabilities=[0.1])

    assert set(result.data_vars) == {"ead", "occurrence_exceedance"}


def test_event_set_propagates_nan_to_its_own_sample(event_year):
    damage = xarray.DataArray(
        [[1.0, 2.0, 3.0, numpy.nan], [1.0, 2.0, 3.0, 4.0]],
        dims=("sample", "event"),
        coords={"event": EVENTS},
    )

    result = summarise_event_set(
        damage, n_years=10, probabilities=[0.1, 0.9], event_year=event_year
    )

    for values in result.data_vars.values():
        assert values.isel(sample=0).isnull().all()
        assert values.isel(sample=1).notnull().all()


def test_event_set_with_no_events(event_year):
    damage = xarray.DataArray(
        numpy.zeros((2, 0)), dims=("sample", "event"), coords={"event": []}
    )

    result = summarise_event_set(
        damage, n_years=10, probabilities=[0.1], event_year=event_year
    )

    assert all((values == 0).all() for values in result.data_vars.values())


@pytest.mark.parametrize("probability", [1 / 1500, 0.0001])
def test_event_set_accepts_probabilities_down_to_one_in_n_years(damage, probability):
    result = summarise_event_set(damage, n_years=10_000, probabilities=[probability])

    assert result.sizes["probability"] == 1


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"probabilities": [0.05]}, "cannot be estimated"),
        ({"probabilities": [0.0]}, "greater than 0"),
        ({"probabilities": [1.0]}, "less than 1"),
        ({"probabilities": [0.1, 0.1]}, "unique"),
        ({"n_years": 0}, "greater than 0"),
        ({"n_years": 3}, "4 distinct years"),
        ({"event_dim": "storm"}, "dimension storm"),
        ({"quantiles": [0.5]}, "at least one sample"),
    ],
)
def test_event_set_rejects_invalid_options(damage, event_year, change, message):
    options = {"n_years": 10, "probabilities": [0.5], "event_year": event_year}

    with pytest.raises(ValueError, match=message):
        summarise_event_set(damage, **(options | change))


def test_event_set_rejects_events_without_years(damage, event_year):
    options = {"n_years": 10, "probabilities": [0.1]}

    with pytest.raises(ValueError, match="1 events in damage have no year.*'a'"):
        summarise_event_set(
            damage, event_year=event_year.drop_sel(event="a"), **options
        )
    with pytest.raises(ValueError, match="1 events in damage have no year.*'a'"):
        missing = event_year.where(event_year.event != "a")
        summarise_event_set(damage, event_year=missing, **options)


def test_event_set_needs_unique_event_labels(damage):
    options = {"n_years": 10, "probabilities": [0.1]}

    with pytest.raises(ValueError, match="event labels"):
        summarise_event_set(damage.drop_vars("event"), **options)
    with pytest.raises(ValueError, match="unique event labels"):
        summarise_event_set(damage.assign_coords(event=list("aabc")), **options)


def test_event_set_rejects_negative_damage(damage):
    options = {"n_years": 10, "probabilities": [0.1]}

    with pytest.raises(ValueError, match="non-negative"):
        summarise_event_set(-damage, **options)
    with pytest.raises(ValueError, match="non-negative"):
        summarise_event_set(-damage.chunk(), **options).compute()


def test_wet_pairs_match_a_dense_array_of_events():
    # The pattern documented in docs/source/api/snail.damages.rst
    rng = numpy.random.default_rng(0)
    n_split, n_event = 30, 40
    depth = rng.uniform(0, 3, (n_split, n_event))
    depth[rng.random(depth.shape) > 0.1] = 0
    asset_id = numpy.repeat(numpy.arange(n_split // 3), 3)
    length = rng.random(n_split)
    curves = {
        name: PiecewiseLinearDamageCurve(
            pandas.DataFrame({"intensity": [0.0, 1.0, 3.0], "damage": damage})
        )
        for name, damage in {"a": [0, 0.3, 1.0], "b": [0, 0.5, 0.8]}.items()
    }
    model = DamageModel(
        curves=curves,
        curve_weights={"a": 1, "b": 2},
        cost_mean=10,
        cost_systemic_cv=0.2,
        cost_asset_cv=0.2,
        hazard_cv=0.2,
        eta_sd=0.2,
    )
    options = {"n_samples": 20, "seed": 42, "key_namespace": "roads"}
    dense = sample_direct_damages(
        xarray.Dataset(
            {
                "intensity": (("split", "event_id"), depth),
                "quantity": ("split", length),
            },
            coords={"asset_id": ("split", asset_id), "event_id": range(n_event)},
        ),
        model,
        event_dim="event_id",
        **options,
    ).damage_cost.sum("split")

    split, event = numpy.nonzero(depth)
    pairs = sample_direct_damages(
        xarray.Dataset(
            {
                "intensity": (("split", "event"), depth[split, event][:, None]),
                "quantity": ("split", length[split]),
            },
            coords={
                "asset_id": ("split", asset_id[split]),
                "event_id": ("split", event),
            },
        ),
        model,
        **options,
    )
    by_event = sum_by_asset(pairs.damage_cost.isel(event=0), "event_id")

    dry = numpy.setdiff1d(numpy.arange(n_event), by_event.event_id)
    assert (dense.sel(event_id=dry) == 0).all()
    summaries = [
        summarise_event_set(
            damage,
            event_dim="event_id",
            n_years=100,
            probabilities=[0.02, 0.1, 0.3],
            event_year=xarray.DataArray(
                numpy.arange(n_event) // 2, coords={"event_id": range(n_event)}
            ),
        )
        for damage in (dense, by_event)
    ]
    xarray.testing.assert_allclose(*summaries, rtol=1e-12)
