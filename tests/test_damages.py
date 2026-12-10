"""Test damage assessment"""

import os
from itertools import pairwise

import numpy
import pandas
import pytest
import xarray
from numpy.testing import assert_allclose
from scipy.integrate import trapezoid

from snail.damages import (
    DamageCurve,
    PiecewiseLinearDamageCurve,
    expected_annual_damage,
)


def _integrate_ead_samples(sampled_damage_by_case, return_periods):
    """EAD samples from damage samples and return periods keyed by case."""
    damage = xarray.DataArray(
        numpy.column_stack([sampled_damage_by_case[case] for case in return_periods]),
        dims=("sample", "event"),
        coords={"return_period": ("event", list(return_periods.values()))},
    )
    return expected_annual_damage(damage).values


@pytest.fixture
def curve():
    curve_data = pandas.DataFrame(
        {"intensity": [0.0, 10, 20, 30], "damage": [0, 0.1, 0.2, 1.0]}
    )
    return PiecewiseLinearDamageCurve(curve_data)


def test_linear_curve(curve):
    # check inheritance
    assert isinstance(curve, DamageCurve)


def test_equality(curve):
    curve_copy = PiecewiseLinearDamageCurve(
        pandas.DataFrame(
            {
                "intensity": [0.0, 10, 20, 30],
                "damage": [0, 0.1, 0.2, 1.0],
            }
        )
    )
    assert curve == curve_copy


def test_read_csv(curve):
    fname = os.path.join(
        os.path.dirname(__file__),
        "integration",
        "piecewise-linear-damage-curve.csv",
    )
    curve_from_file = PiecewiseLinearDamageCurve.from_csv(fname)
    assert curve == curve_from_file


def test_read_csv_arguments():
    fname = os.path.join(
        os.path.dirname(__file__),
        "integration",
        "paved-road-flood-depth-damage.csv",
    )
    actual = PiecewiseLinearDamageCurve.from_csv(
        fname,
        intensity_col="inundation_depth_(m)",
        damage_col="road_unpaved",
        sep="\t",
    )
    expected = PiecewiseLinearDamageCurve(
        pandas.DataFrame(
            {
                "intensity": [0, 1, 2, 3, 4, 5],
                "damage": [0, 0.28, 0.46, 0.64, 0.82, 1],
            }
        )
    )
    assert actual == expected


def test_read_excel(curve):
    fname = os.path.join(
        os.path.dirname(__file__),
        "integration",
        "piecewise-linear-damage-curve.xlsx",
    )
    curve_from_file = PiecewiseLinearDamageCurve.from_excel(fname)
    assert curve == curve_from_file


def test_read_excel_arguments():
    fname = os.path.join(
        os.path.dirname(__file__),
        "integration",
        "paved-road-flood-depth-damage.xlsx",
    )
    actual = PiecewiseLinearDamageCurve.from_excel(
        fname,
        sheet_name="flood",
        intensity_col="inundation_depth_(m)",
        damage_col="road_unpaved",
    )
    expected = PiecewiseLinearDamageCurve(
        pandas.DataFrame(
            {
                "intensity": [0, 1, 2, 3, 4, 5],
                "damage": [0, 0.28, 0.46, 0.64, 0.82, 1],
            }
        )
    )
    assert actual == expected


def test_linear_curve_pass_through(curve):
    # check specified intensities give specified damages
    assert_allclose(curve.damage_fraction(curve.intensity), curve.damage)


def test_linear_curve_interpolation(curve):
    # sense-check interpolation
    intensities = numpy.array([5, 15, 25])
    expected = numpy.array([0.05, 0.15, 0.6])
    actual = curve.damage_fraction(intensities)
    assert_allclose(actual, expected)


def test_linear_curve_out_of_bounds(curve):
    # sense-check out-of-bounds
    intensities = numpy.array(
        [-numpy.inf, -999, -0.0, 0, 30, 999, numpy.inf, numpy.nan]
    )
    expected = numpy.array([0, 0, 0, 0, 1, 1, 1, numpy.nan])
    actual = curve.damage_fraction(intensities)
    assert_allclose(actual, expected)


def test_linear_curve_translate_y(curve):
    increased = curve.translate_y(0.1)
    expected = numpy.array([0.1, 0.2, 0.3, 1.0, 1.0])
    assert_allclose(increased.damage, expected)

    expected = numpy.array([0, 10, 20, 28.75, 30])
    assert_allclose(increased.intensity, expected)


def test_linear_curve_translate_y_down(curve):
    decreased = curve.translate_y(-0.1)
    expected = numpy.array([0, 0, 0.1, 0.9])
    assert_allclose(decreased.damage, expected)

    expected = numpy.array([0, 10, 20, 30])
    assert_allclose(decreased.intensity, expected)


def test_linear_curve_scale_y(curve):
    increased = curve.scale_y(2)
    expected = numpy.array([0, 0.2, 0.4, 1.0, 1.0])
    assert_allclose(increased.damage, expected)

    expected = numpy.array([0, 10, 20, 23.75, 30])
    assert_allclose(increased.intensity, expected)


def test_linear_curve_scale_y_down(curve):
    decreased = curve.scale_y(0.1)
    expected = numpy.array([0, 0.01, 0.02, 0.1])
    assert_allclose(decreased.damage, expected)

    expected = numpy.array([0, 10, 20, 30])
    assert_allclose(decreased.intensity, expected)


def test_linear_curve_translate_x(curve):
    increased = curve.translate_x(5)
    expected = numpy.array([0, 0.1, 0.2, 1.0])
    assert_allclose(increased.damage, expected)

    expected = numpy.array([5, 15, 25, 35])
    assert_allclose(increased.intensity, expected)


def test_linear_curve_translate_x_down(curve):
    decreased = curve.translate_x(-5)
    expected = numpy.array([0, 0.1, 0.2, 1.0])
    assert_allclose(decreased.damage, expected)

    expected = numpy.array([-5, 5, 15, 25])
    assert_allclose(decreased.intensity, expected)


def test_linear_curve_scale_x(curve):
    increased = curve.scale_x(2)
    expected = numpy.array([0, 0.1, 0.2, 1.0])
    assert_allclose(increased.damage, expected)

    expected = numpy.array([0, 20, 40, 60])
    assert_allclose(increased.intensity, expected)


def test_linear_curve_scale_x_down(curve):
    decreased = curve.scale_x(0.1)
    expected = numpy.array([0, 0.1, 0.2, 1.0])
    assert_allclose(decreased.damage, expected)

    expected = numpy.array([0, 1, 2, 3])
    assert_allclose(decreased.intensity, expected)


def test_interpolation(curve):
    curve_050 = curve.scale_y(0.5)
    curve_100 = curve
    expected = curve.scale_y(0.75)
    actual = PiecewiseLinearDamageCurve.interpolate(curve_050, curve_100, 0.5)
    assert actual == expected


def test_interpolation_unaligned():
    a = PiecewiseLinearDamageCurve(
        pandas.DataFrame(
            {
                "intensity": [0.0, 10.0],
                "damage": [0.0, 1.0],
            }
        )
    )
    b = PiecewiseLinearDamageCurve(
        pandas.DataFrame(
            {
                "intensity": [0.0, 5.0, 10.0],
                "damage": [0.0, 0.1, 0.8],
            }
        )
    )
    expected = PiecewiseLinearDamageCurve(
        pandas.DataFrame(
            {
                "intensity": [0.0, 5.0, 10.0],
                "damage": [0.0, 0.3, 0.9],
            }
        )
    )
    actual = PiecewiseLinearDamageCurve.interpolate(a, b, 0.5)
    assert actual == expected


@pytest.fixture(params=[(0.0, 1.0), (4.0, 2.0), (7.0, 0.0), (0.0, 0.0)])
def log_linear_ead_case(request):
    a, b = request.param
    # D(p) = a - b*ln(p), with one simulation sample.
    return_periods = {"rp100": 100.0, "rp25": 25.0, "rp5": 5.0, "rp2": 2.0}
    sampled_damage = {
        case: numpy.array([a - b * numpy.log(1.0 / period)])
        for case, period in return_periods.items()
    }
    return a, b, return_periods, sampled_damage


def test_integrate_ead_samples_matches_log_linear_numerical_case(log_linear_ead_case):
    a, b, return_periods, sampled_damage = log_linear_ead_case
    actual = _integrate_ead_samples(sampled_damage, return_periods)[0]

    p_min = 1.0 / max(return_periods.values())
    p_max = 1.0 / min(return_periods.values())
    grid = numpy.geomspace(p_min, p_max, 100_001)
    grid_damage = a - b * numpy.log(grid)
    numerical = trapezoid(grid_damage, x=grid) + grid_damage[0] * p_min
    assert_allclose(actual, numerical, rtol=1e-8, atol=1e-12)


def test_integrate_ead_samples_uses_intermediate_points():
    probabilities = numpy.array([0.01, 0.04, 0.2, 0.5])
    damage = numpy.array([100.0, 80.0, 20.0, 0.0])
    cases = ["rare", "uncommon", "common", "frequent"]
    sampled_damage = {case: numpy.array([value]) for case, value in zip(cases, damage)}
    return_periods = dict(zip(cases, 1.0 / probabilities))
    actual = _integrate_ead_samples(sampled_damage, return_periods)[0]

    # Include every supplied probability, so numerical trapezoids do not cross corners.
    grid = numpy.unique(
        numpy.concatenate(
            [
                numpy.geomspace(p_lo, p_hi, 100_001)
                for p_lo, p_hi in pairwise(probabilities)
            ]
        )
    )
    grid_damage = numpy.interp(numpy.log(grid), numpy.log(probabilities), damage)
    numerical = trapezoid(grid_damage, x=grid) + damage[0] * probabilities[0]
    assert_allclose(actual, numerical, rtol=1e-8, atol=1e-12)


@pytest.mark.parametrize("return_period", [1.0, 20.0])
def test_integrate_ead_samples_single_event_contributes_only_tail(return_period):
    damage = numpy.array([0.0, 2.0, 100.0])
    actual = _integrate_ead_samples({"event": damage}, {"event": return_period})
    assert_allclose(actual, damage / return_period)


def test_ead_quantiles_are_calculated_from_integrated_samples():
    sampled_damage = {
        "rp10": numpy.array([0.0, 10.0, 100.0]),
        "rp2": numpy.array([100.0, 0.0, 10.0]),
    }
    ead_samples = _integrate_ead_samples(sampled_damage, {"rp10": 10.0, "rp2": 2.0})

    # Log-linear interval integrals plus each sample's rare tail rectangle.
    expected = numpy.array(
        [
            50.0 - 40.0 / numpy.log(5.0),
            4.0 / numpy.log(5.0),
            5.0 + 36.0 / numpy.log(5.0),
        ]
    )
    assert_allclose(ead_samples, expected)
    assert numpy.quantile(ead_samples, 0.5) == pytest.approx(expected[0])

    # Per-period medians are 10 at both RP10 (p=0.1) and RP2 (p=0.5):
    # Constant damage gives 10 * 0.5 = 5, including the rare tail rectangle.
    per_period_medians = {
        case: numpy.median(samples) for case, samples in sampled_damage.items()
    }
    integrated_medians = _integrate_ead_samples(
        {case: numpy.array([value]) for case, value in per_period_medians.items()},
        {"rp10": 10.0, "rp2": 2.0},
    )[0]
    assert integrated_medians == pytest.approx(5.0)
    assert numpy.quantile(ead_samples, 0.5) != pytest.approx(integrated_medians)
