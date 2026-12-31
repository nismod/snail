"""Damage assessment"""

import hashlib
import json
import operator
from abc import ABC, abstractmethod
from collections.abc import Hashable, Mapping
from decimal import Decimal
from functools import partial
from typing import Annotated, Any, Literal

import dask.array
import numba
import numpy
import pandas
import pandera.pandas as pandera
import xarray
from pandera.typing import DataFrame, Series
from pydantic import (
    AfterValidator,
    BaseModel,
    BeforeValidator,
    ConfigDict,
    Field,
    model_validator,
    validate_call,
)
from scipy.interpolate import interp1d
from scipy.special import ndtri


def _integrate_sorted_ead(D: numpy.ndarray, p: numpy.ndarray) -> numpy.ndarray:
    """Integrate damages ``D`` of shape ``(..., k)`` over increasing
    probabilities ``p`` of shape ``(k,)``, removing the last axis."""
    p_0 = p[:-1]  # lower probability
    p_1 = p[1:]  # higher probability
    w = p_1 - p_0  # width
    L = numpy.log(p_1 / p_0)  # log ratio
    lambd = w / L  # log mean, also known as lambda

    # Assume:
    # p_0 < p_1
    # w = p_1 - p_0
    # L = ln(p_1 / p_0)
    # delta_D = D_1 - D_0

    # D(p) = D_0 + s * ln(p / p_0)
    # s = delta_D / L
    # J = integral from p_0 to p_1 of ln(p / p_0) dp
    #   = [p * ln(p / p_0) - p] evaluated from p_0 to p_1
    #   = p_1 * L - w
    # I = D_0 * w + s * J
    #   = D_0 * w + delta_D * (p_1 - w/L)
    # If lambda = w/L:
    # I = D_0 * w + (D_1 - D_0) * (p_1 - lambda)
    #   = D_0 * (lambda - p_0) + D_1 * (p_1 - lambda)

    areas = D[..., :-1] * (lambd - p_0) + D[..., 1:] * (p_1 - lambd)
    integral = areas.sum(axis=-1)
    rare_tail = p[0] * D[..., 0]

    return integral + rare_tail


class DamageCurve(ABC):
    """A damage curve"""

    @abstractmethod
    def __init__(self):
        pass

    @abstractmethod
    def damage_fraction(exposure: numpy.array) -> numpy.array:
        """Evaluate damage fraction for exposure to a given hazard intensity"""


class PiecewiseLinearDamageCurveSchema(pandera.DataFrameModel):
    intensity: Series[float]
    damage: Series[float]


class PiecewiseLinearDamageCurve(DamageCurve):
    """A piecewise-linear damage curve"""

    intensity: Series[float]
    damage: Series[float]

    def __init__(self, curve: DataFrame[PiecewiseLinearDamageCurveSchema]):
        curve = curve.copy()
        self.intensity, self.damage = self.clip_curve_data(
            curve.intensity, curve.damage
        )

        bounds = (self.damage.min(), self.damage.max())
        self._interpolate = interp1d(
            self.intensity,
            self.damage,
            kind="linear",
            fill_value=bounds,
            bounds_error=False,
            copy=False,
        )

    def __eq__(self, other):
        damage_eq = (self.damage == other.damage).all()
        intensity_eq = (self.intensity == other.intensity).all()
        return damage_eq and intensity_eq

    @classmethod
    def from_csv(
        cls,
        fname,
        intensity_col="intensity",
        damage_col="damage_ratio",
        comment="#",
        **kwargs,
    ):
        """Read a damage curve from a CSV file.

        By default, the CSV should have columns named "intensity" and "damage_ratio",
        with any additional header lines commented out by "#".

        Any additional keyword arguments are passed through to ``pandas.read_csv``

        Parameters
        ----------
        fname : str, path object or file-like object
        intensity_col : str, default "intensity"
            Column name to read hazard intensity values
        damage_col : str, default "damage_ratio"
            Column name to read damage values
        comment : str, default "#"
            Indicates remainder of the line in the CSV should not be parsed.
            If found at the beginning of a line, the line will be ignored
            altogether.
        kwargs
            see pandas.read_csv documentation

        Returns
        -------
        PiecewiseLinearDamageCurve
        """
        curve_data = pandas.read_csv(fname, comment=comment, **kwargs).rename(
            columns={
                intensity_col: "intensity",
                damage_col: "damage",
            }
        )
        return cls(curve_data)

    @classmethod
    def from_excel(
        cls,
        fname,
        sheet_name=0,
        intensity_col="intensity",
        damage_col="damage_ratio",
        comment="#",
        **kwargs,
    ):
        """Read a damage curve from an Excel file.

        By default, the file should have columns named "intensity" and "damage_ratio",
        with any additional header lines commented out by "#".

        Any additional keyword arguments are passed through to ``pandas.read_excel``

        Parameters
        ----------
        fname : str, path object or file-like object
        sheet_name : str or int
            Strings are used for sheet names. Integers are used in zero-indexed sheet
            positions (chart sheets do not count as a sheet position).
        intensity_col : str, default "intensity"
            Column name to read hazard intensity values
        damage_col : str, default "damage_ratio"
            Column name to read damage values
        comment : str, default "#"
            Indicates remainder of the line in the CSV should not be parsed.
            If found at the beginning of a line, the line will be ignored
            altogether.
        kwargs
            see pandas.read_csv documentation

        Returns
        -------
        PiecewiseLinearDamageCurve
        """
        curve_data = pandas.read_excel(
            fname, sheet_name=sheet_name, comment=comment, **kwargs
        ).rename(
            columns={
                intensity_col: "intensity",
                damage_col: "damage",
            }
        )
        return cls(curve_data)

    @classmethod
    def interpolate(
        cls,
        a,
        b,
        factor: float,
    ):
        """Interpolate damage values between two curves

        ```
        new_curve_damage = a_damage + ((b_damage - a_damage) * factor)
        ```

        Parameters
        ----------
        a : PiecewiseLinearDamageCurve
        b : PiecewiseLinearDamageCurve
        factor : float
            Interpolation factor, used to calculate the new curve

        Returns
        -------
        PiecewiseLinearDamageCurve
        """
        # find the sorted, unique values of intensity used by both curves
        intensity = numpy.unique(numpy.concatenate((a.intensity, b.intensity)))
        # calculate the damage fraction at each intensity
        a_damage = a.damage_fraction(intensity)
        b_damage = b.damage_fraction(intensity)
        # interpolate at each point
        damage = a_damage + ((b_damage - a_damage) * factor)
        return cls(
            pandas.DataFrame(
                {
                    "intensity": intensity,
                    "damage": damage,
                }
            )
        )

    def damage_fraction(self, exposure: numpy.array) -> numpy.array:
        """Evaluate damage fraction for exposure to a given hazard intensity"""
        return self._interpolate(exposure)

    def translate_y(self, y: float):
        """Translate damage by a factor, y"""
        damage = self.damage + y

        return PiecewiseLinearDamageCurve(
            pandas.DataFrame(
                {
                    "intensity": self.intensity,
                    "damage": damage,
                }
            )
        )

    def scale_y(self, y: float):
        """Scale damage by a factor, y"""
        damage = self.damage * y

        return PiecewiseLinearDamageCurve(
            pandas.DataFrame(
                {
                    "intensity": self.intensity,
                    "damage": damage,
                }
            )
        )

    def translate_x(self, x: float):
        """Translate intensity by a factor, x"""
        intensity = self.intensity + x

        return PiecewiseLinearDamageCurve(
            pandas.DataFrame(
                {
                    "intensity": intensity,
                    "damage": self.damage,
                }
            )
        )

    def scale_x(self, x: float):
        """Scale intensity by a factor, x"""
        intensity = self.intensity * x

        return PiecewiseLinearDamageCurve(
            pandas.DataFrame(
                {
                    "intensity": intensity,
                    "damage": self.damage,
                }
            )
        )

    @staticmethod
    def clip_curve_data(intensity, damage):
        """Clip damage curve values to valid 0-1 damage range"""
        if (damage.max() > 1) or (damage.min() < 0):
            # WARNING clipping out-of-bounds damage fractions
            bounds = (
                intensity.min(),
                intensity.max(),
            )
            inverse = interp1d(
                damage,
                intensity,
                kind="linear",
                fill_value=bounds,
                bounds_error=False,
            )

        if damage.max() > 1:
            one_intercept = inverse(1)
            idx = numpy.searchsorted(intensity, one_intercept)
            # if one_intercept is in our intensities
            if intensity[idx] == one_intercept:
                # no action - damage fraction will be set to 1
                pass
            else:
                # else insert new interpolation point
                damage = numpy.insert(damage, idx, 1)
                intensity = numpy.insert(intensity, idx, one_intercept)

        if damage.min() < 0:
            zero_intercept = inverse(0)
            idx = numpy.searchsorted(intensity, zero_intercept)
            # if zero_intercept is in our intensities
            if intensity[idx] == zero_intercept:
                # no action - damage fraction will be set to 0
                pass
            else:
                # else insert new interpolation point
                damage = numpy.insert(damage, idx, 0)
                intensity = numpy.insert(intensity, idx, zero_intercept)

        damage = numpy.clip(damage, 0, 1)

        return intensity, damage

    def plot(self, ax=None):
        """Plot a line chart of the damage curve"""
        import matplotlib.pyplot as plt

        if ax is None:
            fig = plt.figure()
            ax = fig.add_subplot(1, 1, 1)

        ax.plot(self.intensity, self.damage, color="tab:blue")
        ax.set_ylim([0, 1])
        ax.set_ylabel("Damage Fraction")
        ax.set_xlabel("Hazard Intensity")

        return ax


def curves_from_table(
    table: pandas.DataFrame,
    *,
    id_column: str = "curve_id",
    intensity_column: str = "intensity",
    damage_column: str = "damage",
) -> dict[Hashable, PiecewiseLinearDamageCurve]:
    """Build piecewise-linear curves from one row per curve point.

    Rows with missing intensity or damage are ignored. Each curve needs at
    least one complete point, and each row needs a curve identifier. Points
    at repeated intensities keep their input order.
    """
    if table[id_column].isna().any():
        raise ValueError(f"{id_column} must not contain missing curve identifiers")
    curves = {}
    for label, points in table.groupby(id_column, sort=False, observed=True):
        values = (
            points[[intensity_column, damage_column]]
            .dropna()
            .astype(float)
            .rename(columns={intensity_column: "intensity", damage_column: "damage"})
        )
        if values.empty or not numpy.isfinite(values.to_numpy()).all():
            raise ValueError(f"curve {label!r} must have complete and finite points")
        curves[label] = PiecewiseLinearDamageCurve(
            values.sort_values("intensity", kind="stable").reset_index(drop=True)
        )
    return curves


# Philox key word 1 for each stream; key word 0 is the seed.
_STREAM_IDS = {"curve": 1, "system": 2, "hazard": 3, "damage": 4, "cost": 5}
# Philox counter word 3 marks what counter word 2 holds.
_COUNTER_LOCAL = 0  # word 2 is the asset key
_COUNTER_SYSTEMIC = 1  # word 2 is zero: no systemic key
_COUNTER_SYSTEMIC_KEYED = 2  # word 2 is the systemic key
# Target number of float64 values in one chunk of (split, ..., event, sample)
# samples: 16 MB. Peak memory is a few times this per dask worker.
_CHUNK_VALUES = 2**21


def _index(value: Any) -> int:
    """Accept Python and numpy integers, but not bools or floats."""
    if isinstance(value, (bool, numpy.bool_)):
        # pydantic validators report ValueError, not TypeError
        raise ValueError("must be an integer")  # noqa: TRY004
    try:
        return operator.index(value)
    except TypeError as error:
        raise ValueError("must be an integer") from error


def _tolist(value: Any) -> Any:
    return value.tolist() if isinstance(value, numpy.ndarray) else value


def _unique_array(values: list[float]) -> numpy.ndarray:
    if len(set(values)) != len(values):
        raise ValueError("must be unique")
    return numpy.array(values)


_Int = Annotated[int, BeforeValidator(_index)]
_NonNegative = Annotated[float, Field(ge=0, allow_inf_nan=False)]
_Quantiles = Annotated[
    list[Annotated[float, Field(ge=0, le=1, allow_inf_nan=False)]],
    BeforeValidator(_tolist),
    Field(min_length=1),
    AfterValidator(_unique_array),
]
_ReturnPeriods = Annotated[
    list[Annotated[float, Field(ge=1, allow_inf_nan=False)]],
    BeforeValidator(_tolist),
    Field(min_length=1),
    AfterValidator(_unique_array),
]
_Probabilities = Annotated[
    list[Annotated[float, Field(gt=0, lt=1)]],
    BeforeValidator(_tolist),
    Field(min_length=1),
    AfterValidator(_unique_array),
]
_validate = validate_call(
    config=ConfigDict(arbitrary_types_allowed=True, validate_default=True)
)
_SystemicKey = Annotated[_Int, Field(ge=-(2**63), lt=2**64)]
_Namespace = Annotated[str, Field(min_length=1)]
_NanPolicy = Literal["raise", "propagate"]
_SystemicDraws = Literal["shared", "independent"]


class DamageModel(BaseModel):
    """Uncertainty model for :func:`sample_direct_damages`.

    In the equations below, ``Z`` denotes a standard normal draw. Each
    simulation sample chooses one curve and draws ``Z_system``, shared by all
    assets. Each asset draws ``Z_hazard``, ``Z_damage`` and ``Z_cost``, shared
    by its splits and events. For a split with central intensity ``x`` in an
    event:

    - hazard ``h = max(0, x * (1 + hazard_cv * Z_hazard))``
    - damage fraction
      ``f = clip(curve(h) * exp(eta_sd * Z_damage - eta_sd**2 / 2), 0, 1)``
    - unit cost ``u = max(0, cost_mean * max(0, 1 + cost_systemic_cv *
      Z_system) * (1 + cost_asset_cv * Z_cost))``
    - damage cost ``f * quantity * u``

    Both cost stages are clamped at zero, so the mean unit cost can differ
    from ``cost_mean``. To give assets different baseline costs, scale their
    quantity, or sample them with separate models.

    Attributes
    ----------
    curves : dict[str, PiecewiseLinearDamageCurve]
        Damage curves available for sampling, by identifier.
    curve_weights : dict[str, float]
        Non-negative relative selection weight of each curve, with the same
        keys as ``curves`` and a positive total.
    cost_mean : float
        Baseline cost per unit of quantity. For a point with quantity 1, this
        is the whole-asset cost; for lines and polygons, value is assumed
        uniformly distributed per unit length or area.
    cost_systemic_cv : float, default 0.0
        Coefficient of variation of the systemic cost factor, before clamping.
        One dimensionless factor per sample applies to every asset.
    cost_asset_cv : float, default 0.0
        Coefficient of variation of each asset's cost factor, before clamping.
    hazard_cv : float, default 0.0
        Coefficient of variation of hazard intensity, before clamping.
    eta_sd : float, default 0.0
        Standard deviation of the normal damage-noise term.
    """

    model_config = ConfigDict(frozen=True, arbitrary_types_allowed=True)

    curves: Annotated[dict[str, PiecewiseLinearDamageCurve], Field(min_length=1)]
    curve_weights: dict[str, _NonNegative]
    cost_mean: _NonNegative
    cost_systemic_cv: _NonNegative = 0.0
    cost_asset_cv: _NonNegative = 0.0
    hazard_cv: _NonNegative = 0.0
    eta_sd: _NonNegative = 0.0

    @model_validator(mode="after")
    def _check_curve_weights(self) -> "DamageModel":
        if set(self.curve_weights) != set(self.curves):
            raise ValueError("curve_weights keys must match curves")
        if sum(self.curve_weights.values()) <= 0:
            raise ValueError("curve_weights must have a positive sum")
        return self

    @property
    def curve_probabilities(self) -> dict[str, float]:
        """Curve weights normalised to sum to one, in ``curves`` order."""
        total = sum(self.curve_weights.values())
        return {key: self.curve_weights[key] / total for key in self.curves}


def _uniform_draws(
    seed: int, stream: str, words: numpy.ndarray, flag: int, n: int
) -> numpy.ndarray:
    """Draw ``n`` uniforms in (0, 1) for each counter word: (len(words), n).

    Each row comes from Philox4x64 with key ``(seed, stream id)`` and counter
    ``(0, 0, word, flag)``, so it depends only on these and not on the other
    rows. Each uniform uses one 64-bit output: ``((x >> 12) + 0.5) / 2**52``.
    """
    key = numpy.array([seed, _STREAM_IDS[stream]], dtype=numpy.uint64)
    counter = numpy.array([0, 0, 0, flag], dtype=numpy.uint64)
    raw = numpy.empty((len(words), n), dtype=numpy.uint64)
    for i, word in enumerate(words):
        counter[2] = word
        raw[i] = numpy.random.Philox(key=key, counter=counter).random_raw(n)
    raw >>= numpy.uint64(12)
    uniforms = raw.astype(float)
    uniforms += 0.5
    uniforms *= 2.0**-52
    return uniforms


def _normal_draws(seed, stream, words, flag, n):
    return ndtri(_uniform_draws(seed, stream, words, flag, n))


def _hash_key(value: str, domain: bytes) -> int:
    digest = hashlib.blake2b(value.encode(), digest_size=8, person=domain).digest()
    return int.from_bytes(digest, "little")


def _asset_keys(asset_id: numpy.ndarray, namespace: str | None = None) -> numpy.ndarray:
    """A stable 64-bit key for each asset identifier."""
    if pandas.isna(asset_id).any():
        raise ValueError("asset_id must not be missing")
    keys = pandas.util.hash_array(asset_id)
    if len(numpy.unique(keys)) != len(pandas.unique(asset_id)):
        # For example 1 and "1": object arrays hash their string forms
        raise ValueError("asset_id values must have distinct keys")
    if namespace is not None:
        keys = keys ^ numpy.uint64(_hash_key(namespace, b"snail.asset"))
    return keys


def _check_values(values: numpy.ndarray, name: str, allow_nan: bool = False) -> None:
    valid = numpy.isfinite(values) & (values >= 0)
    if allow_nan:
        valid |= numpy.isnan(values)
    if not valid.all():
        suffix = " or NaN" if allow_nan else ""
        raise ValueError(f"{name} must be finite and non-negative{suffix}")


@numba.njit(inline="always")
def _interpolate(h, xs, ys, k, below, above):  # pragma: no cover (compiled)
    """Piecewise-linear interpolation through ``k`` points, as
    :class:`PiecewiseLinearDamageCurve`: ``below`` and ``above`` the ends."""
    if h < xs[0]:
        return below
    if h > xs[k - 1]:
        return above
    m = 1
    # Match the curve evaluator at repeated knots by using the last value
    # at the threshold and interpolating towards the next distinct knot.
    while m < k and xs[m] <= h:
        m += 1
    if m == k or xs[m - 1] == h:
        return ys[m - 1]
    w = (h - xs[m - 1]) / (xs[m] - xs[m - 1])
    return ys[m - 1] + w * (ys[m] - ys[m - 1])


@numba.njit(nogil=True, cache=True)
def _fraction_kernel(
    x, hazard_factor, noise, choice, xs, ys, k, below, above
):  # pragma: no cover (compiled)
    """Damage fraction samples (r, e, n) from intensity x (r, e), in one pass.

    ``hazard_factor`` and ``noise`` are (r, n), or (0, 0) without hazard or
    damage-noise uncertainty; ``choice`` (n,) is each sample's curve; curve
    ``c`` has ``k[c]`` points ``xs[c]``, ``ys[c]``.
    """
    r, e = x.shape
    n = choice.shape[0]
    uncertain, noisy = hazard_factor.shape[0] > 0, noise.shape[0] > 0
    fraction = numpy.empty((r, e, n))
    certain = numpy.empty(xs.shape[0])
    for i in range(r):
        for t in range(e):
            if not uncertain:
                # The same hazard in every sample: interpolate once per curve
                for c in range(xs.shape[0]):
                    certain[c] = _interpolate(
                        x[i, t], xs[c], ys[c], k[c], below[c], above[c]
                    )
            for j in range(n):
                c = choice[j]
                if uncertain:
                    h = max(0.0, x[i, t] * hazard_factor[i, j])
                    f = _interpolate(h, xs[c], ys[c], k[c], below[c], above[c])
                else:
                    f = certain[c]
                if noisy:
                    f *= noise[i, j]
                fraction[i, t, j] = min(1.0, max(0.0, f))
    return fraction


def _curve_tables(curves: list[PiecewiseLinearDamageCurve]) -> tuple:
    """The curves' points as padded arrays for :func:`_fraction_kernel`."""
    points = []
    for curve in curves:
        x = curve.intensity.to_numpy(dtype=float)
        y = curve.damage.to_numpy(dtype=float)
        order = numpy.argsort(x, kind="stable")
        points.append((x[order], y[order]))
    k = numpy.array([len(x) for x, _ in points])
    xs = numpy.stack([numpy.pad(x, (0, k.max() - len(x)), "edge") for x, _ in points])
    ys = numpy.stack([numpy.pad(y, (0, k.max() - len(y)), "edge") for _, y in points])
    # Beyond the ends, the curve's damage bounds, as its interp1d fill_value
    below = numpy.array([y.min() for _, y in points])
    above = numpy.array([y.max() for _, y in points])
    return xs, ys, k, below, above


class _Sampler:
    """Draws for one call, computed chunk by chunk.

    Systemic draws are made once, here. Local draws are keyed by asset, so a
    chunk's samples depend only on its own intensity and asset keys.
    """

    def __init__(self, model: DamageModel, n: int, seed: int, systemic_key):
        self.model, self.n, self.seed = model, n, seed
        if systemic_key is None:
            systemic = numpy.zeros(1, dtype=numpy.uint64), _COUNTER_SYSTEMIC
        else:
            word = numpy.array([systemic_key % 2**64], dtype=numpy.uint64)
            systemic = word, _COUNTER_SYSTEMIC_KEYED
        self.curves = list(model.curves.values())
        if len(self.curves) > 1:
            cdf = numpy.cumsum(list(model.curve_probabilities.values()))
            cdf[-1] = 1.0
            u = _uniform_draws(seed, "curve", *systemic, n)[0]
            choice = numpy.searchsorted(cdf, u, side="right")
        else:
            choice = numpy.zeros(n, dtype=numpy.intp)
        self.choice = choice
        self.tables = _curve_tables(self.curves)
        self.systemic_multiplier = numpy.ones(n)
        if model.cost_systemic_cv > 0:
            z = _normal_draws(seed, "system", *systemic, n)[0]
            self.systemic_multiplier = numpy.maximum(
                0.0, 1.0 + model.cost_systemic_cv * z
            )
        # If no curve damages at zero intensity, dry splits need no work
        self.skip_dry = _zero_at_zero(self.curves)

    def _draws(self, stream: str, keys: numpy.ndarray) -> numpy.ndarray:
        """Normal draws for each key, (len(keys), n)."""
        unique, inverse = numpy.unique(keys, return_inverse=True)
        return _normal_draws(self.seed, stream, unique, _COUNTER_LOCAL, self.n)[inverse]

    def damage_fraction(self, intensity, key, allow_nan=False):
        """(..., e) intensity and (...) keys -> (..., e, n) damage fraction."""
        _check_values(intensity, "intensity", allow_nan)
        n = self.n
        shape, n_event = intensity.shape[:-1], intensity.shape[-1]
        intensity = intensity.reshape(-1, n_event)
        missing = numpy.isnan(intensity) if allow_nan else None
        if missing is not None and missing.any():
            intensity = numpy.where(missing, 0.0, intensity)
        else:
            missing = None
        keys = numpy.broadcast_to(key, shape).reshape(-1)
        rows = (
            numpy.flatnonzero((intensity > 0).any(axis=1))
            if self.skip_dry
            else numpy.arange(len(intensity))
        )
        if 0 < len(rows) == len(intensity):
            fraction = self._fraction(intensity, keys)
        else:
            fraction = numpy.zeros((len(intensity), n_event, n))
            if len(rows):
                fraction[rows] = self._fraction(intensity[rows], keys[rows])
        if missing is not None:
            fraction[missing] = numpy.nan
        return fraction.reshape(*shape, n_event, n)

    def _fraction(self, x, keys):
        """(r, e) intensity and (r,) keys -> (r, e, n)."""
        model = self.model
        factor = noise = numpy.empty((0, 0))
        if model.hazard_cv > 0:
            factor = 1.0 + model.hazard_cv * self._draws("hazard", keys)
        if model.eta_sd > 0:
            z = self._draws("damage", keys)
            noise = numpy.exp(model.eta_sd * z - 0.5 * model.eta_sd**2)
        x = numpy.ascontiguousarray(x, dtype=float)
        return _fraction_kernel(x, factor, noise, self.choice, *self.tables)

    def unit_cost(self, key):
        """(...) keys -> (..., n) cost per unit of quantity."""
        model = self.model
        cost = model.cost_mean * numpy.broadcast_to(
            self.systemic_multiplier, (*key.shape, self.n)
        )
        if model.cost_asset_cv > 0:
            z = self._draws("cost", key.reshape(-1)).reshape(*key.shape, self.n)
            cost = cost * (1.0 + model.cost_asset_cv * z)
        return numpy.maximum(0.0, cost)


@_validate
def sample_direct_damages(
    exposure: xarray.Dataset,
    model: DamageModel | None = None,
    *,
    n_samples: Annotated[_Int, Field(gt=0)] = 1000,
    seed: Annotated[_Int, Field(ge=0, lt=2**64)],
    systemic_key: _SystemicKey | None = None,
    event_dim: Hashable = "event",
    key_namespace: _Namespace | None = None,
    nan: _NanPolicy = "raise",
    models: Mapping[str, DamageModel | None] | None = None,
    by: Hashable | None = None,
    systemic_draws: _SystemicDraws = "shared",
) -> xarray.Dataset:
    """Sample direct damages of asset splits under the uncertainty model.

    Returns lazy, dask-backed samples for every split. Sum them to assets
    with :func:`sum_by_asset`, or to a total with ``.sum("split", skipna=False)``, sample
    by sample, then summarise with :func:`summarise_samples` and
    :func:`expected_annual_damage`. Compute related summaries in one
    ``dask.compute`` call, so samples are drawn once.

    Parameters
    ----------
    exposure : xarray.Dataset
        Asset splits, with:

        - ``intensity``, the central hazard intensity, with dimensions
          ``split``, the event dimension, and any others, for example ``scenario``.
          Values must be finite and non-negative, except for NaNs when
          ``nan="propagate"``.
        - ``quantity``, the non-negative quantity of each split in the units
          of the cost (count, length or area), on a subset of the dimensions
          of ``intensity`` other than the event dimension.
        - ``asset_id``, the identifier of each split's asset, on ``split``.
          Identifiers key the asset's random draws, so must be stable.

        Coordinates, such as ``return_period`` on ``event``, are kept.
    model : DamageModel, optional
        Damage curves, cost and uncertainty parameters for all splits.
        Supply either this model or ``models``.
    n_samples : int, default 1000
        Number of simulation samples.
    seed : int
        Seed in [0, 2**64) for all random streams.
    systemic_key : int or None, default None
        Optional key, in [-2**63, 2**64), for the curve choice and systemic
        cost draws. With None these draws depend only on ``seed``, so they
        are shared by every call with the same seed (perfectly correlated
        across asset types, layers and hazards). With an integer they also
        depend on the key, so for example a different key per asset type
        gives independent systemic draws per type.
    event_dim : hashable, default "event"
        Name of the intensity dimension containing hazard events, for example
        ``"return_period"``. The result retains that name.
    key_namespace : str, optional
        Namespace for the per-asset hazard, damage and cost draws. Use a
        stable layer identifier if the same asset labels can occur in
        different layers. Output labels and systemic draws are unchanged.
    nan : {"raise", "propagate"}, default "raise"
        Propagate NaN intensity to fraction and cost samples at that event,
        or reject it. Unit costs do not depend on intensity.
    models : mapping of str to DamageModel, optional
        Model for each group in ``by``. Outputs are in the original split
        order. Unmapped groups have NaN samples. Map a group to None for
        zero damage at valid intensities. Missing intensities still follow
        the ``nan`` policy.
    by : hashable, optional
        Name of the split-level variable with group labels for ``models``.
    systemic_draws : {"shared", "independent"}, default "shared"
        Share systemic draws across groups, or derive one systemic key per
        group from the group label and the supplied ``systemic_key``. Per-asset
        draws use the same keys as a single-model call.

    Returns
    -------
    xarray.Dataset
        ``damage_fraction`` and ``damage_cost``, with the dimensions of
        ``intensity`` and ``sample``; ``unit_cost`` with the dimensions of
        ``asset_id`` and ``sample``. Attributes record the seed and model.

    Raises
    ------
    ValueError
        If any input is invalid. Intensity and quantity values are checked
        now if in memory, otherwise when computed.

    Notes
    -----
    Random draws are keyed rather than sequential. Each stream (``curve``,
    ``system``, ``hazard``, ``damage``, ``cost``) is a Philox4x64
    counter-based generator with key ``(seed, stream id)``. The per-asset
    streams (hazard, damage, cost) start at counter ``(0, 0, asset key, 0)``,
    where the asset key is a 64-bit hash of ``asset_id``. The systemic streams
    (curve choice, systemic cost) start at counter ``(0, 0, 0, 1)``, or
    ``(0, 0, systemic_key, 2)`` when a key is given. Each uniform uses one
    64-bit output, ``((x >> 12) + 0.5) / 2**52``, in (0, 1). Normals are its
    inverse normal CDF. Curve choice is the inverse CDF of the normalised
    weights. So:

    - an asset's draws depend only on seed, namespace, asset ID and sample
      count, not on
      the other splits, their order or chunks; and the first ``m`` samples
      are the same for any ``n_samples >= m``
    - scenarios use common random numbers: an asset gets the same draws in
      every scenario, whether a dimension of ``intensity`` or a separate call,
      so differences between scenarios reflect the hazard rather than
      sampling noise
    - samples from separate calls (chunks of assets, asset types, layers)
      with the same seed and ``systemic_key`` share curve choice and systemic
      draws at each sample index, so they can be summed and then summarised

    Damage fractions carry no cost uncertainty. If every curve gives zero
    damage at zero intensity, splits with zero intensity in every event are
    not computed: their samples are exact zeros.

    Samples are computed in chunks of splits of about 16 MB each, so memory
    depends on the number of dask workers, not the number of splits.
    """
    if (model is None) == (models is None):
        raise ValueError("supply exactly one of model and models")
    if (by is None) != (models is None):
        raise ValueError("by and models must be supplied together")
    if by is None and systemic_draws != "shared":
        raise ValueError("independent systemic draws require grouped models")
    intensity, quantity = _exposure_arrays(exposure, event_dim, nan)
    options = {
        "n_samples": n_samples,
        "seed": seed,
        "systemic_key": systemic_key,
        "event_dim": event_dim,
        "key_namespace": key_namespace,
        "nan": nan,
    }
    if models is None:
        return _sample_model(exposure, intensity, quantity, model, **options)
    return _sample_groups(exposure, intensity, models, by, systemic_draws, options)


def _exposure_arrays(exposure, event_dim, nan):
    for name in ("intensity", "quantity", "asset_id"):
        if name not in exposure.variables:
            raise ValueError(f"exposure must have a {name} variable")
    intensity, quantity = exposure["intensity"], exposure["quantity"]
    if event_dim in {"split", "sample"}:
        raise ValueError("event_dim must differ from split and sample")
    if not {"split", event_dim} <= set(intensity.dims):
        raise ValueError(f"intensity must have dimensions split and {event_dim}")
    if intensity.sizes[event_dim] == 0 or "sample" in exposure.dims:
        raise ValueError(
            "exposure must have at least one event and no sample dimension"
        )
    if exposure["asset_id"].dims != ("split",):
        raise ValueError("asset_id must have dimension split")
    if not set(quantity.dims) <= set(intensity.dims) - {event_dim}:
        raise ValueError(
            "quantity dimensions must be intensity dimensions except event_dim"
        )
    allow_nan = nan == "propagate"
    for array in (intensity, quantity):
        if not array.chunks:  # in memory
            _check_values(array.values, array.name, allow_nan and array is intensity)
    return intensity, quantity


def _sample_chunks(intensity, asset_id, n_samples):
    values_per_split = n_samples * intensity.size // max(1, intensity.sizes["split"])
    split_chunk = max(1, _CHUNK_VALUES // max(1, values_per_split))
    return dict.fromkeys(intensity.dims, -1) | {
        "split": _split_chunks(asset_id, split_chunk)
    }


def _sample_model(
    exposure,
    intensity,
    quantity,
    model,
    *,
    n_samples,
    seed,
    systemic_key,
    event_dim,
    key_namespace,
    nan,
):
    asset_id = exposure["asset_id"].values  # labels, in memory
    key = xarray.DataArray(_asset_keys(asset_id, key_namespace), dims="split")
    sampler = _Sampler(model, n_samples, seed, systemic_key)
    chunks = _sample_chunks(intensity, asset_id, n_samples)

    def chunked(array):  # data only: coordinates stay as given
        array = array.drop_vars(array.coords)
        return array.chunk({dim: chunks[dim] for dim in array.dims})

    fraction = xarray.apply_ufunc(
        sampler.damage_fraction,
        chunked(intensity),
        chunked(key),
        input_core_dims=[[event_dim], []],
        output_core_dims=[[event_dim, "sample"]],
        kwargs={"allow_nan": nan == "propagate"},
        dask="parallelized",
        output_dtypes=[float],
        dask_gufunc_kwargs={"output_sizes": {"sample": n_samples}},
    )
    unit_cost = xarray.apply_ufunc(
        sampler.unit_cost,
        chunked(key),
        output_core_dims=[["sample"]],
        dask="parallelized",
        output_dtypes=[float],
        dask_gufunc_kwargs={"output_sizes": {"sample": n_samples}},
    )
    quantity = xarray.apply_ufunc(
        partial(_checked, name="quantity"), chunked(quantity), dask="parallelized"
    )
    samples = xarray.Dataset(
        {
            "damage_fraction": fraction,
            # One pass over the samples, not two
            "damage_cost": fraction * (quantity * unit_cost),
            "unit_cost": unit_cost,
        }
    )
    attrs = _sample_attrs(seed, n_samples, systemic_key, key_namespace)
    attrs["model"] = json.dumps(_model_metadata(model))
    return _label_samples(samples, exposure, n_samples, attrs)


def _model_metadata(model):
    metadata = model.model_dump(exclude={"curves", "curve_weights"})
    return metadata | {"curve_weights": model.curve_probabilities}


def _sample_attrs(seed, n_samples, systemic_key, key_namespace):
    attrs = {"seed": seed, "n_samples": n_samples}
    if systemic_key is not None:
        attrs["systemic_key"] = systemic_key
    if key_namespace is not None:
        attrs["key_namespace"] = key_namespace
    return attrs


def _label_samples(samples, exposure, n_samples, attrs):
    return (
        samples.assign_coords(exposure.coords)
        .assign_coords(asset_id=exposure["asset_id"], sample=numpy.arange(n_samples))
        .assign_attrs(attrs)
    )


def _group_labels(exposure, by):
    if by not in exposure.variables or exposure[by].dims != ("split",):
        raise ValueError(f"{by!r} must be a variable on the split dimension")
    return exposure[by].values


def _sample_groups(exposure, intensity, models, by, systemic_draws, options):
    labels = _group_labels(exposure, by)
    _asset_keys(exposure["asset_id"].values)
    codes, names = pandas.factorize(labels)
    n = options["n_samples"]
    key = options["systemic_key"]
    parts, positions, group_keys = [], [], {}
    unmapped = numpy.ones(len(labels), dtype=bool)
    for code, name in enumerate(names):
        if name not in models:
            continue
        rows = numpy.flatnonzero(codes == code)
        unmapped[rows] = False
        if models[name] is None:
            parts.append(_constant_samples(exposure, intensity, rows, options, 0.0))
            positions.append(rows)
            continue
        group_key = key
        if systemic_draws == "independent":
            group_key = _hash_key(json.dumps([key, name]), b"snail.systemic")
        group_keys[name] = group_key
        group = exposure.isel(split=rows)
        parts.append(
            _sample_model(
                group,
                group.intensity,
                group.quantity,
                models[name],
                **(options | {"systemic_key": group_key}),
            ).reset_coords(drop=True)
        )
        positions.append(rows)
    if unmapped.any() or not parts:
        rows = numpy.flatnonzero(unmapped)
        parts.append(_constant_samples(exposure, intensity, rows, options, numpy.nan))
        positions.append(rows)

    # Concatenate along the positional axis so duplicate split labels are safe.
    parts = [part.drop_vars("split", errors="ignore") for part in parts]
    samples = xarray.concat(
        parts, dim="split", positions=positions, combine_attrs="drop"
    )
    attrs = _sample_attrs(options["seed"], n, key, options["key_namespace"])
    attrs.update(
        models=json.dumps(
            {
                name: None if model is None else _model_metadata(model)
                for name, model in models.items()
            }
        ),
        by=str(by),
        systemic_draws=systemic_draws,
        group_systemic_keys=json.dumps(group_keys),
    )
    return _label_samples(samples, exposure, n, attrs).assign_coords({by: exposure[by]})


def _constant_samples(exposure, intensity, rows, options, fill):
    n = options["n_samples"]
    subset = intensity.isel(split=rows)
    ids = exposure["asset_id"].values[rows]
    chunks = _sample_chunks(subset, ids, n)
    dims = (
        *[dim for dim in subset.dims if dim != options["event_dim"]],
        options["event_dim"],
        "sample",
    )
    shape = tuple(n if dim == "sample" else subset.sizes[dim] for dim in dims)
    fraction = xarray.DataArray(
        dask.array.full(shape, fill, chunks=tuple(chunks.get(dim, n) for dim in dims)),
        dims=dims,
    )
    if fill == 0:
        checked = xarray.apply_ufunc(
            _checked,
            xarray.DataArray(subset.variable).chunk(chunks),
            kwargs={"name": "intensity", "allow_nan": options["nan"] == "propagate"},
            dask="parallelized",
            output_dtypes=[subset.dtype],
        )
        fraction = fraction.where(checked.notnull())
    unit_cost = xarray.DataArray(
        dask.array.full((len(rows), n), fill, chunks=(chunks["split"], n)),
        dims=("split", "sample"),
    )
    return xarray.Dataset(
        {"damage_fraction": fraction, "damage_cost": fraction, "unit_cost": unit_cost}
    ).assign_coords(sample=numpy.arange(n))


def _split_chunks(asset_id: numpy.ndarray, size: int) -> int | tuple[int, ...]:
    """Chunks of about ``size`` splits, ending between assets if splits are
    grouped by asset, so that each asset is in one chunk."""
    n = len(asset_id)
    starts = numpy.flatnonzero(numpy.r_[True, asset_id[1:] != asset_id[:-1]])
    if n == 0 or len(starts) != len(pandas.unique(asset_id)):
        return size  # not grouped by asset
    # The first asset start at or after each multiple of size
    index = numpy.searchsorted(starts, numpy.arange(size, n, size))
    bounds = starts[index[index < len(starts)]]
    return tuple(numpy.diff(numpy.unique(numpy.r_[0, bounds, n])).tolist())


def _checked(
    values: numpy.ndarray, name: str, allow_nan: bool = False
) -> numpy.ndarray:
    _check_values(values, name, allow_nan)
    return values


def sum_by_asset(samples: xarray.DataArray, asset_id: Hashable = "asset_id"):
    """Sum samples over splits to assets, sample by sample.

    The result has an ``asset_id`` dimension, with sorted labels, in place of
    ``split``. For dask-backed samples, it is fastest when splits are grouped
    by asset: :func:`sample_direct_damages` then puts each asset in one chunk.
    """
    labels = samples[asset_id]
    if not samples.sizes["split"]:
        return samples.swap_dims({"split": asset_id})
    if labels.chunks:
        labels = labels.compute()
        samples = samples.assign_coords({asset_id: labels})
    method = "cohorts"
    if samples.chunks:
        # Each asset in one chunk: sum within chunks, with nothing to combine
        sizes = samples.chunksizes["split"]
        chunk = numpy.repeat(numpy.arange(len(sizes)), sizes)
        if (pandas.Series(chunk).groupby(labels.values).nunique() == 1).all():
            method = "blockwise"
    return samples.groupby(asset_id).sum(method=method, skipna=False)


def _quantiles(samples: numpy.ndarray, quantiles, overwrite=False) -> numpy.ndarray:
    """Quantiles over the last axis, (..., n) -> (..., q), equal to numpy's
    default (linear) method. One sort is faster than ``numpy.quantile``,
    whose partitions are slow on the many ties of discrete samples."""
    samples = samples if overwrite else samples.copy()
    samples.sort(axis=-1)  # NaN sorts last
    position = (samples.shape[-1] - 1) * numpy.asarray(quantiles)
    lo = numpy.floor(position).astype(int)
    hi = numpy.minimum(lo + 1, samples.shape[-1] - 1)
    a, b = samples[..., lo], samples[..., hi]
    t = position - lo
    # numpy.quantile's interpolation, for identical rounding
    values = numpy.where(t >= 0.5, b - (b - a) * (1 - t), a + (b - a) * t)
    values[numpy.isnan(samples[..., -1])] = numpy.nan
    return values


@_validate
def quantile_column_names(quantiles: _Quantiles) -> list[str]:
    """Format fractional quantiles as percentage column names for export."""
    return [
        f"q_{format(Decimal(str(q)) * 100, 'f').rstrip('0').rstrip('.')}"
        for q in quantiles
    ]


@_validate
def summarise_samples(
    samples: xarray.DataArray | xarray.Dataset,
    quantiles: _Quantiles = (0.05, 0.5, 0.95),
    dim: Hashable = "sample",
) -> xarray.DataArray | xarray.Dataset:
    """Calculate quantiles of samples over a dimension.

    Equal to ``samples.quantile(quantiles, dim)``, but faster on the many
    ties of discrete samples, and with ``quantile`` as the last dimension.

    Parameters
    ----------
    samples : xarray.DataArray or xarray.Dataset
        Samples, for example from :func:`sample_direct_damages`.
    quantiles : Sequence[float], default (0.05, 0.5, 0.95)
        Unique quantiles in [0, 1].
    dim : Hashable, default "sample"
        Dimension to summarise, with at least one sample.

    Returns
    -------
    xarray.DataArray or xarray.Dataset
        Quantiles, with ``quantile`` in place of ``dim``. Slices containing
        NaN give NaN.
    """
    if not samples.sizes.get(dim):
        raise ValueError(f"samples must have at least one sample on {dim}")
    return xarray.apply_ufunc(
        _quantiles,
        samples,
        input_core_dims=[[dim]],
        output_core_dims=[["quantile"]],
        kwargs={"quantiles": quantiles},
        dask="parallelized",
        output_dtypes=[float],
        dask_gufunc_kwargs={
            "output_sizes": {"quantile": len(quantiles)},
            "allow_rechunk": True,
        },
    ).assign_coords(quantile=quantiles)


@_validate
def summarise_direct_damages(
    exposure: xarray.Dataset,
    model: DamageModel | None = None,
    *,
    quantiles: _Quantiles = (0.05, 0.5, 0.95),
    keep_total_samples: bool = False,
    include_totals: bool = True,
    n_samples: Annotated[_Int, Field(gt=0)] = 1000,
    seed: Annotated[_Int, Field(ge=0, lt=2**64)],
    systemic_key: _SystemicKey | None = None,
    event_dim: Hashable = "event",
    key_namespace: _Namespace | None = None,
    nan: _NanPolicy = "raise",
    models: Mapping[str, DamageModel | None] | None = None,
    by: Hashable | None = None,
    systemic_draws: _SystemicDraws = "shared",
) -> xarray.Dataset:
    """Sample once and return split, asset, group and total damage quantiles.

    Takes the exposure and sampling options of :func:`sample_direct_damages`.
    Reads intensity to find splits with known zero damage before sampling and
    restores their zero summaries in the original split order. The returned
    summaries are lazy. Compute or write the dataset together to share the
    underlying sample tasks across outputs.

    The result includes ``split_fraction``, ``split_cost``, ``asset_cost`` and
    ``total_cost``. Assets are labelled by the ``asset`` dimension. With grouped
    models, ``group_cost`` is labelled by ``model_group``. If exposure includes
    a ``return_period`` coordinate on the event dimension, also includes
    ``split_ead``, ``asset_ead``, ``total_ead`` and, for grouped models,
    ``group_ead``. With ``keep_total_samples=True``, ``total_samples`` holds
    the unsummarised total cost so callers can add totals across calls before
    taking quantiles. NaNs propagate when summing splits, including for
    unmapped groups. Set ``include_totals=False`` to omit cross-group totals,
    for example when models use different currencies.
    """
    if keep_total_samples and not include_totals:
        raise ValueError("keep_total_samples requires include_totals")
    intensity, quantity = _exposure_arrays(exposure, event_dim, nan)
    # Validate even those quantities that belong to splits omitted below.
    valid_quantity = (numpy.isfinite(quantity) & (quantity >= 0)).all()
    active = _active_splits(exposure, intensity, model, models, by, nan)
    active, valid_quantity = dask.compute(active, valid_quantity)
    if not valid_quantity.item():
        raise ValueError("quantity must be finite and non-negative")
    rows = numpy.flatnonzero(active.values)
    indexed = exposure.assign_coords(split=numpy.arange(len(active)))
    samples = sample_direct_damages(
        indexed.isel(split=rows),
        model,
        n_samples=n_samples,
        seed=seed,
        systemic_key=systemic_key,
        event_dim=event_dim,
        key_namespace=key_namespace,
        nan=nan,
        models=models,
        by=by,
        systemic_draws=systemic_draws,
    )
    cost = samples.damage_cost
    asset = sum_by_asset(cost).rename(asset_id="asset")
    asset_labels = pandas.factorize(exposure["asset_id"].values, sort=True)[1]
    costs = {"split": cost, "asset": asset}
    if include_totals:
        total = asset.sum("asset", skipna=False)
        costs["total"] = total
    if by is not None:
        labels = _group_labels(exposure, by)
        group_labels = labels[~pandas.isna(labels)]
        named = ~pandas.isna(labels[rows])
        group = cost.isel(split=named).assign_coords(
            model_group=("split", labels[rows][named])
        )
        costs["group"] = sum_by_asset(group, "model_group")

    outputs = {"split_fraction": summarise_samples(samples.damage_fraction, quantiles)}
    for level, values in costs.items():
        outputs[f"{level}_cost"] = summarise_samples(values, quantiles)
        if "return_period" in values.coords:
            outputs[f"{level}_ead"] = summarise_samples(
                expected_annual_damage(values, dim=event_dim), quantiles
            )
    if keep_total_samples:
        outputs["total_samples"] = total
    result = xarray.Dataset(outputs, attrs=samples.attrs).reindex(
        split=indexed.split, asset=asset_labels, fill_value=0.0
    )
    if by is not None:
        result = result.reindex(
            model_group=pandas.factorize(group_labels, sort=True)[1], fill_value=0.0
        )
    if nan == "propagate":
        missing = indexed.intensity.isnull() & ~active.assign_coords(
            split=indexed.split
        )
        result = _restore_missing_summaries(
            result,
            missing,
            exposure["asset_id"].values,
            labels if by is not None else None,
            event_dim,
        )
    coords = dict(indexed.coords)
    coords["asset_id"] = ("split", exposure["asset_id"].values)
    if "split" in exposure.coords:
        coords["split"] = exposure.coords["split"]
    if by is not None:
        coords[by] = ("split", labels)
    return result.assign_coords(coords)


def _restore_missing_summaries(result, missing, asset_ids, labels, event_dim):
    missing = missing.assign_coords(asset_id=("split", asset_ids))
    masks = {
        "split": missing,
        "asset": (sum_by_asset(missing.astype(numpy.int64)) > 0).rename(
            asset_id="asset"
        ),
    }
    if "total_cost" in result:
        masks["total"] = missing.any("split")
    if labels is not None:
        named = ~pandas.isna(labels)
        grouped = missing.isel(split=named).assign_coords(
            model_group=("split", labels[named])
        )
        masks["group"] = sum_by_asset(grouped.astype(numpy.int64), "model_group") > 0
    result["split_fraction"] = result.split_fraction.where(~missing)
    for level, mask in masks.items():
        result[f"{level}_cost"] = result[f"{level}_cost"].where(~mask)
        if f"{level}_ead" in result:
            result[f"{level}_ead"] = result[f"{level}_ead"].where(~mask.any(event_dim))
    if "total_samples" in result:
        result["total_samples"] = result.total_samples.where(~masks["total"])
    return result


def _active_splits(exposure, intensity, model, models, by, nan):
    axes = set(intensity.dims) - {"split"}
    nonzero = intensity != 0
    if nan == "propagate":
        nonzero = nonzero & intensity.notnull()
    active = nonzero.any(dim=axes)
    if models is None:
        return active | (model is None or not _zero_at_zero(model.curves.values()))
    if by is None:
        return active | True

    labels = _group_labels(exposure, by)
    dry_at_zero = [
        label
        for label, model in models.items()
        if model is not None and _zero_at_zero(model.curves.values())
    ]
    zero = [label for label, model in models.items() if model is None]
    if not zero:
        return active | xarray.DataArray(~numpy.isin(labels, dry_at_zero), dims="split")
    invalid = (intensity < 0) | numpy.isinf(intensity)
    if nan == "raise":
        invalid = invalid | intensity.isnull()
    known_zero = xarray.DataArray(numpy.isin(labels, zero), dims="split")
    return xarray.where(
        known_zero,
        invalid.any(dim=axes),
        active | xarray.DataArray(~numpy.isin(labels, dry_at_zero), dims="split"),
    )


def _zero_at_zero(curves):
    return all(
        (numpy.asarray(curve.damage_fraction(numpy.zeros(1)), dtype=float) <= 0).all()
        for curve in curves
    )


@_validate
def _ead_weights(return_periods: _ReturnPeriods) -> numpy.ndarray:
    """The EAD weight of each event: EAD is linear in event damages."""
    p = 1.0 / return_periods
    order = numpy.argsort(p, kind="stable")
    weights = numpy.empty(len(p))
    weights[order] = _integrate_sorted_ead(numpy.eye(len(p)), p[order])
    return weights


def expected_annual_damage(
    damage: xarray.DataArray, dim: Hashable = "event"
) -> xarray.DataArray:
    """Integrate damage over events to expected annual damage (EAD).

    Damage is assumed linear in the natural logarithm of annual exceedance
    probability (AEP) between events, integrated analytically, with constant
    extrapolation from the rarest event to zero probability and no
    extrapolation beyond the most frequent event. Integrate samples, then
    summarise: quantiles of EAD are not EAD of quantiles.

    Parameters
    ----------
    damage : xarray.DataArray
        Damage, with a ``return_period`` coordinate on ``dim``: return
        periods of the events in years, in any order, finite, unique and at
        least one year. Return period is taken as ``1 / AEP``. If the hazard
        data instead defines return period R as the mean recurrence interval
        of events exceeding a threshold, convert it: for example, for a
        Poisson process R = 2 years is AEP ~0.393 or return period ~2.54.
    dim : Hashable, default "event"
        Dimension of the events.

    Returns
    -------
    xarray.DataArray
        EAD, without ``dim``.
    """
    if "return_period" not in damage.coords or damage["return_period"].dims != (dim,):
        raise ValueError(f"damage must have a return_period coordinate on {dim}")
    weights = _ead_weights(return_periods=damage["return_period"].values)
    return xarray.dot(
        damage.drop_vars("return_period"), xarray.DataArray(weights, dims=dim), dim=dim
    )


@_validate
def summarise_event_set(
    damage: xarray.DataArray,
    *,
    event_dim: Hashable = "event",
    n_years: Annotated[float, Field(gt=0, allow_inf_nan=False)],
    probabilities: _Probabilities,
    event_year: xarray.DataArray | None = None,
    sample_dim: Hashable = "sample",
    quantiles: _Quantiles | None = None,
) -> xarray.Dataset:
    """Calculate EAD and exceedance curves from a simulated event set.

    Use this for a set of events simulated over many years, and
    :func:`expected_annual_damage` for hazard maps at a few return periods.

    Everything is calculated within each sample, and quantiles are taken last.
    So sum damage to the groups of interest before calling this function: a
    quantile of a group's EAD or exceedance is not the sum of its members'
    quantiles.

    Parameters
    ----------
    damage : xarray.DataArray
        Non-negative damage in each event, with unique event labels as the
        coordinate of ``event_dim``. Any other dimensions, such as samples and
        groups, are kept. Events which cause no damage can be left out.
    event_dim : hashable, default "event"
        Dimension of the events.
    n_years : float
        Number of years the event set represents, including those with no
        events.
    probabilities : Sequence[float]
        Unique annual exceedance probabilities, between 0 and 1.
    event_year : xarray.DataArray, optional
        Simulated year of each event, with event labels as the coordinate of
        ``event_dim``. Events are matched to ``damage`` by label. All events
        with the same year must belong to one simulated timeline: if parts of
        an event set, such as regions, were simulated independently, summarise
        each part separately. Without this, ``aggregate_exceedance`` is not
        calculated.
    sample_dim : hashable, default "sample"
        Dimension of the samples, needed only with ``quantiles``.
    quantiles : Sequence[float], optional
        Quantiles in [0, 1] to take over samples. By default, keep the samples.

    Returns
    -------
    xarray.Dataset
        - ``ead``, expected annual damage: total damage divided by ``n_years``
        - ``occurrence_exceedance``, the damage which the largest single event
          in a year equals or exceeds with each probability
        - ``aggregate_exceedance``, the damage which the total over a year
          equals or exceeds with each probability

        Exceedances have a ``probability`` dimension, with ``return_period``
        (``1 / probability``) as another coordinate. With ``quantiles``, all
        have a ``quantile`` dimension in place of ``sample_dim``. If damage is
        NaN in any event, all results for that sample and group are NaN.

    Raises
    ------
    ValueError
        If an event has no year, if the events have more distinct years than
        ``n_years``, or if a probability is too small to estimate from
        ``n_years``. Negative or infinite damage is rejected now if in memory,
        otherwise when computed.

    Notes
    -----
    Exceedances are ranked values, not interpolated. The k-th largest annual
    total, counting years without damage as zero, has probability
    ``k / n_years``. The k-th largest event occurs ``k / n_years`` times a
    year, so with independent events, the probability of at least one as large
    in a year is ``1 - exp(-k / n_years)``. Where a probability falls between
    two ranks, the result is the larger damage.
    """
    if event_dim not in damage.dims:
        raise ValueError(f"damage must have dimension {event_dim}")
    events = _event_index(damage, event_dim, "damage")
    if damage.chunks:
        damage = damage.chunk({event_dim: -1})  # to rank over all events
    damage = xarray.apply_ufunc(
        partial(_checked, name="damage", allow_nan=True),
        damage.drop_vars(damage[event_dim].coords),
        dask="parallelized",
        output_dtypes=[damage.dtype],
    )

    occurrence_ranks = _exceedance_ranks(-numpy.log1p(-probabilities), n_years)
    result = {
        "ead": damage.sum(event_dim, skipna=False) / n_years,
        "occurrence_exceedance": _ranked_damage(damage, occurrence_ranks, event_dim),
    }
    if event_year is not None:
        years = _event_years(event_year, events, event_dim, n_years)
        result["aggregate_exceedance"] = _ranked_damage(
            damage, _exceedance_ranks(probabilities, n_years), event_dim, years
        )
    result = xarray.Dataset(result).assign_coords(
        probability=probabilities, return_period=("probability", 1 / probabilities)
    )
    return (
        result
        if quantiles is None
        else summarise_samples(result, quantiles, sample_dim)
    )


def _event_index(array, event_dim, name):
    if event_dim not in array.indexes:
        raise ValueError(f"{name} must have event labels as the {event_dim} coordinate")
    events = array.indexes[event_dim]
    if not events.is_unique:
        raise ValueError(f"{name} must have unique {event_dim} labels")
    return events


def _event_years(event_year, events, event_dim, n_years):
    """An integer code for the year of each of ``events``."""
    if event_year.dims != (event_dim,):
        raise ValueError(f"event_year must have the single dimension {event_dim}")
    position = _event_index(event_year, event_dim, "event_year").get_indexer(events)
    codes, years = pandas.factorize(event_year.values)  # -1 where missing
    if len(years) > n_years:
        raise ValueError(
            f"event_year has {len(years)} distinct years, more than n_years={n_years:g}"
        )
    unknown = position < 0
    unknown[~unknown] = codes[position[~unknown]] < 0
    if unknown.any():
        raise ValueError(
            f"{unknown.sum()} events in damage have no year in event_year, "
            f"including {events[unknown][0]!r}"
        )
    return codes[position]


def _exceedance_ranks(frequency, n_years):
    """Rank, from 1 for the largest, of values exceeded at an annual frequency."""
    # Allow for rounding just below a whole rank
    ranks = numpy.floor(frequency * n_years + 1e-9).astype(int)
    if (ranks < 1).any():
        raise ValueError(
            f"probabilities must be at least about 1 / n_years ({1 / n_years:g}): "
            "rarer damage cannot be estimated from the event set"
        )
    return ranks


def _ranked_damage(damage, ranks, event_dim, years=None):
    return xarray.apply_ufunc(
        _largest,
        damage,
        input_core_dims=[[event_dim]],
        output_core_dims=[["probability"]],
        kwargs={"ranks": ranks, "groups": years},
        dask="parallelized",
        output_dtypes=[float],
        dask_gufunc_kwargs={"output_sizes": {"probability": len(ranks)}},
    )


def _largest(values, ranks, groups=None):
    """The values at each rank, largest first, over the last axis: (..., e) ->
    (..., r). Zero beyond the last value, and all NaN if any value is NaN.
    With ``groups``, an integer for each value, rank the total of each group."""
    if groups is None or not len(groups):
        ranked = values.astype(float)
    else:
        order = numpy.argsort(groups, kind="stable")
        starts = numpy.flatnonzero(numpy.diff(groups[order], prepend=-1))
        ranked = numpy.add.reduceat(values[..., order].astype(float), starts, axis=-1)
    ranked.sort(axis=-1)  # NaN sorts last
    n = ranked.shape[-1]
    result = numpy.zeros((*ranked.shape[:-1], len(ranks)))
    present = ranks <= n
    result[..., present] = ranked[..., n - ranks[present]]
    if n:
        result[numpy.isnan(ranked[..., -1])] = numpy.nan
    return result
