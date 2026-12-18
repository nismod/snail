"""Profile sample_direct_damages using reproducible synthetic split data.

Run from a development environment with snail and psutil installed:
    python scripts/benchmark_damages.py
    python scripts/benchmark_damages.py --assets 1000 --samples 1000
    python scripts/benchmark_damages.py --profile /tmp/damages.prof
    python scripts/benchmark_damages.py --ead-only --no-profile
    python scripts/benchmark_damages.py --no-profile --metrics /tmp/damages.json
    python scripts/benchmark_damages.py --workers 1
    python scripts/benchmark_damages.py --assets 10000 --splits 1 --scenarios 1 --exposure-rate 0.02 --no-profile

Data generation, imports and result checks are excluded from measurements.
The first invocation measures wall time and RSS. A separate invocation reports
cProfile cumulative time (including callees) and direct time (excluding callees),
without the memory sampler, on dask's synchronous scheduler so that cProfile
sees every task. --no-profile skips this second invocation.
An optional .prof file can be opened with pstats or other profile viewers.

Process RSS is sampled every 10 ms during the measured call, including native
NumPy/SciPy memory. The reported peak is approximate and may miss shorter spikes.
Peak increase is relative to RSS after input generation; RSS includes allocator
retention and is not a count of allocated bytes. Run each workload in a fresh
process for comparisons. --metrics saves timings, sizes and RSS measurements as
JSON. Memory sampling adds a small overhead even with --no-profile.

The default call exercises a scenario dimension and weighted damage curves,
variable split counts, per-asset unit costs (folded into quantity), all
uncertainty terms, split and asset quantiles, EAD, and per-scenario totals,
computed together on dask's threaded scheduler. Peak memory grows with
--workers. It needs no geometry or raster data.
"""

import argparse
import cProfile
import gc
import json
import platform
import pstats
import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

import dask
import numpy
import pandas
import psutil
import xarray

from snail.damages import (
    DamageModel,
    PiecewiseLinearDamageCurve,
    expected_annual_damage,
    sample_direct_damages,
    sum_by_asset,
    summarise_direct_damages,
    summarise_samples,
)

RETURN_PERIODS = (20, 50, 100, 200, 500, 1500)
QUANTILES = (0.05, 0.25, 0.5, 0.75, 0.95)
COST_MEAN = 300_000.0
MIB = 1024**2
MEMORY_INTERVAL = 0.01


def positive_int(value: str) -> int:
    """Parse a positive integer for workload dimensions."""
    number = int(value)
    if number <= 0:
        raise argparse.ArgumentTypeError("must be greater than zero")
    return number


def make_workload(
    n_assets: int, n_scenarios: int, max_splits: int, seed: int, exposure_rate: float
) -> tuple[xarray.Dataset, DamageModel]:
    """Generate shared asset quantities and differing scenario/event depths."""
    rng = numpy.random.default_rng(seed)
    split_counts = rng.integers(1, max_splits + 1, size=n_assets)
    asset_ids = numpy.repeat(numpy.arange(n_assets), split_counts)
    quantities = rng.uniform(0.005, 0.2, size=len(asset_ids))
    # Per-asset unit costs, relative to the model's cost_mean
    relative_costs = rng.lognormal(0.0, 0.3, size=n_assets)
    base_depth = rng.gamma(2.0, 0.6, size=len(asset_ids))
    base_depth[rng.random(len(asset_ids)) >= exposure_rate] = 0.0

    return_periods = numpy.array(RETURN_PERIODS, dtype=float)
    event_factor = 0.4 + numpy.log(return_periods) / numpy.log(return_periods[-1])
    scenario_factor = 1.0 + 0.15 * numpy.arange(n_scenarios)
    intensity = (
        base_depth[:, None, None]
        * scenario_factor[None, :, None]
        * event_factor[None, None, :]
    )
    exposure = xarray.Dataset(
        {
            "intensity": (("split", "scenario", "event"), intensity),
            "quantity": ("split", quantities * relative_costs[asset_ids]),
        },
        coords={
            "asset_id": ("split", asset_ids),
            "scenario": [f"scenario_{i}" for i in range(n_scenarios)],
            "return_period": ("event", return_periods),
        },
    )

    depths = [0.0, 0.1, 0.5, 1.0, 2.0, 4.0, 8.0]
    curves = {
        name: PiecewiseLinearDamageCurve(
            pandas.DataFrame({"intensity": depths, "damage": fractions})
        )
        for name, fractions in {
            "low": [0.0, 0.0, 0.01, 0.08, 0.2, 0.5, 0.8],
            "central": [0.0, 0.01, 0.05, 0.2, 0.45, 0.8, 1.0],
            "high": [0.0, 0.03, 0.15, 0.4, 0.7, 1.0, 1.0],
        }.items()
    }
    model = DamageModel(
        curves=curves,
        curve_weights={"low": 0.2, "central": 0.5, "high": 0.3},
        cost_mean=COST_MEAN,
        cost_asset_cv=0.2,
        cost_systemic_cv=0.25,
        hazard_cv=0.15,
        eta_sd=0.15,
    )
    return exposure, model


def run(
    exposure: xarray.Dataset,
    model: DamageModel,
    n_samples: int,
    seed: int,
    ead_only: bool,
) -> dict[str, xarray.DataArray]:
    """Run the measured invocation: sampling, aggregation and summaries."""
    if not ead_only:
        return dict(
            summarise_direct_damages(
                exposure,
                model,
                quantiles=QUANTILES,
                n_samples=n_samples,
                seed=seed,
                keep_total_samples=True,
            )
            .compute()
            .data_vars
        )
    cost = sample_direct_damages(exposure, model, n_samples=n_samples, seed=seed)
    asset = sum_by_asset(cost.damage_cost)
    total = asset.sum("asset_id", skipna=False)  # cheaper than summing splits
    summaries = {
        "asset_ead": expected_annual_damage(asset),
        "total_ead": expected_annual_damage(total),
    }
    lazy = {name: summarise_samples(x, QUANTILES) for name, x in summaries.items()}
    return dict(zip(lazy, dask.compute(*lazy.values())))


def check_result(
    result: dict[str, xarray.DataArray],
    n_assets: int,
    n_splits: int,
    n_scenarios: int,
    n_samples: int,
    ead_only: bool,
) -> None:
    """Check that the workload produced complete, finite quantile summaries."""
    n_events, n_q = len(RETURN_PERIODS), len(QUANTILES)
    expected_shapes = {
        "asset_ead": (n_assets, n_scenarios, n_q),
        "total_ead": (n_scenarios, n_q),
    }
    if not ead_only:
        expected_shapes |= {
            "split_fraction": (n_splits, n_scenarios, n_events, n_q),
            "split_cost": (n_splits, n_scenarios, n_events, n_q),
            "split_ead": (n_splits, n_scenarios, n_q),
            "asset_cost": (n_assets, n_scenarios, n_events, n_q),
            "total_cost": (n_scenarios, n_events, n_q),
            "total_samples": (n_scenarios, n_events, n_samples),
        }
    assert result.keys() == expected_shapes.keys()
    for name, shape in expected_shapes.items():
        values = result[name].values
        assert values.shape == shape, (name, values.shape)
        assert numpy.isfinite(values).all() and (values >= 0).all(), name
        if name != "total_samples":
            assert (numpy.diff(values, axis=-1) >= 0).all(), name


@contextmanager
def monitor_rss() -> Iterator[dict[str, int]]:
    """Sample resident process memory during the call, excluding setup/checks."""
    process = psutil.Process()
    before = process.memory_info().rss
    memory = {"rss_before_bytes": before, "peak_rss_bytes": before}
    stopped = threading.Event()

    def sample() -> None:
        while not stopped.wait(MEMORY_INTERVAL):
            memory["peak_rss_bytes"] = max(
                memory["peak_rss_bytes"], process.memory_info().rss
            )

    sampler = threading.Thread(target=sample, daemon=True)
    sampler.start()
    try:
        yield memory
    finally:
        stopped.set()
        sampler.join()
        memory["rss_after_bytes"] = process.memory_info().rss
        memory["peak_rss_bytes"] = max(
            memory["peak_rss_bytes"], memory["rss_after_bytes"]
        )
        memory["peak_rss_increase_bytes"] = memory["peak_rss_bytes"] - before


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets", type=positive_int, default=500)
    parser.add_argument("--scenarios", type=positive_int, default=3)
    parser.add_argument(
        "--splits",
        type=positive_int,
        default=8,
        help="maximum splits per asset (counts are sampled uniformly from 1 to this value)",
    )
    parser.add_argument("--samples", type=positive_int, default=1000)
    parser.add_argument("--exposure-rate", type=float, default=0.75)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--workers", type=positive_int, help="dask threads (default: one per core)"
    )
    parser.add_argument(
        "--ead-only", action="store_true", help="omit per-event quantile summaries"
    )
    parser.add_argument(
        "--no-profile",
        action="store_true",
        help="skip the separate cProfile invocation",
    )
    parser.add_argument(
        "--profile", type=Path, help="save cProfile statistics to this file"
    )
    parser.add_argument(
        "--top", type=positive_int, default=20, help="rows per profile table"
    )
    parser.add_argument(
        "--metrics", type=Path, help="save timing and memory measurements as JSON"
    )
    args = parser.parse_args()
    if args.no_profile and args.profile is not None:
        parser.error("--profile cannot be combined with --no-profile")
    if not 0 <= args.exposure_rate <= 1:
        parser.error("--exposure-rate must be between 0 and 1")

    exposure, model = make_workload(
        args.assets, args.scenarios, args.splits, args.seed, args.exposure_rate
    )
    print(
        f"Python {platform.python_version()}, NumPy {numpy.__version__}, "
        f"xarray {xarray.__version__}, dask {dask.__version__}"
    )
    print(
        f"{args.assets:,} assets x {args.scenarios} scenarios; "
        f"{exposure.sizes['split']:,} splits; {len(RETURN_PERIODS)} events; "
        f"{len(model.curves)} curves; {args.samples:,} samples; "
        f"{args.exposure_rate:.1%} target exposure"
    )
    input_bytes = int(exposure.nbytes)
    print(f"Input Dataset: {input_bytes / MIB:.2f} MiB")
    print(
        f"Summaries: {'EAD only' if args.ead_only else 'events and EAD'}; totals enabled"
    )
    print("Timing sample_direct_damages and summaries; setup excluded.", flush=True)

    profiler = None if args.no_profile else cProfile.Profile()
    measured = (exposure, model, args.samples, args.seed, args.ead_only)
    gc.collect()
    with monitor_rss() as memory, dask.config.set(num_workers=args.workers):
        started = time.perf_counter()
        result = run(*measured)
        elapsed = time.perf_counter() - started
    print(f"Elapsed: {elapsed:.3f} s (RSS sampling enabled; no cProfile overhead)")
    print(
        f"Process RSS: before {memory['rss_before_bytes'] / MIB:.2f} MiB; "
        f"sampled peak {memory['peak_rss_bytes'] / MIB:.2f} MiB; "
        f"peak increase {memory['peak_rss_increase_bytes'] / MIB:.2f} MiB; "
        f"after {memory['rss_after_bytes'] / MIB:.2f} MiB"
    )

    check_result(
        result,
        args.assets,
        exposure.sizes["split"],
        args.scenarios,
        args.samples,
        args.ead_only,
    )
    result_bytes = int(sum(x.nbytes for x in result.values()))
    print(f"Result arrays: {result_bytes / MIB:.2f} MiB")
    print("Result checks passed. Total EAD summaries (first 10 scenarios):")
    total_ead = result["total_ead"].isel(scenario=slice(10))
    print(total_ead.to_pandas().to_string())
    if profiler is not None:
        print("Profiling a separate invocation; RSS sampling is stopped.", flush=True)
        started = time.perf_counter()
        with dask.config.set(scheduler="synchronous"):
            profiler.runcall(run, *measured)
        profiled_elapsed = time.perf_counter() - started
        print(
            f"Profiled elapsed: {profiled_elapsed:.3f} s (includes cProfile overhead)"
        )
    if args.metrics is not None:
        metrics = {
            "assets": args.assets,
            "scenarios": args.scenarios,
            "max_splits": args.splits,
            "samples": args.samples,
            "exposure_rate": args.exposure_rate,
            "seed": args.seed,
            "events": len(RETURN_PERIODS),
            "curves": len(model.curves),
            "splits": exposure.sizes["split"],
            "workers": args.workers,
            "ead_only": args.ead_only,
            "profiled": profiler is not None,
            "elapsed_seconds": elapsed,
            "memory_interval_seconds": MEMORY_INTERVAL,
            "input_bytes": input_bytes,
            "result_bytes": result_bytes,
            **memory,
        }
        if profiler is not None:
            metrics["profiled_seconds"] = profiled_elapsed
        args.metrics.parent.mkdir(parents=True, exist_ok=True)
        args.metrics.write_text(json.dumps(metrics, indent=2) + "\n")
        print(f"\nMetrics saved to {args.metrics}")
    if profiler is not None:
        if args.profile is not None:
            args.profile.parent.mkdir(parents=True, exist_ok=True)
            profiler.dump_stats(str(args.profile))
            print(f"\nProfile saved to {args.profile}")
        stats = pstats.Stats(profiler).strip_dirs()
        print("\nCumulative time (includes callees; rows overlap):")
        stats.sort_stats(pstats.SortKey.CUMULATIVE).print_stats(args.top)
        print("\nDirect time (excludes callees):")
        stats.sort_stats(pstats.SortKey.TIME).print_stats(args.top)


if __name__ == "__main__":
    main()
