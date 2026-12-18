"""Make synthetic data for benchmarking overlays: flood depth rasters and roads.

Run:
    python scripts/make_benchmark_data.py OUTPUT_DIR [--features 40000]

Writes to OUTPUT_DIR:

- ``depth_rp{rp}.tif``: flood depth rasters for six return periods, float32,
  tiled and LZW-compressed like many published hazard maps, on a 1 arcsecond
  grid (by default 40,000 × 20,000 cells, about 11 × 5.5 degrees). Sea cells
  are nodata; floods follow a smooth random field, wider for rarer floods.
- ``roads.parquet``: roads as GeoParquet, sorted along a Hilbert curve, with a
  ``bbox`` covering column. Most roads are dense street grids in towns, where
  many pieces fall in the same cells; the rest wander between towns.

Benchmark an overlay of the data with ``scripts/benchmark_overlay.py``.
Generating the default size takes about two minutes and 800 MB of disk.
"""

import argparse
import time
from pathlib import Path

import geopandas
import numpy
import rasterio
import shapely
from rasterio.transform import Affine
from rasterio.windows import Window

RETURN_PERIODS = (20, 50, 100, 200, 500, 1500)
# flood potential above which each return period's flood is wet
THRESHOLDS = {20: 2.2, 50: 2.0, 100: 1.85, 200: 1.7, 500: 1.5, 1500: 1.3}
RESOLUTION = 1 / 3600
BLOCK = 512
COARSE = 64  # cells per side of the coarse fields' cells
NODATA = -3.4e38


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("output", type=Path)
    parser.add_argument("--features", type=int, default=40_000)
    parser.add_argument("--width", type=int, default=40_000, help="raster cells")
    parser.add_argument("--height", type=int, default=20_000, help="raster cells")
    parser.add_argument("--towns", type=int, default=300)
    parser.add_argument(
        "--town-share",
        type=float,
        default=0.8,
        help="share of features that are town streets",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--skip-rasters", action="store_true")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)

    rng = numpy.random.default_rng(args.seed)
    transform = Affine(
        RESOLUTION, 0, 30.0, 0, -RESOLUTION, 5.0 + args.height * RESOLUTION
    )
    land, flood = coarse_fields(args.width, args.height, rng)

    start = time.time()
    if not args.skip_rasters:
        for rp in RETURN_PERIODS:
            write_raster(
                args.output / f"depth_rp{rp}.tif", rp, land, flood, transform, args
            )
            print(f"Wrote depth_rp{rp}.tif, {time.time() - start:.0f} s", flush=True)

    roads = make_roads(args, transform, land, rng)
    roads.to_parquet(
        args.output / "roads.parquet",
        geometry_encoding="WKB",
        row_group_size=20_000,
        write_covering_bbox=True,
    )
    print(
        f"Wrote roads.parquet: {len(roads)} roads, "
        f"{(roads.road_type == 'street').sum()} of them streets in "
        f"{args.towns} towns, {shapely.length(roads.geometry.values).sum() / RESOLUTION:,.0f} cells long"
    )


def coarse_fields(width, height, rng):
    """Smooth random fields on a coarse grid: a land mask and flood potential"""

    def smooth(a, times):
        for _ in range(times):
            a = (
                a
                + numpy.roll(a, 1, 0)
                + numpy.roll(a, -1, 0)
                + numpy.roll(a, 1, 1)
                + numpy.roll(a, -1, 1)
            ) / 5
        return a

    shape = (-(-height // COARSE), -(-width // COARSE))
    land = smooth(rng.standard_normal(shape), 30) > -0.05
    flood = smooth(rng.standard_normal(shape), 3)
    flood = (flood - flood.mean()) / flood.std()
    return land, flood


def write_raster(path, rp, land, flood, transform, args):
    profile = {
        "driver": "GTiff",
        "width": args.width,
        "height": args.height,
        "count": 1,
        "dtype": "float32",
        "crs": "EPSG:4326",
        "transform": transform,
        "nodata": NODATA,
        "tiled": True,
        "blockxsize": BLOCK,
        "blockysize": BLOCK,
        "compress": "LZW",
        "BIGTIFF": "YES",
    }
    rng = numpy.random.default_rng(rp)
    with rasterio.open(path, "w", **profile) as dataset:
        for row in range(0, args.height, BLOCK):
            for col in range(0, args.width, BLOCK):
                h, w = min(BLOCK, args.height - row), min(BLOCK, args.width - col)
                coarse = (
                    slice(row // COARSE, (row + h - 1) // COARSE + 1),
                    slice(col // COARSE, (col + w - 1) // COARSE + 1),
                )
                is_land = upsample(land[coarse])[:h, :w]
                potential = upsample(flood[coarse])[:h, :w]
                depth = numpy.where(is_land, 0, NODATA).astype("float32")
                wet = is_land & (potential > THRESHOLDS[rp])
                depth[wet] = (potential[wet] - THRESHOLDS[rp]) * 2 + rng.random(
                    wet.sum()
                ) * 0.3
                dataset.write(depth[None], window=Window(col, row, w, h))


def upsample(a):
    return numpy.repeat(numpy.repeat(a, COARSE, 0), COARSE, 1)


def make_roads(args, transform, land, rng):
    n_streets = int(args.features * args.town_share)
    n_rural = args.features - n_streets
    margin = 0.1
    xmin, ymax = transform.c, transform.f
    xmax = xmin + args.width * RESOLUTION
    ymin = ymax - args.height * RESOLUTION

    # towns on land, each a street grid within a few km of its centre
    candidates = numpy.column_stack(
        [
            rng.uniform(xmin + margin, xmax - margin, args.towns * 20),
            rng.uniform(ymin + margin, ymax - margin, args.towns * 20),
        ]
    )
    rows = ((ymax - candidates[:, 1]) / RESOLUTION // COARSE).astype(int)
    cols = ((candidates[:, 0] - xmin) / RESOLUTION // COARSE).astype(int)
    towns = candidates[land[rows, cols]][: args.towns]
    # town radius, in cells: a few large towns, many small
    radius = rng.pareto(1.5, len(towns)) * 10 + 15

    town = rng.integers(0, len(towns), n_streets)
    offset = rng.normal(0, 1, (n_streets, 2)) * radius[town, None] / 3
    # streets run east-west or north-south, 3 to 30 cells long
    length = rng.uniform(3, 30, n_streets)
    east = rng.random(n_streets) < 0.5
    step = numpy.where(east[:, None], [[1.0, 0.0]], [[0.0, 1.0]]) * length[:, None]
    start = towns[town] + offset * RESOLUTION
    middle = (
        start + step * RESOLUTION / 2 + rng.normal(0, 0.5, (n_streets, 2)) * RESOLUTION
    )
    end = start + step * RESOLUTION
    streets = shapely.linestrings(numpy.stack([start, middle, end], axis=1))

    # rural roads: random walks with drift, from a town outwards
    vertices = rng.integers(4, 16, n_rural)
    origin = towns[rng.integers(0, len(towns), n_rural)] + rng.normal(
        0, 0.08, (n_rural, 2)
    )
    drift = rng.normal(0, 3, (n_rural, 2))
    index = numpy.repeat(numpy.arange(n_rural), vertices)
    steps = rng.normal(0, 4, (len(index), 2)) + drift[index]
    first = numpy.r_[0, numpy.cumsum(vertices)[:-1]]
    steps[first] = 0
    cumulative = numpy.cumsum(steps, axis=0)
    cumulative -= numpy.repeat(cumulative[first], vertices, axis=0)
    coords = origin[index] + cumulative * RESOLUTION
    rural = shapely.linestrings(coords, indices=index)

    roads = geopandas.GeoDataFrame(
        {
            "road_type": ["street"] * n_streets + ["rural"] * n_rural,
        },
        geometry=numpy.concatenate([streets, rural]),
        crs="EPSG:4326",
    )
    roads = roads.clip((xmin, ymin, xmax, ymax))
    roads = roads.iloc[
        numpy.argsort(roads.geometry.hilbert_distance().to_numpy(), kind="stable")
    ]
    roads.insert(0, "id", numpy.arange(len(roads), dtype="int64"))
    return roads.reset_index(drop=True)


if __name__ == "__main__":
    main()
