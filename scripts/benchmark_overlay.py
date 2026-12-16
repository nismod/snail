"""Time an overlay of the synthetic benchmark data.

Make the data with ``scripts/make_benchmark_data.py``, then run:
    python scripts/benchmark_overlay.py DATA_DIR [--features N] [--threads 4]

Streams the roads through snail.overlay with every raster, and reports the
pieces, the distinct cells they lie in (town streets share cells, which the
sampler reads once per batch), the pieces in a flood, the time and the peak
memory.
"""

import argparse
import resource
import time
from pathlib import Path

import numpy
import pyarrow
import pyarrow.compute
import pyarrow.parquet

import snail


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("data", type=Path)
    parser.add_argument("--features", type=int, help="overlay only the first N")
    parser.add_argument("--rasters", type=int, default=6, help="overlay only N")
    parser.add_argument("--threads", type=int)
    parser.add_argument("--max-raster-memory-mb", type=int, default=256)
    parser.add_argument("--batch-size", type=int, default=65_536)
    args = parser.parse_args()

    rasters = {
        path.stem: path
        for path in sorted(
            args.data.glob("depth_rp*.tif"),
            key=lambda path: int(path.stem.removeprefix("depth_rp")),
        )[: args.rasters]
    }
    source = pyarrow.parquet.ParquetFile(args.data / "roads.parquet")
    batches = source.iter_batches(batch_size=args.batch_size)
    if args.features is not None:
        batches = limit(batches, args.features)
    features = pyarrow.RecordBatchReader.from_batches(source.schema_arrow, batches)

    start = time.perf_counter()
    pieces = wet = 0
    cells = []
    for batch in snail.overlay(
        features,
        rasters,
        threads=args.threads,
        max_raster_memory_mb=args.max_raster_memory_mb,
        batch_size=args.batch_size,
    ):
        pieces += batch.num_rows
        i = batch.column("cell_i_0").to_numpy().astype("int64")
        j = batch.column("cell_j_0").to_numpy().astype("int64")
        cells.append(numpy.unique((j << 32) | i))
        depth = numpy.column_stack(
            [
                pyarrow.compute.fill_null(batch.column(key), 0).to_numpy()
                for key in rasters
            ]
        )
        wet += int((depth > 0).any(axis=1).sum())
    elapsed = time.perf_counter() - start

    distinct = len(numpy.unique(numpy.concatenate(cells))) if cells else 0
    peak_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    print(
        f"{pieces:,} pieces in {distinct:,} cells, {wet:,} wet; "
        f"{len(rasters)} rasters, threads={args.threads}, "
        f"batch_size={args.batch_size:,}: {elapsed:.1f} s, peak {peak_mb:,.0f} MB"
    )


def limit(batches, n):
    for batch in batches:
        if n <= 0:
            return
        yield batch.slice(0, n)
        n -= batch.num_rows


if __name__ == "__main__":
    main()
