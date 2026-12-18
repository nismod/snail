import argparse
import logging
import os
import sys
import warnings
from pathlib import Path

import pandas

from snail._deprecation import REMOVED_IN
from snail.grid import GridDefinition
from snail.io import (
    arrow_crs,
    is_parquet,
    open_feature_batches,
    read_layer_names,
    write_feature_batches,
    write_split_dataset,
)
from snail.operations import overlay
from snail.operations import split as split_along
from snail.rasters import parse_bands, raster_key

# Module-level logger
logger = logging.getLogger(__name__)


def _add_paired_arguments(parser):
    parser.add_argument(
        "--id-column",
        type=str,
        required=False,
        help="Feature column identifying each piece's feature in the Zarr store "
        "(default: pieces are labelled by split_id and cell indices only)",
    )
    parser.add_argument(
        "--coords",
        type=str,
        nargs="+",
        default=(),
        help="Other feature columns to label pieces with in the Zarr store",
    )


def _add_lazy_rasters_argument(parser):
    # accepted and ignored until 0.8: rasters are always read in windows
    parser.add_argument("--lazy-rasters", action="store_true", help=argparse.SUPPRESS)


def _check_paired_output(output):
    """Exit unless paired output can be written next to ``output``"""
    if not is_parquet(output):
        sys.exit(
            "Error: Expected a GeoParquet (.parquet, .geoparquet or .gpq) output to "
            "pair with a Zarr store"
        )


def _write(splits, output, *, layer=None, zarr_path=None, args=None):
    if zarr_path is None:
        write_feature_batches(splits, output, layer=layer)
        return
    logger.info("Writing %s and %s", output, zarr_path)
    try:
        write_split_dataset(
            splits,
            output,
            zarr_path,
            id_column=args.id_column,
            coords=args.coords,
            chunk_size=args.batch_size,
        )
    except ValueError as error:
        sys.exit(f"Error: Writing {output} and {zarr_path}: {error}")


def snail(args=None):
    """snail command"""
    parser = argparse.ArgumentParser(prog="snail")
    parser.add_argument("--verbose", "-v", action="count", default=0)
    # accepted and ignored until 0.8: there is one splitter
    parser.add_argument(
        "-x", "--experimental", action="store_true", help=argparse.SUPPRESS
    )
    subparsers = parser.add_subparsers(help="Run a command")

    parser_split = subparsers.add_parser(
        "split", help="Split vector features on a regular grid"
    )
    parser_split.add_argument(
        "-f",
        "--features",
        type=str,
        required=True,
        help="File with vector features to split",
    )
    parser_split.add_argument(
        "-l",
        "--layer",
        type=str,
        required=False,
        help="Layer in file with vector features to split",
    )
    parser_split.add_argument(
        "--all-layers",
        action="store_true",
        help="Split all layers in the vector file, writing each to a layer of a GeoPackage output",
    )
    parser_split.add_argument(
        "-r",
        "--raster",
        type=str,
        required=False,
        help="Raster file/s to use as definition of splitting grid",
    )
    parser_split.add_argument(
        "-t",
        "--transform",
        type=float,
        required=False,
        nargs=6,
        help="""Affine transform of splitting grid.

        For example:
            {cell width} {zero} {top-left x coordinate} {zero} {cell height} {top-left y coordinate}
        """,
    )
    parser_split.add_argument(
        "-w",
        "--width",
        type=int,
        required=False,
        help="Width of splitting grid (number of columns)",
    )
    parser_split.add_argument(
        "-g",
        "--height",
        type=int,
        required=False,
        help="Height of splitting grid (number of rows)",
    )
    parser_split.add_argument(
        "-a",
        "--attribute",
        action="store_true",
        help="Attribute raster values to split output",
    )
    parser_split.add_argument(
        "-b",
        "--band",
        type=int,
        required=False,
        nargs="+",
        help="Raster file band/s to use if attributing values",
    )
    parser_split.add_argument(
        "-c",
        "--column",
        type=str,
        required=False,
        help="Column name to use when attributing raster values, defaults to "
        "raster filename stem. Values from a multi-band raster are attributed "
        "in one column per band, named '{column}_band_{n}'",
    )
    parser_split.add_argument(
        "--max-raster-memory-mb",
        type=float,
        default=256,
        help="Total MiB of planned raster read windows across threads (default: 256)",
    )
    parser_split.add_argument(
        "--threads",
        type=int,
        default=None,
        help="Threads reading raster windows (default: half the CPUs, 1 to 4)",
    )
    parser_split.add_argument(
        "--batch-size",
        type=int,
        default=65_536,
        help="Maximum feature/split rows per streaming batch (default: 65536)",
    )
    parser_split.add_argument(
        "-o",
        "--output",
        type=str,
        required=True,
        help="Output file (any geopandas-supported format, or GeoParquet if "
        "the extension is '.parquet', '.geoparquet' or '.gpq')",
    )
    parser_split.add_argument(
        "-z",
        "--output-zarr",
        type=str,
        required=False,
        help="Zarr store to write raster values to, beside a GeoParquet "
        "--output holding the split features (requires --attribute)",
    )
    _add_paired_arguments(parser_split)
    _add_lazy_rasters_argument(parser_split)
    parser_split.set_defaults(func=split)

    parser_process = subparsers.add_parser(
        "process", help="Split vectors and attribute raster values"
    )
    parser_process.add_argument(
        "-d",
        "--directory",
        type=str,
        help="Path to data directory for vector and raster paths",
    )
    parser_process.add_argument(
        "-fs",
        "--features",
        type=str,
        required=True,
        help="CSV file with vector layers",
    )
    parser_process.add_argument(
        "-rs",
        "--rasters",
        type=str,
        required=True,
        help="CSV file with raster layers",
    )
    parser_process.add_argument(
        "--max-raster-memory-mb",
        type=float,
        default=256,
        help="Total MiB of planned raster read windows across threads (default: 256)",
    )
    parser_process.add_argument(
        "--threads",
        type=int,
        default=None,
        help="Threads reading raster windows (default: half the CPUs, 1 to 4)",
    )
    parser_process.add_argument(
        "--batch-size",
        type=int,
        default=65_536,
        help="Maximum feature/split rows per streaming batch (default: 65536)",
    )
    parser_process.add_argument(
        "-z",
        "--output-zarr",
        action="store_true",
        help="Write raster values to a Zarr store beside each GeoParquet "
        "output, named as the output with a '.zarr' extension",
    )
    _add_paired_arguments(parser_process)
    _add_lazy_rasters_argument(parser_process)
    parser_process.set_defaults(func=process)

    args = parser.parse_args(args)
    for option, given in [
        ("-x/--experimental", args.experimental),
        ("--lazy-rasters", getattr(args, "lazy_rasters", False)),
    ]:
        if given:
            warnings.warn(
                f"{option} is deprecated, has no effect, and will be removed in "
                f"snail {REMOVED_IN}",
                FutureWarning,
                stacklevel=2,
            )

    # Enable logging
    if args.verbose > 2:
        level = logging.DEBUG
    elif args.verbose > 1:
        level = logging.INFO
    elif args.verbose > 0:
        level = logging.WARNING
    else:
        level = logging.ERROR

    if args.verbose > 0:
        logformat = "%(asctime)s %(levelname)s %(message)s"
    else:
        logformat = "%(message)s"

    logging.basicConfig(
        format=logformat,
        level=level,
    )

    logger.debug("Called with %s", args)

    # Call the subcommand function
    logger.info("Start.")
    try:
        args.func(args)
    except AttributeError as e:
        if "no attribute 'func'" in str(e):
            parser.print_help()
        else:
            raise
    logger.info("Done.")


def split(args):
    """snail split command"""
    if args.layer and args.all_layers:
        sys.exit("Error: Expected either --layer or --all-layers, not both")

    if args.raster:
        grid = GridDefinition.from_raster(args.raster)
    else:
        width = args.width
        height = args.height
        affine_transform = args.transform
        if width is None or height is None or affine_transform is None:
            sys.exit(
                "Error: Expected either a raster file or transform, width and height of splitting grid"
            )
        grid = None  # read CRS from features
    logger.info(f"Splitting {grid=}")

    if args.output_zarr is not None:
        if not (args.attribute and args.raster):
            sys.exit("Error: Expected --attribute and --raster to write --output-zarr")
        if args.all_layers:
            sys.exit("Error: Expected a single layer to write --output-zarr")
        _check_paired_output(args.output)

    if args.all_layers:
        if Path(args.output).suffix.lower() != ".gpkg":
            sys.exit(
                "Error: Expected a GeoPackage (.gpkg) output to hold multiple layers with --all-layers"
            )
        layers = read_layer_names(args.features)
    else:
        layers = [args.layer]

    for layer in layers:
        with open_feature_batches(
            Path(args.features), layer, args.batch_size
        ) as features:
            if grid is None:
                layer_grid = GridDefinition(
                    arrow_crs(features.schema),
                    width,
                    height,
                    tuple(affine_transform),
                )
            else:
                layer_grid = grid

            if args.attribute and args.raster:
                key = raster_key(args.raster) if args.column is None else args.column
                splits = overlay(
                    features,
                    {key: args.raster},
                    bands=args.band,
                    max_raster_memory_mb=args.max_raster_memory_mb,
                    batch_size=args.batch_size,
                    threads=args.threads,
                )
            else:
                splits = split_along(features, layer_grid, batch_size=args.batch_size)

            _write(
                splits,
                args.output,
                layer=layer if args.all_layers else None,
                zarr_path=args.output_zarr,
                args=args,
            )


def process(args):
    """snail process command"""
    # data directory
    dirname = args.directory

    # read rasters table
    rasters = _read_csv_or_quit(args.rasters)

    # fix up path relative to dirname
    rasters.path = rasters.path.apply(_join_dirname, args=(dirname,))

    # parse "1,2,3" band indices to tuple if present
    if "bands" in rasters.columns:
        rasters.bands = rasters.bands.apply(parse_bands)

    # read features table
    vector_layers = _read_csv_or_quit(args.features)
    vector_layers.path = vector_layers.path.apply(_join_dirname, args=(dirname,))

    # expand any wildcard ("*") layer rows to a row per layer in the file
    vector_layers = _expand_layers(vector_layers)

    # fill in default output paths where not specified
    rasters_name = Path(args.rasters).stem
    vector_layers = _fill_output_paths(vector_layers, rasters_name)
    if args.output_zarr:
        for output_path in vector_layers.output_path:
            _check_paired_output(output_path)

    for vector_layer in vector_layers.itertuples():
        _process_layer(
            vector_layer,
            rasters,
            max_raster_memory_mb=args.max_raster_memory_mb,
            batch_size=args.batch_size,
            threads=args.threads,
            args=args,
        )


def _process_layer(
    vector_layer,
    rasters,
    *,
    max_raster_memory_mb: float = 256,
    batch_size: int = 65_536,
    threads: int | None = None,
    args=None,
):
    vector_path = Path(vector_layer.path)
    layer = getattr(vector_layer, "layer", None)
    if _is_missing(layer):
        layer = None
    logger.info("Processing %s layer %s", vector_path.name, layer)

    with open_feature_batches(vector_path, layer, batch_size) as features:
        logger.info("Features CRS %s", arrow_crs(features.schema))
        with_data = overlay(
            features,
            rasters,
            max_raster_memory_mb=max_raster_memory_mb,
            batch_size=batch_size,
            threads=threads,
        )
        output_path = Path(vector_layer.output_path)
        zarr_path = None
        if args is not None and args.output_zarr:
            zarr_path = output_path.with_suffix(".zarr")
        _write(with_data, output_path, zarr_path=zarr_path, args=args)


def _expand_layers(vector_layers: pandas.DataFrame) -> pandas.DataFrame:
    """Expand rows with a wildcard ("*") layer to one row per layer in the file"""
    if "layer" not in vector_layers.columns:
        return vector_layers
    rows = []
    for row in vector_layers.to_dict("records"):
        layer = row.get("layer")
        if isinstance(layer, str) and layer.strip() == "*":
            for layer_name in read_layer_names(row["path"]):
                expanded = dict(row)
                expanded["layer"] = layer_name
                # an explicit output path must vary by layer, insert the layer name
                if not _is_missing(row.get("output_path")):
                    expanded["output_path"] = _insert_layer_in_path(
                        row["output_path"], layer_name
                    )
                rows.append(expanded)
        else:
            rows.append(row)
    return pandas.DataFrame(rows)


def _insert_layer_in_path(path, layer: str) -> str:
    path = Path(path)
    return str(path.with_name(f"{path.stem}_{layer}{path.suffix}"))


def _fill_output_paths(
    vector_layers: pandas.DataFrame, rasters_name: str
) -> pandas.DataFrame:
    if "output_path" not in vector_layers.columns:
        vector_layers["output_path"] = None
    vector_layers["output_path"] = [
        (
            _default_output_path(row.get("path"), row.get("layer"), rasters_name)
            if _is_missing(row.get("output_path"))
            else row["output_path"]
        )
        for row in vector_layers.to_dict("records")
    ]
    return vector_layers


def _default_output_path(vector_path, layer, rasters_name: str) -> str:
    """Default output path, "{features_stem}_{layer}__{rasters_stem}.parquet"
    next to the input features file (layer part omitted if not specified)"""
    path = Path(vector_path)
    if _is_missing(layer):
        name = f"{path.stem}__{rasters_name}.parquet"
    else:
        name = f"{path.stem}_{layer}__{rasters_name}.parquet"
    return str(path.parent / name)


def _is_missing(value) -> bool:
    return value is None or (isinstance(value, float) and pandas.isna(value))


def _read_csv_or_quit(path) -> pandas.DataFrame:
    try:
        df = pandas.read_csv(path)
    except FileNotFoundError:
        logger.error("File not found: %s", path)
        sys.exit()
    return df


def _join_dirname(path, dirname=False):
    if dirname:
        return os.path.join(dirname, path)
    return path
