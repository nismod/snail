"""The regular grid of a raster: its shape, transform and CRS"""

import math
from dataclasses import dataclass, field

import numpy
import pyproj
import pyproj.exceptions
import rasterio
import rasterio.crs
import rioxarray  # noqa: F401  # register the xarray .rio accessor
import xarray

#: Metadata of the Zarr conventions followed by
#: :meth:`GridDefinition.to_geozarr_attrs`, as they ask to be declared
ZARR_CONVENTIONS = (
    {
        "uuid": "f17cb550-5864-4468-aeb7-f3180cfb622f",
        "name": "proj",
        "description": "Coordinate reference system information for geospatial data",
        "schema_url": "https://raw.githubusercontent.com/zarr-conventions/proj/refs/tags/v0.1/schema.json",
        "spec_url": "https://github.com/zarr-conventions/proj/blob/v0.1/README.md",
    },
    {
        "uuid": "689b58e2-cf7b-45e0-9fff-9cfc0883d6b4",
        "name": "spatial",
        "description": "Spatial coordinate information",
        "schema_url": "https://raw.githubusercontent.com/zarr-conventions/spatial/refs/tags/v0.1/schema.json",
        "spec_url": "https://github.com/zarr-conventions/spatial/blob/v0.1/README.md",
    },
)


def _parse_crs(crs) -> pyproj.CRS | None:
    # rasterio can represent a missing CRS as an empty one
    if crs is None or (isinstance(crs, rasterio.crs.CRS) and not crs):
        return None
    try:
        return pyproj.CRS.from_user_input(crs)
    except pyproj.exceptions.CRSError as error:
        raise ValueError(f"Invalid CRS for a grid: {error}") from error


def _parse_transform(transform) -> tuple[float, ...]:
    values = tuple(float(value) for value in transform)
    if len(values) == 9 and values[6:] == (0, 0, 1):
        values = values[:6]
    if len(values) != 6:
        raise ValueError(
            "transform must have six elements, or be a 3x3 affine matrix with "
            f"last row (0, 0, 1), not {values}"
        )
    return values


@dataclass(frozen=True)
class GridDefinition:
    """Store a raster transform and CRS

    A note on `transform` - these six numbers define the transform from `i,j`
    cell index (column/row) coordinates in the rectangular grid to `x,y`
    geographic coordinates, in the coordinate reference system of the input and
    output files. They effectively form the first two rows of a 3x3 matrix:


    .. code-block:: text

        | x |   | a  b  c | | i |
        | y | = | d  e  f | | j |
        | 1 |   | 0  0  1 | | 1 |


    In cases without shear or rotation, `a` and `e` define scaling or grid cell
    size, while `c` and `f` define the offset or grid upper-left corner:

    .. code-block:: text

        | x_scale 0       x_offset |
        | 0       y_scale y_offset |
        | 0       0       1        |

    Attributes
    ----------
    crs : pyproj.CRS or None
        Given as anything :meth:`pyproj.CRS.from_user_input` accepts, including
        a rasterio CRS, and converted.
    width, height : int
        Number of columns and rows.
    transform : tuple of float
        The six numbers ``(a, b, c, d, e, f)``. Give these, or all nine numbers
        of the matrix, such as an ``affine.Affine``.

    Grids that are equal have the same hash, so can be used as dictionary keys.
    """

    # Equal CRSs can have different hashes, so leave the CRS out of the hash
    crs: pyproj.CRS | None = field(hash=False)
    width: int
    height: int
    transform: tuple[float, float, float, float, float, float]

    def __post_init__(self):
        object.__setattr__(self, "crs", _parse_crs(self.crs))
        object.__setattr__(self, "transform", _parse_transform(self.transform))

    def matches(self, other: "GridDefinition", rtol: float = 1e-9) -> bool:
        """Whether two grids are the same, allowing for rounding in the transform

        The CRS, width and height must be equal. Each number in the transform
        may differ by up to ``rtol`` times the larger of its own size and the
        cell size, so that files whose transforms differ only in the last
        digits match. ``==`` compares the transforms exactly.
        """
        if (self.width, self.height) != (other.width, other.height):
            return False
        if self.crs != other.crs:
            return False
        pairs = list(zip(self.transform, other.transform, strict=True))
        # a, b, d and e give the cell size; c and f are the offsets
        cell = max(abs(value) for k in (0, 1, 3, 4) for value in pairs[k])
        return all(abs(p - q) <= rtol * max(cell, abs(p), abs(q)) for p, q in pairs)

    def cell_centres(self, i, j) -> tuple[numpy.ndarray, numpy.ndarray]:
        """Coordinates (x, y) of the centres of cells (i, j): columns i and rows j

        ``i`` and ``j`` are numbers or arrays that broadcast together. Cells
        are not checked against the grid's extent, so the -1 that marks a piece
        outside the grid gives the centre of a cell just beyond its edge.
        """
        a, b, c, d, e, f = self.transform
        i, j = numpy.asarray(i) + 0.5, numpy.asarray(j) + 0.5
        return a * i + b * j + c, d * i + e * j + f

    @classmethod
    def from_raster(cls, fname):
        """GridDefinition for a raster file (readable by rasterio)"""
        with rasterio.open(fname) as dataset:
            driver = dataset.driver

        if driver in ("netCDF", "Zarr"):
            if driver == "netCDF":
                engine = "netcdf4"
            elif driver == "Zarr":
                engine = "zarr"
            else:
                raise OSError("Unrecognised driver, expected netCDF or Zarr")

            with xarray.open_dataset(
                fname, chunks="auto", decode_coords="all", engine=engine
            ) as dataset:
                grid = GridDefinition.from_xarray(dataset)
        else:
            with rasterio.open(fname) as dataset:
                grid = GridDefinition.from_rasterio(dataset)

        return grid

    @classmethod
    def from_rasterio(cls, dataset):
        """GridDefinition for a rasterio dataset"""
        crs = dataset.crs
        width = dataset.width
        height = dataset.height
        return GridDefinition(crs, width, height, dataset.transform)

    @classmethod
    def from_xarray(cls, data_array: xarray.Dataset | xarray.DataArray):
        """GridDefinition for an xarray DataArray or Dataset

        Reads GeoZarr ``spatial:`` and ``proj:`` attributes, if present (see
        :meth:`from_geozarr_attrs`). Otherwise, the grid is worked out by
        rioxarray from regularly spaced x and y coordinates, and the CRS read
        from a grid mapping such as ``spatial_ref``.
        """
        if "spatial:transform" in data_array.attrs:
            return cls.from_geozarr_attrs(data_array.attrs)

        crs = data_array.rio.crs
        if crs is None:
            raise ValueError(
                "data_array.rio.crs is None; assign a CRS using DataArray.rio.write_crs"
            )

        transform = data_array.rio.transform()
        width = int(data_array.rio.width)
        height = int(data_array.rio.height)

        return GridDefinition(crs=crs, width=width, height=height, transform=transform)

    @classmethod
    def from_geozarr_attrs(cls, attrs):
        """GridDefinition from GeoZarr attributes

        Follows the `spatial`_ and `proj`_ Zarr conventions adopted by
        GeoZarr. ``spatial:transform`` is the affine transform ``[a, b, c,
        d, e, f]`` in rasterio order, mapping (column, row) to (x, y), and
        ``spatial:shape`` is ``[height, width]``. The CRS is read from
        ``proj:wkt2``, ``proj:code`` or ``proj:projjson``, in that order.
        Only an affine transform with pixel (cell-area) registration is
        supported.

        .. _spatial: https://github.com/zarr-conventions/spatial
        .. _proj: https://github.com/zarr-conventions/proj
        """
        transform_type = attrs.get("spatial:transform_type", "affine")
        if transform_type != "affine":
            raise ValueError(f"Unsupported spatial:transform_type {transform_type!r}")
        registration = attrs.get("spatial:registration", "pixel")
        if registration != "pixel":
            raise ValueError(
                f"Unsupported spatial:registration {registration!r}, expected 'pixel'"
            )
        try:
            transform = tuple(float(v) for v in attrs["spatial:transform"])
            height, width = (int(v) for v in attrs["spatial:shape"])
        except KeyError as error:
            raise KeyError(
                f"GeoZarr attribute {error} is required for a grid"
            ) from error
        if len(transform) != 6:
            raise ValueError("spatial:transform must have six elements")
        for key in ("proj:wkt2", "proj:code", "proj:projjson"):
            if key in attrs:
                crs = pyproj.CRS.from_user_input(attrs[key])
                break
        else:
            raise KeyError("One of proj:wkt2, proj:code or proj:projjson is required")
        return cls(crs=crs, width=width, height=height, transform=transform)

    def to_geozarr_attrs(self, dimensions: tuple[str, str] = ("y", "x")) -> dict:
        """GeoZarr attributes for this grid, the inverse of :meth:`from_geozarr_attrs`

        The attributes can be written as JSON, or set on a Zarr group or array,
        or an xarray object. The CRS is written as ``proj:wkt2``, and also as
        ``proj:code`` if it has an authority code.

        Parameters
        ----------
        dimensions
            Names of the row and column dimensions, in that order.

        Raises
        ------
        ValueError
            If the grid has no CRS, which the attributes require.
        """
        if self.crs is None:
            raise ValueError("A grid needs a CRS to be written as GeoZarr attributes")
        y_dim, x_dim = dimensions
        a, b, c, d, e, f = self.transform
        corners = [(i, j) for i in (0, self.width) for j in (0, self.height)]
        xs = [a * i + b * j + c for i, j in corners]
        ys = [d * i + e * j + f for i, j in corners]
        attrs = {
            "zarr_conventions": [dict(entry) for entry in ZARR_CONVENTIONS],
            "spatial:dimensions": [y_dim, x_dim],
            "spatial:shape": [int(self.height), int(self.width)],
            "spatial:transform": list(self.transform),
            "spatial:transform_type": "affine",
            "spatial:bbox": [min(xs), min(ys), max(xs), max(ys)],
            "spatial:registration": "pixel",
            "proj:wkt2": self.crs.to_wkt(),
        }
        authority = self.crs.to_authority()
        # The code can be of a similar CRS: write it only if it is the same one
        if authority and pyproj.CRS.from_authority(*authority) == self.crs:
            attrs["proj:code"] = ":".join(authority)
        return attrs

    @classmethod
    def from_extent(
        cls,
        xmin: float,
        ymin: float,
        xmax: float,
        ymax: float,
        cell_width: float,
        cell_height: float,
        crs,
    ):
        """GridDefinition for a given extent, cell size and CRS"""
        return GridDefinition(
            crs=crs,
            width=math.ceil((xmax - xmin) / cell_width),
            height=math.ceil((ymax - ymin) / cell_height),
            transform=(cell_width, 0.0, xmin, 0.0, cell_height, ymin),
        )
