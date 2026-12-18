"""The regular grid of a raster: its shape, transform and CRS"""

import math
from dataclasses import dataclass

import pyproj
import rasterio
import rioxarray  # noqa: F401  # register the xarray .rio accessor
import xarray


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

    """

    crs: str
    width: int
    height: int
    transform: tuple[float]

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
        # trim transform to 6 - we expect the first two rows of 3x3 matrix
        transform = tuple(dataset.transform)[:6]
        return GridDefinition(crs, width, height, transform)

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

        transform = tuple(data_array.rio.transform())[:6]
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
