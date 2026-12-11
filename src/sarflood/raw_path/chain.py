"""Run the Raw path on one Product: SAFE folder + box -> Scene GeoTIFF.

Per polarisation: precise orbit (POEORB) -> thermal noise removal -> sigma0 calibration ->
terrain correction with sarsen on a NASADEM grid that already is the Scene grid (EPSG:4326,
10 m) -> `10·log10` with epsilon. The finished file is read back through the inference input
contract, so a Raw path Scene that batch inference would reject fails here instead.

Needs the Roihu container (xarray-sentinel, sarsen, rioxarray, dask, pyproj, planetary-computer).
"""

import functools
import os
from dataclasses import dataclass
from importlib.metadata import version
from pathlib import Path
from typing import Any

import attrs
import dask
import numpy as np
import rasterio
import xarray as xr
from sarsen.apps import do_terrain_correction
from sarsen.scene import open_dem_raster
from sarsen.sentinel1 import Sentinel1SarProduct, open_dataset_autodetect

from sarflood.preprocess.chips import CHANNELS
from sarflood.raw_path.dem import DEM_SOURCE, write_scene_dem
from sarflood.raw_path.grid import BoundingBox, SceneGrid, scene_grid
from sarflood.raw_path.orbit import StateVectors, fetch_precise_orbit
from sarflood.raw_path.radiometry import (
    EPSILON,
    AzimuthNoiseBlock,
    azimuth_noise,
    denoised_sigma0,
    parse_range_noise,
    range_noise,
    to_db,
)
from sarflood.raw_path.window import GcpGrid, clip_to_footprint, measurement_window
from sarflood.scene import EXPECTED_EPSG, PROCESSING_CHAIN_TAG, Scene, read_scene

RAW_PATH_VERSION = "raw-path-1"  # bump whenever a step or parameter of the chain changes
SWATH_MODE = "IW"
INTERP_METHOD = "linear"  # bilinear, as SNAP's Range-Doppler terrain correction
DEM_CHUNKS = 1024


def processing_chain_version() -> str:
    """Chain version plus the versions of the libraries that do the SAR work."""
    return (
        f"{RAW_PATH_VERSION}+sarsen-{version('sarsen')}"
        f"+xarray-sentinel-{version('xarray-sentinel')}"
    )


def run_raw_path(safe_dir: Path, box: BoundingBox, output: Path) -> Scene:
    """Write the Scene for `box` from the Product in `safe_dir`; returns it as read back.

    The Scene covers `box` cut to the Product's footprint, so an AOI that reaches past the
    Product's frame does not give a Scene with a wide border of no data.
    """
    product_id = safe_dir.name.removesuffix(".SAFE")
    box = clip_to_footprint(product_gcps(safe_dir), box)
    orbit = fetch_precise_orbit(product_id)
    grid = scene_grid(box)
    dem_path = write_scene_dem(box, grid, dem_sidecar(output))
    output.parent.mkdir(parents=True, exist_ok=True)
    with dask.config.set(num_workers=available_cpus()):
        db = np.stack(
            [to_db(terrain_corrected_sigma0(safe_dir, pol, orbit, box, dem_path))
             for pol in CHANNELS]
        )  # fmt: skip
    provenance = SceneProvenance(product_id, orbit.source)
    write_scene_geotiff(output, db, grid, provenance)
    return read_scene(output)


def terrain_corrected_sigma0(
    safe_dir: Path,
    polarisation: str,
    orbit: StateVectors,
    box: BoundingBox,
    dem_path: Path,
) -> np.ndarray:
    """Linear sigma0 on the Scene grid of `box` (rows north to south), NaN outside the swath."""
    grid = scene_grid(box)
    product = Sigma0Product(
        product_urlpath=str(safe_dir),
        measurement_group=f"{SWATH_MODE}/{polarisation.upper()}",
        precise_orbit=state_vector_array(orbit),
        box=box,
    )
    dem = open_dem_raster(str(dem_path), chunks=DEM_CHUNKS)
    geocoded, _ = do_terrain_correction(product, dem, interp_method=INTERP_METHOD)
    sigma0 = geocoded.sortby("y", ascending=False).values.astype(np.float32)
    if sigma0.shape != (grid.height, grid.width):
        raise RuntimeError(f"sarsen returned {sigma0.shape}, expected the DEM grid {grid}")
    return sigma0


def product_gcps(safe_dir: Path) -> GcpGrid:
    """The Product's GCP grid; VV and VH share it."""
    gcp, _ = open_dataset_autodetect(str(safe_dir), group=f"{SWATH_MODE}/{CHANNELS[0].upper()}/gcp")
    return gcp_grid(gcp)


def gcp_grid(gcp: xr.Dataset) -> GcpGrid:
    return GcpGrid(
        lines=gcp.line.values,
        pixels=gcp.pixel.values,
        latitude=gcp.latitude.values,
        longitude=gcp.longitude.values,
    )


def dem_sidecar(scene_path: Path) -> Path:
    """The DEM goes in a `dem/` subfolder, so a `*.tif` glob over Scenes never picks it up."""
    path = scene_path.parent / "dem" / scene_path.name
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def state_vector_array(orbit: StateVectors) -> xr.DataArray:
    """Positions in the layout xarray-sentinel gives the annotation orbit: (axis, azimuth_time)."""
    return xr.DataArray(
        orbit.positions.T,
        dims=("axis", "azimuth_time"),
        coords={"axis": [0, 1, 2], "azimuth_time": orbit.times},
        name="position",
    )


@attrs.define(slots=False)
class Sigma0Product(Sentinel1SarProduct):
    """A GRD Product as sarsen sees it, with three changes to sarsen's Sentinel-1 reader.

    - `state_vectors` are the precise orbit, not the annotation orbit.
    - `beta_nought` returns thermal-noise-removed sigma0: sarsen geocodes whatever it returns,
      and GEE's Chips are sigma0 on the ellipsoid, not beta0.
    - `measurement` is cut to the window the box needs.
    """

    precise_orbit: xr.DataArray | None = None
    box: BoundingBox | None = None

    def __hash__(self) -> int:  # sarsen caches beta_nought per product
        return hash((self.product_urlpath, self.measurement_group, self.box))

    def state_vectors(self) -> xr.DataArray:
        return self.precise_orbit

    @property
    def measurement(self) -> xr.Dataset:
        lines, pixels = self._window
        return super().measurement.isel(azimuth_time=lines, ground_range=pixels)

    # sarsen calls this once per output chunk; cached like the parent's. The product lives
    # for one polarisation, so the cache's hold on it does not leak.
    @functools.cache  # noqa: B019
    def beta_nought(self, persist: bool = False) -> xr.DataArray:
        digital_number = self.measurement.data_vars["measurement"]
        sigma0 = xr.apply_ufunc(
            denoised_sigma0,
            digital_number,
            self._noise_power(digital_number),
            self._on_image(self.calibration.sigmaNought, digital_number),
            dask="parallelized",
            output_dtypes=[np.float32],
        )
        sigma0.attrs.update(long_name="sigma nought, thermal noise removed", units="m2 m-2")
        return sigma0.drop_vars(["pixel", "line"])

    @functools.cached_property
    def _window(self) -> tuple[slice, slice]:
        return measurement_window(gcp_grid(self.gcp), self.box)

    def _noise_power(self, digital_number: xr.DataArray) -> xr.DataArray:
        """Thermal noise power: range LUT times azimuth scaling, on the image window."""
        lines, pixels = digital_number.line.values, digital_number.pixel.values
        vectors = parse_range_noise(self._noise_annotation().read_bytes())
        blocks = azimuth_noise_blocks(self._noise_azimuth())
        noise = range_noise(vectors, lines, pixels) * azimuth_noise(blocks, lines, pixels)
        return digital_number.copy(data=noise)

    def _noise_annotation(self) -> Path:
        """The SAFE noise XML. Its range vectors each have their own pixel grid, which
        xarray-sentinel's `noise_range` group rejects, so it is parsed here."""
        polarisation = self.measurement_group.rsplit("/", 1)[1].lower()
        calibration_dir = Path(self.product_urlpath) / "annotation" / "calibration"
        (path,) = calibration_dir.glob(f"noise-*-{polarisation}-*.xml")
        return path

    def _noise_azimuth(self) -> xr.Dataset:
        dataset, self.kwargs = open_dataset_autodetect(
            self.product_urlpath,
            group=f"{self.measurement_group}/noise_azimuth",
            **self.kwargs,
        )
        return dataset.compute()

    @staticmethod
    def _on_image(lut: xr.DataArray, digital_number: xr.DataArray) -> xr.DataArray:
        """Bilinear interpolation of a (line, pixel) LUT onto the image window."""
        return lut.interp(line=digital_number.line, pixel=digital_number.pixel).astype(np.float32)


def azimuth_noise_blocks(dataset: xr.Dataset) -> list[AzimuthNoiseBlock]:
    """One block per `noiseAzimuthVector`; none for products before IPF 2.9."""
    if "noiseAzimuthLut" not in dataset:
        return []
    blocks = []
    for index in range(dataset.sizes["swath"]):
        vector = dataset.isel(swath=index)
        annotated = vector.noiseAzimuthLut.notnull().values  # concat pads shorter vectors
        blocks.append(
            AzimuthNoiseBlock(
                first_line=int(vector.firstAzimuthLine),
                last_line=int(vector.lastAzimuthLine),
                first_pixel=int(vector.firstRangeSample),
                last_pixel=int(vector.lastRangeSample),
                lines=vector.line.values[annotated],
                lut=vector.noiseAzimuthLut.values[annotated],
            )
        )
    return blocks


@dataclass(frozen=True)
class SceneProvenance:
    product_id: str
    precise_orbit: str

    def tags(self) -> dict[str, Any]:
        return {
            PROCESSING_CHAIN_TAG: processing_chain_version(),
            "PRODUCT_ID": self.product_id,
            "PRECISE_ORBIT": self.precise_orbit,
            "DEM": DEM_SOURCE,
            "DB_EPSILON": EPSILON,
        }


def write_scene_geotiff(
    output: Path, db: np.ndarray, grid: SceneGrid, provenance: SceneProvenance
) -> None:
    profile = {
        "driver": "GTiff",
        "count": len(CHANNELS),
        "height": grid.height,
        "width": grid.width,
        "dtype": "float32",
        "crs": f"EPSG:{EXPECTED_EPSG}",
        "transform": grid.transform,
        "nodata": np.nan,
        "compress": "deflate",
        "tiled": True,
    }
    with rasterio.open(output, "w", **profile) as dataset:
        dataset.write(db.astype(np.float32))
        dataset.descriptions = tuple(channel.upper() for channel in CHANNELS)
        dataset.update_tags(**provenance.tags())


def available_cpus() -> int:
    """CPUs Slurm gave this job (not the whole node's), or all CPUs on a laptop."""
    try:
        return len(os.sched_getaffinity(0))
    except AttributeError:  # macOS
        return os.cpu_count() or 1
