"""Raw path radiometry in numpy: thermal noise removal, sigma0 calibration, dB conversion."""

import xml.etree.ElementTree as ElementTree
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

EPSILON = 1e-5  # linear power floor: noise removal leaves zeros, and log10(0) is -inf
DB_FLOOR = 10.0 * np.log10(EPSILON)  # -50 dB, the low end of the Chips' sane dB range


def to_db(power: np.ndarray) -> np.ndarray:
    """`10·log10` of linear power, floored at EPSILON. NaN (no data) stays NaN."""
    return 10.0 * np.log10(np.maximum(power, EPSILON))


def denoised_sigma0(dn: np.ndarray, noise: np.ndarray, lut: np.ndarray) -> np.ndarray:
    """Sigma0 from GRD digital numbers: (DN² − noise power) / A_sigma², as ESA defines it.

    Power below the noise floor becomes 0 (EPSILON handles it in dB). DN 0 marks the zero-filled
    border outside the image, so it is no data (NaN).
    """
    dn = np.asarray(dn, dtype=np.float32)
    power = np.maximum(dn**2 - noise, 0.0) / np.asarray(lut, dtype=np.float32) ** 2
    return np.where(dn == 0, np.float32(np.nan), power).astype(np.float32)


@dataclass(frozen=True)
class AzimuthNoiseBlock:
    """One `noiseAzimuthVector`: a LUT along lines for a rectangle of the image (inclusive)."""

    first_line: int
    last_line: int
    first_pixel: int
    last_pixel: int
    lines: np.ndarray
    lut: np.ndarray


def azimuth_noise(
    blocks: Sequence[AzimuthNoiseBlock], lines: np.ndarray, pixels: np.ndarray
) -> np.ndarray:
    """Azimuth noise scaling on a (lines × pixels) window; 1 where no block covers it.

    The thermal noise power is the range LUT times this. Products before IPF 2.9 have no
    azimuth vectors, so they scale by 1 everywhere.
    """
    noise = np.ones((len(lines), len(pixels)), dtype=np.float32)
    for block in blocks:
        rows = (lines >= block.first_line) & (lines <= block.last_line)
        cols = (pixels >= block.first_pixel) & (pixels <= block.last_pixel)
        along_lines = np.interp(lines[rows], block.lines, block.lut)
        noise[np.ix_(rows, cols)] = along_lines[:, np.newaxis]
    return noise


@dataclass(frozen=True)
class RangeNoiseVector:
    """One `noiseRangeVector`: noise power along range at one image line."""

    line: int
    pixels: np.ndarray
    lut: np.ndarray


def parse_range_noise(noise_xml: bytes) -> list[RangeNoiseVector]:
    """Range noise vectors from a SAFE `annotation/calibration/noise-*.xml`.

    Each vector has its own pixel grid, so they do not form one (line, pixel) LUT; IPF before
    2.9 calls them `noiseVector` / `noiseLut`.
    """
    root = ElementTree.fromstring(noise_xml)
    vectors = root.findall(".//noiseRangeVector") or root.findall(".//noiseVector")
    return [
        RangeNoiseVector(
            line=int(vector.findtext("line")),
            pixels=np.array(vector.findtext("pixel").split(), dtype=np.float64),
            lut=np.array(
                (vector.findtext("noiseRangeLut") or vector.findtext("noiseLut")).split(),
                dtype=np.float64,
            ),
        )
        for vector in vectors
    ]


def range_noise(
    vectors: Sequence[RangeNoiseVector], lines: np.ndarray, pixels: np.ndarray
) -> np.ndarray:
    """Range noise power on a (lines × pixels) window: linear along each vector, then between
    the two vectors around each line. Lines outside the vectors keep the nearest vector."""
    along_range = np.stack([np.interp(pixels, vector.pixels, vector.lut) for vector in vectors])
    vector_lines = np.array([vector.line for vector in vectors], dtype=np.float64)
    below = np.clip(np.searchsorted(vector_lines, lines, side="right") - 1, 0, len(vectors) - 2)
    span = vector_lines[below + 1] - vector_lines[below]
    weight = np.clip((lines - vector_lines[below]) / span, 0.0, 1.0)[:, np.newaxis]
    noise = along_range[below] * (1 - weight) + along_range[below + 1] * weight
    return noise.astype(np.float32)
