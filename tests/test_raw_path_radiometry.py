"""Raw path radiometry: thermal noise removal, sigma0 calibration and dB conversion."""

import numpy as np

from sarflood.raw_path.radiometry import (
    DB_FLOOR,
    AzimuthNoiseBlock,
    azimuth_noise,
    denoised_sigma0,
    parse_range_noise,
    range_noise,
    to_db,
)


class TestToDb:
    def test_converts_linear_power_to_decibels(self):
        np.testing.assert_allclose(to_db(np.array([1.0, 0.1, 0.01])), [0.0, -10.0, -20.0])

    def test_zero_power_gives_the_floor_not_minus_infinity(self):
        assert to_db(np.array([0.0]))[0] == DB_FLOOR

    def test_no_data_stays_no_data(self):
        assert np.isnan(to_db(np.array([np.nan]))[0])


class TestDenoisedSigma0:
    def test_subtracts_noise_power_before_calibrating(self):
        # (DN² − noise) / A² = (10² − 36) / 8² = 1.0; calibrating first would give 100/64 − 36
        sigma0 = denoised_sigma0(dn=np.array([10.0]), noise=np.array([36.0]), lut=np.array([8.0]))
        np.testing.assert_allclose(sigma0, [1.0])

    def test_power_below_the_noise_floor_becomes_zero(self):
        sigma0 = denoised_sigma0(dn=np.array([5.0]), noise=np.array([36.0]), lut=np.array([8.0]))
        assert sigma0[0] == 0.0

    def test_zero_digital_number_is_no_data(self):
        # GRD borders are zero-filled: they are outside the image, not dark backscatter
        sigma0 = denoised_sigma0(dn=np.array([0.0]), noise=np.array([1.0]), lut=np.array([8.0]))
        assert np.isnan(sigma0[0])


class TestAzimuthNoise:
    # Two swath blocks side by side: pixels 0-1 and 2-3, both over lines 0-2
    LEFT = AzimuthNoiseBlock(
        first_line=0, last_line=2, first_pixel=0, last_pixel=1,
        lines=np.array([0, 2]), lut=np.array([1.0, 3.0]),
    )  # fmt: skip
    RIGHT = AzimuthNoiseBlock(
        first_line=0, last_line=2, first_pixel=2, last_pixel=3,
        lines=np.array([0, 2]), lut=np.array([5.0, 5.0]),
    )  # fmt: skip

    def test_each_block_interpolates_its_lut_along_lines(self):
        noise = azimuth_noise([self.LEFT, self.RIGHT], lines=np.arange(3), pixels=np.arange(4))
        expected = [[1, 1, 5, 5], [2, 2, 5, 5], [3, 3, 5, 5]]
        np.testing.assert_allclose(noise, expected)

    def test_a_window_of_lines_and_pixels_gets_its_own_values(self):
        window = {"lines": np.array([1, 2]), "pixels": np.array([1, 2])}
        noise = azimuth_noise([self.LEFT, self.RIGHT], **window)
        np.testing.assert_allclose(noise, [[2, 5], [3, 5]])

    def test_products_without_azimuth_noise_vectors_scale_by_one(self):
        # IPF before 2.9 annotates range noise only
        np.testing.assert_allclose(azimuth_noise([], lines=np.arange(2), pixels=np.arange(3)), 1.0)


# Two range vectors on different pixel grids, as real GRD annotations have them
NOISE_XML = b"""<noise><noiseRangeVectorList count="2">
  <noiseRangeVector><line>0</line><pixel count="2">0 10</pixel>
    <noiseRangeLut count="2">100 200</noiseRangeLut></noiseRangeVector>
  <noiseRangeVector><line>10</line><pixel count="3">0 4 10</pixel>
    <noiseRangeLut count="3">300 300 400</noiseRangeLut></noiseRangeVector>
</noiseRangeVectorList></noise>"""


class TestRangeNoise:
    def test_interpolates_each_vector_on_its_own_pixels_then_between_lines(self):
        vectors = parse_range_noise(NOISE_XML)
        noise = range_noise(vectors, lines=np.array([0, 5, 10]), pixels=np.array([0, 5, 10]))
        # line 0: 100, 150, 200; line 10: 300, 300 + 100/6, 400; line 5 halfway
        line_10 = [300, 300 + 100 / 6, 400]
        expected = [[100, 150, 200], np.add([100, 150, 200], line_10) / 2, line_10]
        np.testing.assert_allclose(noise, expected, rtol=1e-6)

    def test_lines_past_the_last_vector_keep_its_values(self):
        noise = range_noise(
            parse_range_noise(NOISE_XML), lines=np.array([12]), pixels=np.array([0])
        )
        np.testing.assert_allclose(noise, [[300]])

    def test_reads_pre_ipf_2_9_noise_vectors(self):
        # Before IPF 2.9 the annotation calls them noiseVector / noiseLut
        old = NOISE_XML.replace(b"noiseRangeVector", b"noiseVector").replace(
            b"noiseRangeLut", b"noiseLut"
        )
        assert [vector.line for vector in parse_range_noise(old)] == [0, 10]
