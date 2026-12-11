"""Precise orbits (POEORB) for a Product, from ESA's STEP archive."""

import io
import urllib.error
import zipfile
from datetime import UTC, datetime, timedelta
from email.message import Message

import numpy as np
import pytest

from sarflood.raw_path.orbit import (
    POEORB_ARCHIVE_URL,
    PreciseOrbitNotFoundError,
    fetch_precise_orbit,
)

GHANA_PRODUCT = "S1B_IW_GRDH_1SDV_20180918T181833_20180918T181908_012773_017943"
PRODUCT_START = datetime(2018, 9, 18, 18, 18, 33, tzinfo=UTC)
PRODUCT_STOP = datetime(2018, 9, 18, 18, 19, 8, tzinfo=UTC)
COVERING = "S1B_OPER_AUX_POEORB_OPOD_20210314T120557_V20180917T225942_20180919T005942.EOF"
REPROCESSED = "S1B_OPER_AUX_POEORB_OPOD_20210401T000000_V20180917T225942_20180919T005942.EOF"
DAY_BEFORE = "S1B_OPER_AUX_POEORB_OPOD_20210314T110000_V20180916T225942_20180918T005942.EOF"


def osv(time: datetime, x: float) -> str:
    utc = time.strftime("%Y-%m-%dT%H:%M:%S.%f")
    return (
        f"<OSV><TAI>TAI={utc}</TAI><UTC>UTC={utc}</UTC><UT1>UT1={utc}</UT1>"
        f"<Absolute_Orbit>+12773</Absolute_Orbit>"
        f'<X unit="m">{x}</X><Y unit="m">{x + 1}</Y><Z unit="m">{x + 2}</Z>'
        f'<VX unit="m/s">1.0</VX><VY unit="m/s">2.0</VY><VZ unit="m/s">3.0</VZ>'
        f"<Quality>NOMINAL</Quality></OSV>"
    )


def eof_zip(name: str, around: datetime = PRODUCT_START, x_offset: float = 0.0) -> bytes:
    """An EOF with state vectors every 10 s from 3 min before to 3 min after `around`."""
    first = around - timedelta(minutes=3)
    times = [first + timedelta(seconds=10 * step) for step in range(40)]
    osvs = "".join(osv(time, x_offset + index) for index, time in enumerate(times))
    xml = (
        "<Earth_Explorer_File><Data_Block type='xml'>"
        f"<List_of_OSVs count='{len(times)}'>{osvs}</List_of_OSVs>"
        "</Data_Block></Earth_Explorer_File>"
    )
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:  # STEP zips hold the EOF twice
        archive.writestr(f"var/www/auxdata/orbits/Sentinel-1/POEORB/S1B/2018/09/{name}", xml)
        archive.writestr(name, xml)
    return buffer.getvalue()


def listing(*names: str) -> bytes:
    return "".join(f'<a href="{name}.zip">{name}.zip</a>\n' for name in names).encode()


def fake_archive(files: dict[str, bytes], month_listing: dict[str, bytes]):
    """URL -> bytes, like `get_bytes`; unknown URLs raise as a 404 would."""
    urls = {f"{POEORB_ARCHIVE_URL}/S1B/{month}/": body for month, body in month_listing.items()}
    urls |= {
        f"{POEORB_ARCHIVE_URL}/S1B/{month}/{name}.zip": body
        for month in month_listing
        for name, body in files.items()
    }

    def fetch(url: str) -> bytes:
        if url not in urls:
            raise urllib.error.HTTPError(url, 404, "Not Found", Message(), None)
        return urls[url]

    return fetch


class TestFetchPreciseOrbit:
    def test_returns_the_state_vectors_around_the_product(self):
        fetch = fake_archive(
            {COVERING: eof_zip(COVERING)}, {"2018/09": listing(DAY_BEFORE, COVERING)}
        )
        orbit = fetch_precise_orbit(GHANA_PRODUCT, fetch_bytes=fetch)

        assert orbit.source == COVERING
        times = orbit.times.astype("datetime64[s]").astype(datetime)
        assert times.min().replace(tzinfo=UTC) >= PRODUCT_START - timedelta(seconds=60)
        assert times.max().replace(tzinfo=UTC) <= PRODUCT_STOP + timedelta(seconds=60)
        assert times.max().replace(tzinfo=UTC) >= PRODUCT_STOP
        assert len(times) >= 6  # sarsen fits a degree-5 polynomial
        assert orbit.positions.shape == (len(times), 3)
        np.testing.assert_allclose(orbit.positions[0, 1] - orbit.positions[0, 0], 1.0)

    def test_prefers_the_latest_reprocessed_file(self):
        fetch = fake_archive(
            {COVERING: eof_zip(COVERING), REPROCESSED: eof_zip(REPROCESSED)},
            {"2018/09": listing(REPROCESSED, COVERING)},
        )
        assert fetch_precise_orbit(GHANA_PRODUCT, fetch_bytes=fetch).source == REPROCESSED

    def test_looks_in_the_previous_month_for_a_product_early_on_the_first(self):
        product = "S1B_IW_GRDH_1SDV_20181001T001000_20181001T001025_012773_017943"
        name = "S1B_OPER_AUX_POEORB_OPOD_20210314T120557_V20180930T225942_20181002T005942.EOF"
        start = datetime(2018, 10, 1, 0, 10, tzinfo=UTC)
        fetch = fake_archive({name: eof_zip(name, around=start)}, {"2018/09": listing(name)})
        assert fetch_precise_orbit(product, fetch_bytes=fetch).source == name

    def test_missing_poeorb_fails_loudly(self):
        fetch = fake_archive({}, {"2018/09": listing(DAY_BEFORE)})
        with pytest.raises(PreciseOrbitNotFoundError, match=GHANA_PRODUCT):
            fetch_precise_orbit(GHANA_PRODUCT, fetch_bytes=fetch)
