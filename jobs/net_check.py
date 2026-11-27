"""Day-1 check: which external data sources can serverless compute reach?"""

import urllib.request

TARGETS = {
    "pypi": "https://pypi.org/simple/",
    "planetary_computer_stac": "https://planetarycomputer.microsoft.com/api/stac/v1",
    "planetary_computer_blob": "https://sentinel1euwest.blob.core.windows.net/",
    "gcs_sen1floods11": "https://storage.googleapis.com/sen1floods11/v1.1/catalog/sen1floods11_hand_labeled_label/collection.json",
    "cdse_stac": "https://catalogue.dataspace.copernicus.eu/stac",
    "aws_s3_us_west_2": "https://iceye-open-data-catalog.s3.us-west-2.amazonaws.com/catalog.json",
    "github": "https://github.com",
    "example_com": "https://example.com",
}


def probe(url: str, timeout: float = 10.0) -> str:
    try:
        with urllib.request.urlopen(url, timeout=timeout) as r:
            return f"OK {r.status}"
    except urllib.error.HTTPError as e:  # reachable, server answered
        return f"OK-HTTP {e.code}"
    except (TimeoutError, urllib.error.URLError, OSError) as e:
        return f"BLOCKED {type(e).__name__}: {str(e)[:80]}"


def main() -> None:
    for name, url in TARGETS.items():
        print(f"{name:26s} {probe(url)}")


if __name__ == "__main__":
    main()
