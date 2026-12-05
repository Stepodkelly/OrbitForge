"""Fetch the fixed Amboseli March 16 Sigma0 observation into the local input bundle."""

from __future__ import annotations

import argparse
import json
import math
import os
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

from rasterio.warp import transform_bounds

from orbitforge.march_radar import (
    BUNDLE_FILENAME,
    CATALOG_ITEM_ID,
    CATALOG_URL,
    PROCESS_URL,
    PROVENANCE_FILENAME,
    file_sha256,
)

TOKEN_URL = "https://identity.dataspace.copernicus.eu/auth/realms/CDSE/protocol/openid-connect/token"
STAC_SEARCH_URL = "https://stac.dataspace.copernicus.eu/v1/search"
AOI_WGS84 = (37.225, -2.689, 37.305, -2.621)
CRS = "EPSG:32737"
PIXEL_SIZE_M = 10
GRID_SIZE_M = 60
ACQUISITION_FROM = "2026-03-16T15:45:00Z"
ACQUISITION_TO = "2026-03-16T15:50:00Z"
EVALSCRIPT = """//VERSION=3
function setup() {
  return {input: ["VV", "VH", "dataMask"], output: {bands: 3, sampleType: "FLOAT32"}};
}
function evaluatePixel(pixel) {
  return [pixel.VV, pixel.VH, pixel.dataMask];
}
"""


def _request(url: str, data: bytes | None = None, headers: dict | None = None) -> bytes:
    request = urllib.request.Request(url, data=data, headers=headers or {})
    try:
        with urllib.request.urlopen(request, timeout=120) as response:
            return response.read()
    except urllib.error.HTTPError as error:
        raise SystemExit(
            f"Copernicus request failed with HTTP {error.code} at {url}"
        ) from None
    except urllib.error.URLError:
        raise SystemExit(f"Copernicus request could not reach {url}") from None


def _token() -> str:
    client_id = os.environ.get("CDSE_CLIENT_ID")
    secret = os.environ.get("CDSE_CLIENT_SECRET")
    user = os.environ.get("CDSE_USERNAME")
    password = os.environ.get("CDSE_PASSWORD")
    if client_id and secret:
        credentials = {
            "grant_type": "client_credentials",
            "client_id": client_id,
            "client_secret": secret,
        }
    elif user and password:
        credentials = {
            "grant_type": "password",
            "client_id": "cdse-public",
            "username": user,
            "password": password,
        }
    else:
        raise SystemExit("Configure Copernicus OAuth credentials in the environment")
    return json.loads(
        _request(
            TOKEN_URL,
            urllib.parse.urlencode(credentials).encode(),
            {"Content-Type": "application/x-www-form-urlencoded"},
        )
    )["access_token"]


def _processing_query() -> dict:
    west, south, east, north = transform_bounds("EPSG:4326", CRS, *AOI_WGS84)
    west, south = [
        math.floor(bound / GRID_SIZE_M) * GRID_SIZE_M for bound in (west, south)
    ]
    east, north = [
        math.ceil(bound / GRID_SIZE_M) * GRID_SIZE_M for bound in (east, north)
    ]
    return {
        "input": {
            "bounds": {
                "bbox": [west, south, east, north],
                "properties": {"crs": "http://www.opengis.net/def/crs/EPSG/0/32737"},
            },
            "data": [
                {
                    "type": "sentinel-1-grd",
                    "dataFilter": {
                        "timeRange": {"from": ACQUISITION_FROM, "to": ACQUISITION_TO},
                        "acquisitionMode": "IW",
                        "polarization": "DV",
                        "orbitDirection": "ASCENDING",
                    },
                    "processing": {
                        "orthorectify": True,
                        "backCoeff": "SIGMA0_ELLIPSOID",
                        "demInstance": "COPERNICUS_30",
                    },
                }
            ],
        },
        "output": {
            "width": (east - west) // PIXEL_SIZE_M,
            "height": (north - south) // PIXEL_SIZE_M,
            "responses": [{"identifier": "default", "format": {"type": "image/tiff"}}],
        },
        "evalscript": EVALSCRIPT,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-root",
        type=Path,
        default=Path(
            os.environ.get("ORBITFORGE_AMBOSELI_INPUT_DIR", "data/raw/amboseli")
        ),
    )
    args = parser.parse_args()
    search_url = (
        STAC_SEARCH_URL
        + "?"
        + urllib.parse.urlencode(
            {
                "bbox": ",".join(map(str, AOI_WGS84)),
                "datetime": f"{ACQUISITION_FROM}/{ACQUISITION_TO}",
                "collections": "sentinel-1-grd",
                "limit": 10,
            }
        )
    )
    matches = json.loads(_request(search_url))["features"]
    if [item["id"] for item in matches] != [CATALOG_ITEM_ID]:
        raise SystemExit(
            "Copernicus catalog did not resolve the selected time and area to exactly one expected product"
        )
    item = matches[0]
    query = _processing_query()
    radar = _request(
        PROCESS_URL,
        json.dumps(query).encode(),
        {"Authorization": f"Bearer {_token()}", "Content-Type": "application/json"},
    )
    if radar[:4] not in {b"II*\x00", b"MM\x00*"}:
        raise SystemExit("Copernicus Process API did not return the expected GeoTIFF")
    root = args.output_root
    root.mkdir(parents=True, exist_ok=True)
    temporary = root / f".{BUNDLE_FILENAME}.tmp"
    temporary.write_bytes(radar)
    provenance = {
        "source_provider": "Copernicus Data Space Ecosystem Sentinel Hub Process API",
        "product_id": item["id"],
        "acquired_at": item["properties"]["datetime"],
        "source_catalog_url": CATALOG_URL,
        "source_search_url": search_url,
        "process_url": PROCESS_URL,
        "source_assets": {
            band: {
                "href": item["assets"][band]["href"],
                "role": "upstream GRD measurement",
            }
            for band in ("vv", "vh")
        },
        "source_attribution": "Contains modified Copernicus Sentinel-1 data (2026), processed by Copernicus Data Space Ecosystem.",
        "backscatter_coefficient": "SIGMA0_ELLIPSOID",
        "units": "linear_power",
        "bands": ["VV", "VH", "dataMask"],
        "crs": CRS,
        "pixel_size_m": PIXEL_SIZE_M,
        "raster_sha256": file_sha256(temporary),
        "process_request": query,
    }
    temporary.replace(root / BUNDLE_FILENAME)
    (root / PROVENANCE_FILENAME).write_text(json.dumps(provenance, indent=2) + "\n")
    print(
        f"Wrote {BUNDLE_FILENAME} and {PROVENANCE_FILENAME} for {item['id']} to {root}."
    )


if __name__ == "__main__":
    main()
