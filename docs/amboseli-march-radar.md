# March Sentinel-1 input for Amboseli

The trained workflow uses the Sentinel-1A acquisition that began at 15:47:47 UTC on March 16, 2026. The Copernicus Data Space Process API returns a clipped, orthorectified area in UTM zone 37 south with 10 m grid spacing, linear Sigma0 Ellipsoid power for VV and VH, and a data mask. The request uses the Copernicus 30 m DEM. The selected frame and acquisition are recorded in the [Copernicus catalog](https://stac.dataspace.copernicus.eu/v1/collections/sentinel-1-grd/items/S1A_IW_GRDH_1SDV_20260316T154747_20260316T154812_063654_080064_6B83_COG).

## Fetch the input

Use existing Copernicus credentials in the server environment. The fetch script accepts `CDSE_CLIENT_ID` and `CDSE_CLIENT_SECRET`, or `CDSE_USERNAME` and `CDSE_PASSWORD` for the public Copernicus client. The same directory must contain the existing Amboseli inputs. Set `ORBITFORGE_AMBOSELI_INPUT_DIR` if they are outside the default `data/raw/amboseli`.

```sh
uv run python scripts/fetch_amboseli_march_radar.py
```

The script writes `march-rtc.tif` and `march-rtc.json`. The receipt records the product, processing request and TIFF SHA-256. The worker verifies the receipt and GeoTIFF and records both file checksums. All scoring after acquisition uses the local input bundle. [Copernicus Sentinel-1 processing options](https://documentation.dataspace.copernicus.eu/APIs/SentinelHub/Data/S1GRD.html)

## Model input and coverage

Each 60 m reporting cell uses the mean linear power in a complete block of 36 native samples, followed by `10 × log10(power)` for each polarization. Zero-power samples with a valid data mask participate in the linear average. A cell is unknown if any sample is masked, negative or nonfinite, or either band has a nonpositive mean. In the retrieved clip, the data mask marked all 681,228 native samples present, and 612,053 individual samples had positive power in both bands. All 18,923 aggregates yielded usable dB pairs, with full valid coverage of each demonstration road and its 160 m corridor.

Inference applies the exported benchmark model to VV dB, VH dB and their difference. The 0.40 and 0.70 score thresholds are fixed planning policy. The GeoTIFF preserves the working UTM grid, and the GeoJSON exports the same cells in WGS84 with explicit null scores for unknown areas. Scores are transferred from the benchmark to this observation at 60 m resolution. Amboseli has no local field-label calibration in this workflow, and water scores may include permanent water. [Sen1Floods11 source specification](https://github.com/cloudtostreet/Sen1Floods11/blob/master/README.md)
