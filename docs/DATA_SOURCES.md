# Flood benchmark data source

OrbitForge's `flood-benchmark` data adapter uses the original public **Sen1Floods11 v1.1** hand-labeled Google Cloud Storage source. It uses the official `flood_train_data.csv`, `flood_valid_data.csv`, and `flood_test_data.csv` chip indexes, event metadata, `S1Hand` Sentinel-1 VV/VH inputs, and `LabelHand` labels. It does not use weak labels, Otsu labels, JRC water, Sentinel-2, or generated replacement data.

## Source and citation

- Public bucket: `gs://sen1floods11/v1.1/`
- HTTPS base used by the adapter: <https://storage.googleapis.com/sen1floods11/v1.1/>
- Upstream repository and file descriptions: <https://github.com/cloudtostreet/Sen1Floods11>
- Event metadata: `Sen1Floods11_Metadata.geojson`
- Hand-label splits: `splits/flood_handlabeled/flood_{train,valid,test}_data.csv`
- Hand-labeled rasters: `data/flood_events/HandLabeled/{S1Hand,LabelHand}/`
- Citation: Bonafilia, D., Tellman, B., Anderson, T., Issenberg, E. (2020). *Sen1Floods11: a georeferenced dataset to train and test deep learning flood algorithms for Sentinel-1*. IEEE/CVF Conference on Computer Vision and Pattern Recognition Workshops, 210–211.
- License: the upstream repository documentation does not identify an explicit dataset license. Check the source terms before redistribution. OrbitForge leaves downloaded source rasters in its local runtime cache and does not package them into output artifacts.

## Bounded acquisition and partitions

**Protocol v2** downloads official split tables and event metadata, then selects 12 paired chips deterministically: three distinct training events with two chips per event, two different development events with one chip per event, and two different evaluation events with two chips per event. Event assignment and hash-ordered chip selection are frozen from the official split tables, seed, and event names before any raster labels are read. The groups are event names (the filename prefix, with upstream `Mekong` mapped to event metadata location `Cambodia`); the train/development/evaluation chip sources remain their corresponding official split CSVs. The 12-chip sample is a bounded engineering benchmark, not an estimate of full-dataset performance.

The earlier four-chip prototype had only one evaluation event/chip and can yield inadequate class coverage (an actual prototype evaluation sample had one class). That subset is retained only as historical development evidence and must not be used to claim benchmark performance. Protocol v2 does not select replacement chips from observed labels or model scores. A run with inadequate class coverage is reported and withheld by the downstream benchmark gate.

`source_manifest` is JSON-serializable and contains source-level attribution, license statement, event assignment, split/index/metadata URLs, downloaded object URLs, byte sizes, and locally calculated SHA-256 hashes. Each in-memory `scenes` entry includes `scene_id`, event and split, official event metadata/acquisition date, source URLs/checksums, CRS/WKT, affine transform and GDAL transform coefficients, bounds/dimensions, plus raster arrays (`features`, `labels`, `sensor_valid_mask`, `valid_mask`) and separate invalid-sensor / unknown-label counts. Raster arrays and CRS/affine objects are runtime-only and should not be copied into JSON output. `X`, `y`, `groups`, `coords`, `splits`, `row_ids`, `sample_scene_index`, and `sample_row_col` are aligned sample arrays. `scenes` retains full-chip arrays so export can preserve the source grids.

At most 12 S1/hand-label pairs are allowed by the adapter (the protocol v2 fixed selection is twelve), and downloaded bytes across split indexes, metadata, and paired rasters are capped at 64 MiB per preparation. Cached source files are reused and SHA-256 checked against adjacent `.sha256` sidecars; a mismatch triggers one redownload. Transient network failures can be retried up to two times after the initial attempt. These are bounded source-fetch repairs only, not a promise that arbitrary source failures can be repaired. The upstream bucket does not publish checksums in the interface used here, so these are integrity records for the downloaded bytes, not publisher-authenticated checksums. The source manifest records each URL, calculated checksum, byte length, event assignment, CRS, transform, bounds, acquisition date, per-split sampled class counts, and any cache/network repairs. Source data stays under the caller-provided runtime cache directory.

Each selected chip is 512 × 512. Sentinel-1 is read as two backscatter bands in dB (`VV`, `VH`); model features are `vv_db`, `vh_db`, and `vv_minus_vh_db`. Hand labels are `0` non-water, `1` water, and `-1`/other unknown. Sensor invalidity (non-finite/nodata/masked S1 pixels) is counted separately from unknown labels; only pixels valid in both sources are included in sampled training rows. No feature values are used to infer missing labels.

The deterministic sample is uniform over eligible pixels within each selected scene, with a per-scene allocation before any remainder is assigned. The returned `groups` and `splits` stay event-disjoint. Prediction output writes one probability GeoTIFF and one transparent PNG preview per evaluation scene. The GeoTIFF has the source CRS and affine transform preserved and invalid sensor pixels encoded as nodata; the PNG is only a pixel preview with source CRS/bounds in metadata and no basemap. A GeoJSON file records evaluation footprints and sampled evaluation points. These maps describe performance on this benchmark subset only and do not establish operational flood detection validity.

## Local cache and output

The adapter writes source data under `<cache_dir>/sen1floods11/v1.1/`. Typical caller behavior is:

```python
bundle = prepare_flood_benchmark(cache_dir, max_samples=5000, seed=42, emit=emit)
artifacts = export_prediction_rasters(bundle, predict, output_dir)
```

Network access is limited to the fixed public GCS object URLs in `benchmark.py`; no user-provided path or URL is fetched. A missing object, unexpected grid, unsupported event prefix, or over-budget download fails explicitly. There is no synthetic fallback.
