# data/

| File | In git? | Where from |
|---|---|---|
| `ahn6_copc_laz_leeuwarden.geojson` | yes | hackathon data list (AHN6 2026 point-cloud tile index) |
| `ortho_cir_2026_leeuwarden.geojson` | yes | hackathon data list (2026 CIR orthophoto tile index; the RGB tiles have the same names under `/rgb/`) |
| `obliek_hackathon2026.gpkg` | **no** | hackathon dataroom. It contains temporary links to hackathon-only imagery. |
| `oblique/` | **no** | filled by `run_block.py --steps prepare`. Delete after 12 Dec 2026. |

The tile links are read remotely (COPC and Cloud-Optimised GeoTIFF), so no point cloud or orthophoto needs to be downloaded.
