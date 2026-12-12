#!/usr/bin/env bash
# Building profile, solar yield, summer sun on glass, every window and the complexity score
# (scripts by Katy Ma, from KKatyMa/Hackathon-complex-buildings/lod-fusion/leeuwarden),
# run with our measured walls in place of the 112-wall façade test.
#
#   bash lod-fusion/run_lod_fusion.sh <leeuwarden-solar-roofs checkout> <our walls gpkg> <out dir>
#   e.g. bash lod-fusion/run_lod_fusion.sh ../leeuwarden-solar-roofs outputs/centre/facade_walls_sam3_centre.gpkg outputs/centre
set -euo pipefail
SOLAR=$1; WALLS=$2; OUT=$3
HERE=$(cd "$(dirname "$0")" && pwd)
STAGE=$(mktemp -d)
mkdir -p "$STAGE/data" "$STAGE/site" "$OUT"
cp "$SOLAR/data/enriched_3dbag.gpkg" "$STAGE/data/"
cp "$SOLAR/site/data.json" "$SOLAR/site/base.jpg" "$STAGE/site/"
python3 - "$STAGE/data/enriched_3dbag.gpkg" "$WALLS" <<'PY'
import sys, geopandas as gpd
gpkg, walls = sys.argv[1], sys.argv[2]
w = gpd.read_file(walls, layer="wall")
w = w[w.identificatie.isin(gpd.read_file(gpkg, layer="pand").identificatie)]
w.to_file(gpkg, layer="wall", driver="GPKG", engine="pyogrio", layer_options={"OVERWRITE": "YES"})
print(f"wall layer replaced: {len(w)} measured walls")
PY
python3 "$HERE/combine_profile.py" "$STAGE" "$OUT"
python3 "$HERE/solar_profile.py" "$STAGE" "$OUT/building_profile.csv" "$OUT"
python3 "$HERE/windows_all.py" "$STAGE" "$OUT"
rm -rf "$STAGE"
