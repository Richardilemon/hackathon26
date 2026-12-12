# hackathon26: beyond LoD2, AI detail for every 3DBAG building

Solution for the U.S.C.K.I. Incognito × BZK hackathon "AI in Beeld", Leeuwarden, 11–12 December 2026.

The Dutch 3D building model (3DBAG) stops at LoD2: each building is an extruded block with its roof shape. Detail beyond that, such as windows per wall, roof obstacles, existing panels or skylights, normally needs fieldwork, so it is expensive to collect and to keep up to date. We add it from data the government already collects every year: the 2026 oblique and vertical aerial photos and the AHN6 lidar scan. AI fills in the detail, and every result is joined to the 3DBAG building ID.

**Live demo:** https://claude.ai/artifact/714ms1LreNYnLfJqmoFAYR, or open `demo/` locally (see below).

## What each building gets

| Added to the 3DBAG building | How | By |
|---|---|---|
| Windows per wall: count, glass m², glass share | 3DBAG wall projected onto the 2026 oblique photo, straightened to 3 cm/px. SAM 3 outlines the windows; Mistral Large 3 (Nebul, EU) counts again as a check. | Facade Intelligence (this repo) |
| Glass by compass direction, sun-facing glass | From the wall direction and the window outlines | this repo |
| Heat score (0–100) and actions | Summer sun on glass and roof per m² of floor, minus tree shade (AHN6) | this repo |
| Roof still free for solar panels, existing panels, obstacles, skylights | AHN6 roof planes, 5 cm photo, pretrained PV model, edge-margin rule | Shivay (leeuwarden-solar-roofs) |
| Flat roof that could go green, rain storage | AHN6 roof planes + CIR photo | this repo |
| Complexity score: is LoD2 enough for this building? | Roof directions, flat/sloped mix, compactness, convexity, corners | Katy (lod-fusion) |
| Solar yield (kWh/yr) and summer sun on every window | Sun geometry per roof face and window, unshaded upper bound | Katy (lod-fusion) |

## Results for the test area

Leeuwarden centre east, RD x 182760–183000, y 579400–579796.

- **Walls and windows:** 1,484 walls straightened from 4 oblique photos, 1,326 of them on the 475 analysed buildings. SAM 3 outlined the windows on every wall. Façade data now covers **436 of 475 buildings**, up from 22 in the first façade test.
- **Heat:** **37 of 297 homes let in 2.3 times the summer sun of the rest**: 0.10 m² of sun-facing glass per m² of floor, against 0.04. They are about as old as the rest (median 1935) and have as many floors.
- **Roofs:** **18,935 m² of roof still free for panels**. 1,127 m² already has panels, on 76 buildings. Measured obstacles take **12.5 %** of suitable roof, against the 3–5 % assumed nationally.
- **Complexity:** 186 of 475 buildings are complex enough that LoD2 roof numbers need care.
- **Solar yield:** an upper bound of about 3.1 GWh/yr on the usable roofs. Unshaded, because the photos and lidar are leaf-off.

## How sure are the numbers?

- **Windows, checked against an independent method.** Shivay's façade test finds windows with Grounding DINO and SAM, at 5 cm/px. On the 50 walls both pipelines measured, the window-share correlation is **0.67** and the median difference **7 percentage points**. Ours runs about 7 points lower, partly because his test counts doors as openings.
- **Windows, spot checks by eye:**
  - SAM 3 was off by 0.75 windows per wall on 10 walls; Mistral by 0.85.
  - On 10 walls where Mistral saw three or more windows and SAM none, SAM was right every time (blank gables, walls behind bare trees, a door).
  - Not yet validated against a hand-labelled set; that is the next step.
- **Camera model:** 3DBAG roof edges land within 10–30 cm of the real ones, checked on all four oblique heads. The F photos are stored rotated 180°; the code corrects that per photo.
- **Roofs:** AHN6 2026 roof slope and direction match 3DBAG (built from AHN5) to a median of 0.2° and 0.5°.
- **Heat score:** a relative ranking for one neighbourhood. It is not a TOjuli or NTA 8800 calculation, and it says nothing about who lives inside.

## Repository layout

| Path | What |
|---|---|
| `run_block.py` | The Facade Intelligence pipeline for one area: 3DBAG → oblique photos → straightened walls → windows (Mistral / SAM 3) → passports → demo data |
| `*.py` at the top | Pipeline modules: camera model (`oblique_camera.py`), occlusion (`occlusion.py`), walls (`extract_walls.py`), windows (`windows_mistral.py`, `sam_windows.py`), roofs (`roof_passport.py`), passports (`heat_passport.py`), site (`make_site.py`) |
| `sam3_colab.ipynb` | Runs SAM 3 on a free Colab GPU |
| `lod-fusion/` | Katy's profile, solar and window scripts, plus `run_lod_fusion.sh`, which runs them with our measured walls |
| `outputs/centre/` | Results for the test area: our walls (`facade_walls_sam3_centre.gpkg`, same schema as the team's wall layer), passports, building profile with solar yield and complexity, every window |
| `demo/` | The three-tab site: Heat & façades, Solar roofs (Shivay's page) and Building profile (Katy's page), all fed with the same buildings |
| `data/` | Tile indexes and Shivay's `enriched_3dbag.gpkg`. The oblique photo list is not included (hackathon-only). |
| `docs/PIPELINE.md` | Full pipeline notes: setup, every step, SAM 3, what we learned on the real data |

## Run it

```bash
pip install -r requirements.txt

# the demo, no data needed
cd demo && python -m http.server 8000           # http://localhost:8000

# the pipeline for an area (needs data/obliek_hackathon2026.gpkg from the dataroom, keys in .env)
python run_block.py --bbox 182760 579400 183000 579796 --work work/centre \
    --solar-roofs data/solar_roofs/enriched_3dbag.gpkg
python sam_windows.py --walls work/centre/walls --backend sam3 --weights sam3.pt     # or sam3_colab.ipynb
python run_block.py --work work/centre --steps passport --windows windows_sam_sam3.csv \
    --solar-roofs data/solar_roofs/enriched_3dbag.gpkg

# building profile, solar yield, complexity, every window
bash lod-fusion/run_lod_fusion.sh ../leeuwarden-solar-roofs outputs/centre/facade_walls_sam3_centre.gpkg outputs/centre

# passports with complexity and solar yield, then the three-tab site
python run_block.py --work work/centre --steps passport --windows windows_sam_sam3.csv \
    --solar-roofs data/solar_roofs/enriched_3dbag.gpkg --profile outputs/centre/building_profile_solar.csv
python make_site.py work/centre/demo ../leeuwarden-solar-roofs/site work/centre/site \
    ../Hackathon-complex-buildings/lod-fusion/demo/profile.html outputs/centre
```

Keys go in `.env` (see `.env.example`), never on the command line or in git.

## Data and licences

- **3DBAG**, **AHN6** and the **Beeldmateriaal 2026 orthophotos**: CC BY 4.0. **Mapillary**: CC BY-SA 4.0.
- **SAM 3**: SAM License (Meta). **Mistral Large 3**: run on Nebul, an EU-hosted inference service.
- **The 2026 oblique photos are hackathon-only.** Neither the photos nor any crop cut from them are in this repo or on the demo, only the measurements taken from them. Delete local copies after 12 December 2026.

## Team

Richard Ilupeju (façades, windows, heat), Shivay Nagpal (solar roofs), Katy Ma (complex buildings, LoD fusion), and team.
Built with open work by TU Delft (3DBAG).
