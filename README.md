# Facade Intelligence

A heat and energy passport for every building in a block. For each building it measures the windows on each wall, the glass by compass direction, roof space for solar panels or a green roof, and tree shade on the sunny walls. Each building then gets a 0–100 heat score and a list of actions. Everything is keyed to the 3DBAG building ID.

The sources are open Dutch data: 3DBAG LoD2.2, AHN6 2026 lidar, the 2026 orthophotos and the 2026 oblique pilot photos. The windows are counted by **Mistral Large 3 on Nebul** (EU). SAM 3 is an optional extra for exact window outlines.

Built for the Incognito × BZK hackathon “AI in Vision”, Leeuwarden, 11–12 Dec 2026.

## 1. See the demo (2 minutes, no data needed)

```bash
cd demo
python -m http.server 8000
```
Open http://localhost:8000 and click any building. It shows the area 182760–183000 / 579400–579796 (Leeuwarden centre east), with two tabs: Heat & façades and Solar roofs.

## 2. Set up

```bash
conda create -n facade python=3.11 -y
conda activate facade
pip install -r requirements.txt
```

Put the hackathon downloads in `data/` (see `data/README.md`):
- `obliek_hackathon2026.gpkg`: the oblique photo list. **Hackathon only, so it is not in git.** Download it from the dataroom.
- `ahn6_copc_laz_leeuwarden.geojson` and `ortho_cir_2026_leeuwarden.geojson`: already included.

Copy `.env.example` to `.env` and fill in the keys. `.env` is never committed.

## 3. Run a block

```bash
python run_block.py --bbox 184000 578000 184300 578300 --work work/block1
```

| Step | What it does | Time |
|---|---|---|
| `prepare` | 3DBAG walls and footprints, AHN6 surface models, picks and downloads the oblique photos (7 for the test block) | 4 min |
| `roofs` | roof planes, solar and green-roof area (AHN6 + CIR) | 40 s |
| `walls` | straightens every visible wall at 3 cm/px; parts hidden by buildings are masked | 20 s |
| `mistral` | two Mistral Large 3 passes: count the windows, then size the glass | 8 min |
| `sam` | SAM 3 window outlines (optional, see section 4) | – |
| `mapillary` | street photos around the block | 10 s |
| `passport` | heat score, actions, the demo files in `work/block1/demo/` | 15 s |

Run a single step with `--steps walls mistral`. A step whose key is missing is skipped with a message.

To view the result: `cd work/block1/demo && python -m http.server 8000`

## 3b. Combine with the Solar roofs page (Shivay's leeuwarden-solar-roofs)

His `enriched_3dbag.gpkg` gives the roof still free for new panels per building: after edge strips, obstacles, skylights and existing panels. With it, the passport uses his roof numbers instead of ours, and `make_site.py` builds one site with two tabs (**Heat & façades** and **Solar roofs**) in one look.

```bash
python run_block.py --bbox 182760 579400 183000 579796 --work work/centre --solar-roofs data/solar_roofs/enriched_3dbag.gpkg
python make_site.py work/centre/demo ../leeuwarden-solar-roofs/site work/centre/site
cd work/centre/site && python -m http.server 8000
```

## 4. SAM 3 window outlines (optional)

**No NVIDIA GPU?** Open `sam3_colab.ipynb` in Google Colab (File → Upload notebook), switch to a T4 GPU and run the cells top to bottom. It installs everything, downloads SAM 3, runs a 20-wall test with pictures, then all walls, compares with Mistral and gives you `windows_sam_sam3.csv`.

On your own machine:

1. `pip install -r requirements-sam.txt`. Install the PyTorch build for your machine first. With an NVIDIA GPU: `pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126`. Without one: `pip install torch torchvision`.
2. Log in at huggingface.co, accept the SAM License on the **facebook/sam3** page, and download the checkpoint as `sam3.pt`.
3. Test on 20 walls, then look at the masks in `work/block1/walls/sam_sam3/`:
   ```bash
   python sam_windows.py --walls work/block1/walls --backend sam3 --weights sam3.pt --limit 20
   ```
4. Run all walls, then build the passports from SAM's glass:
   ```bash
   python run_block.py --work work/block1 --steps sam passport --sam-weights sam3.pt --windows windows_sam_sam3.csv
   ```
On a GPU all walls take a few minutes. On a CPU, expect roughly 10–30 s per wall.

**What SAM 3 gets:** the straightened wall images, not the raw oblique photos. At 3 cm per pixel, each mask pixel is 9 cm². It also gets the text prompt `window`. The script enlarges walls 3×, drops masks that are mostly in hidden parts or not window-shaped, and writes the glass per wall in the same format as Mistral.

## How sure are the numbers?
- **Camera model:** 3DBAG roof edges land within 10–30 cm of the real edges, checked on all four camera heads. The F photos are stored rotated 180°; `oblique_camera.py` turns them back per photo.
- **Roofs:** the AHN6 2026 slope and direction match 3DBAG (AHN5) to a median of 0.2° and 0.5°.
- **Windows: SAM 3 (main) and Mistral Large 3 (second opinion).** On 1,398 walls, SAM 3 outlines windows tightly and rarely invents any. On 57 house walls Mistral saw three or more windows where SAM saw none. In 10 of those checked by eye, SAM was right every time: blank gables, walls behind bare trees, a door. SAM does miss some small or dark windows. In an eye check of 10 walls, SAM was off by 0.75 windows per wall and Mistral by 0.85. The demo uses SAM's glass and count, and marks walls where the two disagree by three or more windows. A hand-labelled set of about 30 walls would give a real error rate.
- **Hidden walls:** the photos were taken leaf-off (19 March 2026), so only buildings and ground count as blocking the view. Bare trees do not. Tree shade for the score comes from the full surface model.
- **Sheds and garages** (under 40 m², or one floor under 60 m² and 4.5 m) get no score.

The score is a relative ranking for one neighbourhood, not a TOjuli or NTA 8800 calculation.

## Files
`run_block.py` (pipeline) · `prepare_block.py` · `bag3d.py` (3DBAG API) · `oblique_camera.py` (camera model) · `occlusion.py` · `facade.py` / `extract_walls.py` (straightening) · `windows_mistral.py` + `combine_windows.py` · `sam_windows.py` · `windows_baseline*.py` (no-model fallback) · `roof_passport.py` · `mapillary_coverage.py` · `heat_passport.py` · `make_demo_data.py` · `make_ortho.py` · `walls_from_photo.py` (one photo, quick look) · `demo/index.html`

## Data rules
- **Oblique photos and anything cut from them** (`data/oblique/`, `work/*/walls/`) are for this hackathon only. They stay out of git and must be deleted after 12 Dec 2026. The demo page contains no oblique pixels, only measurements.
- **Keys** live in `.env` only. Rotate them after the event.
- 3DBAG is CC BY 4.0. Mapillary is CC BY-SA 4.0.
