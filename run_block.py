"""
run_block.py - the whole Facade Intelligence pipeline for one block, step by step.

  python run_block.py --bbox 184000 578000 184300 578300 --work work/block1

Steps (run all, or pick with --steps):
  prepare   3DBAG walls + footprints, AHN6 surface models, choose + download oblique photos
  roofs     roof planes, solar and green-roof area from AHN6 + CIR      (roof_passport.py)
  walls     straighten every visible wall at 3 cm/px                     (extract_walls.py)
  mistral   count windows + size glass with Mistral Large 3 on Nebul     (needs NEBUL_API_KEY)
  sam       outline windows with SAM 3                                    (needs --sam-weights)
  mapillary street photos around the block                               (needs MAPILLARY_TOKEN)
  passport  heat score, actions, demo data                               (heat_passport.py)

Keys come from the environment (or a .env file), never from the command line.
"""
import argparse
import os
import shutil
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
STEPS = ["prepare", "roofs", "walls", "mistral", "sam", "mapillary", "passport"]
MISTRAL = "mistralai/Mistral-Large-3-675B-Instruct-2512"


def load_env(path=".env"):
    if os.path.exists(path):
        for line in open(path):
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                k, v = line.split("=", 1)
                os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


def run(*args):
    print("$", " ".join(str(a) for a in args if not str(a).startswith("sk-")))
    subprocess.run([sys.executable, *map(str, args)], check=True, cwd=HERE)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bbox", nargs=4, type=float, default=[184000, 578000, 184300, 578300])
    ap.add_argument("--work", default="work/block1")
    ap.add_argument("--data", default="data", help="folder with the hackathon downloads (see README)")
    ap.add_argument("--img-dir", default=None, help="where oblique photos go (default <data>/oblique)")
    ap.add_argument("--steps", nargs="*", default=STEPS, choices=STEPS)
    ap.add_argument("--sam-weights", default=None, help="sam3.pt; without it the sam step is skipped")
    ap.add_argument("--solar-roofs", default=None, help="enriched_3dbag.gpkg from leeuwarden-solar-roofs (optional)")
    ap.add_argument("--profile", default=None, help="building_profile_solar.csv from lod-fusion (optional)")
    ap.add_argument("--windows", default=None, help="window file for the passport (default: mistral, else baseline)")
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    load_env(os.path.join(HERE, ".env"))

    work = os.path.abspath(a.work)
    data = os.path.abspath(a.data)
    img = os.path.abspath(a.img_dir or os.path.join(data, "oblique"))
    gpkg = os.path.join(data, "obliek_hackathon2026.gpkg")
    copc = os.path.join(data, "ahn6_copc_laz_leeuwarden.geojson")
    cir = os.path.join(data, "ortho_cir_2026_leeuwarden.geojson")
    walls_dir = os.path.join(work, "walls")
    bb = [f"{v:.0f}" for v in a.bbox]
    os.makedirs(work, exist_ok=True)

    if "prepare" in a.steps:
        sys.path.insert(0, HERE)
        import prepare_block
        prepare_block.prepare(a.bbox, work, gpkg, copc, img)

    if "roofs" in a.steps:
        run("roof_passport.py", "--buildings", os.path.join(work, "pand.gpkg"), "--layer", "pand", "--bbox", *bb,
            "--pc-index", copc, "--cir-index", cir, "--out", os.path.join(work, "roofs.gpkg"))

    if "walls" in a.steps:
        shutil.rmtree(walls_dir, ignore_errors=True)
        run("extract_walls.py", "--gpkg", gpkg, "--walls", os.path.join(work, "walls.pkl"),
            "--dsm", os.path.join(work, "dsm_occluders.pkl"), "--photos", os.path.join(work, "photos.txt"),
            "--img-dir", img, "--out", walls_dir)

    if "mistral" in a.steps:
        if not os.environ.get("NEBUL_API_KEY"):
            print("mistral: skipped (no NEBUL_API_KEY)")
        else:
            os.environ.setdefault("NEBUL_BASE_URL", "https://api.inference.nebul.io/v1")
            for p in ("v3", "v2"):
                run("windows_mistral.py", "--walls", walls_dir, "--model", MISTRAL, "--workers", a.workers, "--prompt", p)
                os.replace(os.path.join(walls_dir, "windows_mistral.csv"), os.path.join(walls_dir, f"windows_{p}.csv"))
            run("combine_windows.py", walls_dir)

    if "sam" in a.steps:
        if not a.sam_weights:
            print("sam: skipped (pass --sam-weights sam3.pt)")
        else:
            run("sam_windows.py", "--walls", walls_dir, "--backend", "sam3", "--weights", os.path.abspath(a.sam_weights))

    if "mapillary" in a.steps:
        if not os.environ.get("MAPILLARY_TOKEN"):
            print("mapillary: skipped (no MAPILLARY_TOKEN)")
        else:
            mdir = os.path.join(work, "mapillary")
            os.makedirs(mdir, exist_ok=True)
            subprocess.run([sys.executable, os.path.join(HERE, "mapillary_coverage.py"), "--bbox-rd",
                            *[str(float(a.bbox[0]) - 50), str(float(a.bbox[1]) - 50), str(float(a.bbox[2]) + 50), str(float(a.bbox[3]) + 50)],
                            "--samples", "0"], check=True, cwd=mdir)

    if "passport" in a.steps:
        if not os.path.exists(os.path.join(walls_dir, "windows_mistral.csv")) and not a.windows:
            run("windows_baseline_run.py", walls_dir)
        args = ["heat_passport.py", "--walls-dir", walls_dir, "--walls-pkl", os.path.join(work, "walls.pkl"),
                "--roofs", os.path.join(work, "roofs.gpkg"), "--dsm", os.path.join(work, "dsm_all.pkl"),
                "--out", os.path.join(work, "demo", "passport")]
        mly = os.path.join(work, "mapillary", "mapillary_points.geojson")
        if os.path.exists(mly):
            args += ["--mapillary", mly]
        if a.windows:
            args += ["--windows", a.windows]
        if a.solar_roofs:
            args += ["--solar-roofs", os.path.abspath(a.solar_roofs)]
        if a.profile:
            args += ["--profile", os.path.abspath(a.profile)]
        os.makedirs(os.path.join(work, "demo"), exist_ok=True)
        run(*args)
        run("make_demo_data.py", os.path.join(work, "demo"), *bb)
        for f in ("index.html",):
            shutil.copy(os.path.join(HERE, "demo", f), os.path.join(work, "demo", f))
        run("make_ortho.py", os.path.join(work, "demo"), *bb)
        print(f"\nDemo ready: cd {os.path.join(work, 'demo')} && python -m http.server 8000  ->  http://localhost:8000")


if __name__ == "__main__":
    main()
