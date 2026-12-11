"""Fetch 3DBAG buildings (LoD2.2 surfaces) for a bounding box from the 3DBAG API."""
import requests
import numpy as np

API = "https://api.3dbag.nl/collections/pand/items"


def fetch(bbox, limit=100, session=None, max_pages=200):
    """bbox = (xmin, ymin, xmax, ymax) in RD New. Returns a list of buildings:
    {id, attributes, surfaces: [{type, coords (N,3) RD+NAP, attrs}]}"""
    s = session or requests.Session()
    url = f"{API}?bbox={bbox[0]},{bbox[1]},{bbox[2]},{bbox[3]}&limit={limit}"
    out = []
    for _ in range(max_pages):
        r = s.get(url, timeout=120)
        r.raise_for_status()
        d = r.json()
        tr = d["metadata"]["transform"]
        scale, trans = np.array(tr["scale"]), np.array(tr["translate"])
        for f in d.get("features", []):
            verts = np.array(f["vertices"], dtype=float) * scale + trans
            objs = f["CityObjects"]
            parent = next((o for o in objs.values() if o["type"] == "Building"), None)
            pid = next((k for k, o in objs.items() if o["type"] == "Building"), f.get("id"))
            surfaces = []
            for o in objs.values():
                for g in o.get("geometry", []):
                    if g.get("lod") != "2.2" or g["type"] != "Solid":
                        continue
                    sem = g.get("semantics", {})
                    stypes = sem.get("surfaces", [])
                    vals = sem.get("values", [[]])[0]
                    for fi, face in enumerate(g["boundaries"][0]):
                        ring = verts[face[0]]
                        st = stypes[vals[fi]] if fi < len(vals) and vals[fi] is not None else {}
                        surfaces.append({"type": st.get("type", "?"), "coords": ring,
                                         "attrs": {k: v for k, v in st.items() if k != "type"}})
            out.append({"id": pid, "attributes": (parent or {}).get("attributes", {}), "surfaces": surfaces})
        nxt = next((l["href"] for l in d.get("links", []) if l.get("rel") == "next"), None)
        if not nxt or not d.get("features"):
            break
        url = nxt
    return out


def footprints(bbox, session=None):
    """LoD0 footprints + Building attributes from the 3DBAG API as a GeoDataFrame (EPSG:28992),
    shaped like the 3DBAG GeoPackage 'pand' layer (identificatie, b3_*, oorspronkelijkbouwjaar)."""
    import geopandas as gpd
    from shapely.geometry import Polygon, MultiPolygon
    s = session or requests.Session()
    url = f"{API}?bbox={bbox[0]},{bbox[1]},{bbox[2]},{bbox[3]}&limit=100"
    rows = []
    while url:
        r = s.get(url, timeout=120)
        r.raise_for_status()
        d = r.json()
        tr = d["metadata"]["transform"]
        scale, trans = np.array(tr["scale"]), np.array(tr["translate"])
        for f in d.get("features", []):
            verts = np.array(f["vertices"], dtype=float) * scale + trans
            for o in f["CityObjects"].values():
                if o["type"] != "Building":
                    continue
                polys = []
                for g in o.get("geometry", []):
                    if g.get("lod") == "0" and g["type"] == "MultiSurface":
                        for surf in g["boundaries"]:
                            rings = [verts[ring][:, :2] for ring in surf]
                            polys.append(Polygon(rings[0], rings[1:]))
                if polys:
                    geom = polys[0] if len(polys) == 1 else MultiPolygon(polys)
                    rows.append({**o.get("attributes", {}), "geometry": geom})
        url = next((l["href"] for l in d.get("links", []) if l.get("rel") == "next"), None)
        if not d.get("features"):
            break
    return gpd.GeoDataFrame(rows, geometry="geometry", crs="EPSG:28992")
