#!/usr/bin/env python3
"""Centralized path, manifest, ATNF catalog, and Docker configuration for repro_bundle."""
import csv
import json
import math
import os

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
BUNDLE_ROOT = os.path.dirname(SCRIPT_DIR)
CONFIG_DIR = os.path.join(BUNDLE_ROOT, "config")
MANIFESTS_DIR = os.path.join(BUNDLE_ROOT, "manifests")
RESULTS_DIR = os.path.join(BUNDLE_ROOT, "results")
FIGURES_DIR = os.path.join(os.path.dirname(BUNDLE_ROOT), "figures")

DEFAULT_PINNED_IMAGE = (
    "ypmen/pulsarx@sha256:1d2820887609397da4f246373ab61e543e2f668eb7d84c4f53b43863cd29f69b"
)


def _read_pinned_image():
    params_path = os.path.join(CONFIG_DIR, "pipeline_params.json")
    try:
        with open(params_path, encoding="utf-8") as f:
            params = json.load(f)
        digest = params.get("transientx", {}).get("docker_digest", "").strip()
        if digest:
            return digest
    except OSError:
        pass
    return DEFAULT_PINNED_IMAGE


PINNED_PULSARX_IMAGE = _read_pinned_image()


def get_data_root():
    return os.environ.get("PMPS_DATA_ROOT", os.path.join(BUNDLE_ROOT, "data"))


def get_base_dir():
    return os.environ.get("PMPS_BASE_DIR", get_data_root())


def get_out_dir():
    return os.environ.get("REPRO_OUT_DIR", os.path.join(BUNDLE_ROOT, "work_out"))


def get_cal_dir():
    return os.environ.get("REPRO_CAL_DIR", get_out_dir())


def get_step3_dir():
    return os.environ.get("REPRO_STEP3_DIR", os.path.join(get_out_dir(), "step3"))


def get_blind_dir():
    return os.environ.get("REPRO_BLIND_DIR", get_out_dir())


def get_cands_root():
    return os.environ.get(
        "PMPS_CANDS_ROOT", os.path.join(get_data_root(), "search", "wide_sop_td40")
    )


def get_ddplan_path():
    return os.environ.get("DDPLAN_PATH", os.path.join(CONFIG_DIR, "ddplan_wide.txt"))


def get_atnf_psrcat_path():
    return os.environ.get("ATNF_PSRCAT_PATH", os.path.join(CONFIG_DIR, "atnf_psrcat.txt"))


def get_beam_coords_path():
    return os.environ.get("BEAM_COORDS_PATH", "")


def get_docker_image():
    return os.environ.get("PULSARX_IMAGE", PINNED_PULSARX_IMAGE)


def get_docker_user():
    env_u = os.environ.get("PULSARX_DOCKER_USER", "").strip()
    if env_u:
        return env_u
    if hasattr(os, "getuid") and hasattr(os, "getgid"):
        return f"{os.getuid()}:{os.getgid()}"
    return "1000:1000"


def resolve_fil_path(beam_name, data_root=None):
    """Resolve a beam filterbank path across flat or PMPS subdirectory layouts."""
    roots = []
    if data_root:
        roots.append(data_root)
    roots.append(get_data_root())
    base_dir = get_base_dir()
    if base_dir not in roots:
        roots.append(base_dir)

    candidates = []
    fld = beam_name[:6]
    for rt in roots:
        candidates.extend([
            os.path.join(rt, f"{beam_name}.fil"),
            os.path.join(rt, f"{fld}_fil_v2", f"{beam_name}.fil"),
            os.path.join(rt, "cleaned", f"{fld}_fil_v2", f"{beam_name}.fil"),
            os.path.join(rt, "Data", "cleaned", f"{fld}_fil_v2", f"{beam_name}.fil"),
        ])
    for cand in candidates:
        if os.path.exists(cand):
            return cand
    return candidates[0]


def sigproc_raj_to_deg(src_raj):
    """Convert SIGPROC HHMMSS.sss value to Right Ascension in degrees."""
    val = float(src_raj)
    hh = int(val // 10000)
    rem = val - hh * 10000
    mm = int(rem // 100)
    ss = rem - mm * 100
    return 15.0 * (hh + mm / 60.0 + ss / 3600.0)


def sigproc_dej_to_deg(src_dej):
    """Convert SIGPROC +/-DDMMSS.sss value to Declination in degrees."""
    val = float(src_dej)
    sign = -1.0 if val < 0 else 1.0
    aval = abs(val)
    dd = int(aval // 10000)
    rem = aval - dd * 10000
    mm = int(rem // 100)
    ss = rem - mm * 100
    return sign * (dd + mm / 60.0 + ss / 3600.0)


def eq_j2000_to_gal(ra_deg, dec_deg):
    """Convert J2000 (ra_deg, dec_deg) to Galactic (l_deg in [-180, 180], b_deg)."""
    ra = math.radians(ra_deg)
    dec = math.radians(dec_deg)
    x = math.cos(dec) * math.cos(ra)
    y = math.cos(dec) * math.sin(ra)
    z = math.sin(dec)
    # Standard IAU J2000 equatorial -> Galactic rotation matrix
    gx = -0.0548755604 * x - 0.8734370902 * y - 0.4838350155 * z
    gy = 0.4941094279 * x - 0.4448296300 * y + 0.7469822445 * z
    gz = -0.8676661490 * x - 0.1980763734 * y + 0.4559837762 * z
    b = math.degrees(math.asin(max(-1.0, min(1.0, gz))))
    l = math.degrees(math.atan2(gy, gx))
    if l > 180.0:
        l -= 360.0
    return l, b


def coords_from_fil_header(hdr):
    """Compute Galactic (l_deg, b_deg) from SIGPROC header src_raj / src_dej."""
    if "src_raj" not in hdr or "src_dej" not in hdr:
        return 0.0, 0.0
    return eq_j2000_to_gal(sigproc_raj_to_deg(hdr["src_raj"]), sigproc_dej_to_deg(hdr["src_dej"]))


def load_beam_coords():
    """Load known beam Galactic coordinates from BEAM_COORDS_PATH and bundled manifests."""
    coords = {}
    bc_path = get_beam_coords_path()
    search_paths = []
    if bc_path and os.path.exists(bc_path):
        search_paths.append(bc_path)
    default_bc = os.path.join(get_out_dir(), "beam_coords.tsv")
    if os.path.exists(default_bc):
        search_paths.append(default_bc)
    for mname in ("stratified_15_backgrounds.tsv", "heldout_15_backgrounds.tsv"):
        mp = os.path.join(MANIFESTS_DIR, mname)
        if os.path.exists(mp):
            search_paths.append(mp)
    for sp in search_paths:
        with open(sp, encoding="utf-8") as f:
            for r in csv.DictReader(f, delimiter="\t"):
                if "file" in r and "l_deg" in r and "b_deg" in r and r["l_deg"] and r["b_deg"]:
                    coords[r["file"]] = (float(r["l_deg"]), float(r["b_deg"]))
    return coords
