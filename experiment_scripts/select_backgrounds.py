#!/usr/bin/env python3
"""Select 15 stratified real PMPS background pointings (LOW / MEDIUM / HIGH RFI & red-noise)."""
import csv, json, math, os, sys
from collections import Counter, defaultdict
from multiprocessing import Pool
import numpy as np

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if _SCRIPT_DIR not in sys.path:
    sys.path.insert(0, _SCRIPT_DIR)
import repro_config as cfg
import pipeline
from verify_all_ffa_matches import OUT_DIR, BASE, parse_fil_hdr, beam_char

CAL_DIR = cfg.get_cal_dir()


def measure_bg_red_and_good(fn):
    path = cfg.resolve_fil_path(fn)
    hdr = parse_fil_hdr(path)
    t_obs = hdr["nsamp_raw"] * hdr["tsamp"]
    if t_obs < 2050.0:
        return None
    ds = 40  # 10 ms
    nch = hdr["nchans"]
    bpr = nch // 8
    ts_ds = hdr["tsamp"] * ds
    red_vals = []
    n_good_list = []
    p0_means = []
    with open(path, "rb") as f:
        for t_s in np.linspace(150.0, 1900.0, 8):
            s0 = int(t_s / hdr["tsamp"])
            n_samp = 2000 * ds  # 20 s
            if s0 + n_samp > hdr["nsamp_raw"]:
                continue
            f.seek(hdr["header_size"] + s0 * bpr)
            raw = f.read(n_samp * bpr)
            bits = np.unpackbits(np.frombuffer(raw, dtype=np.uint8), bitorder="little").astype(np.float32)
            arr = bits[:2000 * ds * nch].reshape(2000, ds, nch).mean(axis=1)
            p0 = arr.mean(axis=0)
            st = arr.std(axis=0)
            good = (st > 1e-4) & (p0 > 0.05) & (p0 < 0.95)
            ng = int(good.sum())
            if ng < 72:
                return None
            n_good_list.append(ng)
            p0_means.append(float(p0[good].mean()))
            ts = (arr[:, good] - p0[good]).sum(axis=1)
            # White noise 10ms MAD
            mad10 = np.median(np.abs(ts - np.median(ts))) * 1.4826 + 1e-9
            # 500ms boxcar MAD
            w500 = 50
            sm = np.convolve(ts, np.ones(w500, dtype=np.float32), mode="valid")
            mad500 = np.median(np.abs(sm - np.median(sm))) * 1.4826 + 1e-9
            red_vals.append(float((mad500 / math.sqrt(w500)) / mad10))
    if len(red_vals) < 6:
        return None
    return {
        "file": fn,
        "ngood_min": int(min(n_good_list)),
        "p0_mean": round(float(np.mean(p0_means)), 4),
        "red_med": round(float(np.median(red_vals)), 3),
        "red_max": round(float(np.max(red_vals)), 3),
        "t_obs": round(t_obs, 2),
    }


def main():
    cal_dir = cfg.get_cal_dir()
    os.makedirs(cal_dir, exist_ok=True)
    ukp_path = os.path.join(cfg.MANIFESTS_DIR, "unified_known_pulsars_v2.tsv")
    if not os.path.exists(ukp_path):
        ukp_path = os.path.join(cal_dir, "unified_known_pulsars_v2.tsv")
    known_beams = {r["file"] for r in csv.DictReader(open(ukp_path), delimiter="\t")} if os.path.exists(ukp_path) else set()
    coords = cfg.load_beam_coords()

    # Load ATNF coords to exclude beams within 0.35 deg of known ATNF pulsars
    atnf_pts = []
    with open(cfg.get_atnf_psrcat_path()) as f:
        for line in f:
            p = line.split()
            if len(p) >= 7 and p[5] != "*" and p[6] != "*":
                gl, gb = float(p[5]), float(p[6])
                if gl > 180.0: gl -= 360.0
                atnf_pts.append((gl, gb))
    atnf_arr = np.array(atnf_pts, dtype=np.float64)

    # Count raw candidates & events per file from all_0929_candidates.tsv
    raw_cands_cnt = Counter()
    with open(f"{BASE}/all_0929_candidates.tsv") as f:
        for r in csv.DictReader(f, delimiter="\t"):
            raw_cands_cnt[r["file"]] += 1

    ev_cnt = Counter()
    ev_by_file = defaultdict(list)
    with open(f"{BASE}/all_0929_events.tsv") as f:
        for r in csv.DictReader(f, delimiter="\t"):
            ev_cnt[r["file"]] += 1

    # Build eligible candidates (beam '1' or '2' or '3' from PM0025..PM0158, 1 pointing per PM field batch)
    eligible = []
    seen_pt = set()
    for fn, (gl, gb) in coords.items():
        fld = fn[:6]
        if not ("PM0025" <= fld <= "PM0158"):
            continue
        if fn in known_beams or fn not in raw_cands_cnt:
            continue
        pt = pipeline.pointing_of(fn)
        if pt in seen_pt:
            continue
        # Check ATNF proximity >= 0.35 deg
        cosb = math.cos(math.radians(gb))
        dmin = float(np.min(np.hypot((atnf_arr[:, 0] - gl) * cosb, atnf_arr[:, 1] - gb)))
        if dmin < 0.35:
            continue
        # Check all 13 sibling .fil exist on disk
        all13 = all(os.path.exists(cfg.resolve_fil_path(f"{pt}{beam_char(b)}1")) for b in range(1, 14))
        if not all13:
            continue
        seen_pt.add(pt)
        eligible.append((raw_cands_cnt[fn], ev_cnt[fn], fn, pt, gl, gb))

    eligible.sort()
    print(f"Eligible 13-beam complete pointings (clean of known pulsars): {len(eligible)}")
    # Pick 35 candidates from bottom 25%, 35 from middle 40-60%, 35 from top 75-95% (excluding extreme corrupted dead files)
    n = len(eligible)
    sample = (
        eligible[int(0.03*n):int(0.03*n)+40]
        + eligible[int(0.45*n):int(0.45*n)+40]
        + eligible[int(0.82*n):int(0.82*n)+40]
    )
    sample_fns = [x[2] for x in sample]
    meta_map = {x[2]: x for x in sample}
    with Pool(16) as pool:
        measured = [m for m in pool.map(measure_bg_red_and_good, sample_fns) if m is not None]

    # Attach candidate counts and stratify
    enriched = []
    for m in measured:
        rc, ec, fn, pt, gl, gb = meta_map[m["file"]]
        enriched.append({
            **m,
            "pointing": pt,
            "l_deg": f"{gl:.3f}",
            "b_deg": f"{gb:.3f}",
            "n_raw_cands": rc,
            "n_events": ec,
        })

    # Rank cleanly into LOW, MEDIUM, HIGH (ensuring distinct PM fields when possible)
    # LOW: n_raw_cands <= p30 and red_med <= 1.25
    # HIGH: n_raw_cands >= p70 or red_med >= 1.50
    rcs = sorted(x["n_raw_cands"] for x in enriched)
    p30, p45, p60, p75 = np.percentile(rcs, [30, 45, 60, 75])
    low_pool = sorted([x for x in enriched if x["n_raw_cands"] <= p30 and x["red_med"] <= 1.25], key=lambda x: (x["red_med"], x["n_raw_cands"]))
    mid_pool = sorted([x for x in enriched if p45 <= x["n_raw_cands"] <= p60 and 1.15 <= x["red_med"] <= 1.55], key=lambda x: abs(x["n_raw_cands"] - np.median(rcs)))
    high_pool = sorted([x for x in enriched if x["n_raw_cands"] >= p75 and (x["red_med"] >= 1.30 or x["n_raw_cands"] >= rcs[int(0.88*len(rcs))])], key=lambda x: -(x["n_raw_cands"] + 200 * x["red_med"]))

    def pick_5(pool_list, tag, used_fields):
        chosen = []
        for x in pool_list:
            fld = x["file"][:6]
            if fld in used_fields:
                continue
            used_fields.add(fld)
            chosen.append({**x, "stratum": tag})
            if len(chosen) == 5:
                return chosen
        for x in pool_list:
            if x["file"] not in {c["file"] for c in chosen}:
                chosen.append({**x, "stratum": tag})
                if len(chosen) == 5:
                    return chosen
        return chosen

    used_fields = set()
    sel = pick_5(low_pool, "LOW", used_fields) + pick_5(mid_pool, "MEDIUM", used_fields) + pick_5(high_pool, "HIGH", used_fields)
    print(f"Selected {len(sel)} stratified backgrounds:")
    for x in sel:
        print(f"  {x['stratum']:6s} | {x['file']:12s} | raw_cands={x['n_raw_cands']:4d} | events={x['n_events']:3d} | red_med={x['red_med']:.3f} (max={x['red_max']:.3f}) | ngood={x['ngood_min']}")

    out_tsv = os.path.join(cal_dir, "stratified_15_backgrounds.tsv")
    with open(out_tsv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(sel[0].keys()), delimiter="\t")
        w.writeheader()
        w.writerows(sel)

    # Pre-extract all_0929_events for the 15 selected pointings (all 13 beams!)
    sel_pts = {x["pointing"] for x in sel}
    sib_events = defaultdict(list)
    with open(f"{BASE}/all_0929_events.tsv") as f:
        for r in csv.DictReader(f, delimiter="\t"):
            pt = pipeline.pointing_of(r["file"])
            if pt in sel_pts:
                sib_events[r["file"]].append({
                    "file": r["file"],
                    "mjd": float(r["mjd"]),
                    "dm": float(r["dm"]),
                    "width_ms": float(r["width_ms"]),
                    "snr": float(r["snr"]),
                    "dm_hits": int(r["dm_hits"]),
                    "beam": int(r["beam"]),
                })
    with open(os.path.join(cal_dir, "bg15_sibling_events.json"), "w") as f:
        json.dump(sib_events, f)
    print(f"Pre-cached sibling events for {len(sib_events)} beam files across 15 pointings.")


if __name__ == "__main__":
    main()
