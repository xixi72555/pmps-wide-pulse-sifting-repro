#!/usr/bin/env python3
"""Step 3 Task 5 (Fast Pre-sliced + Parallelized): Survey-Weighted, Exact 13-Beam
Hexagonal Overlap-Corrected Effective Exposure & Conditional 95% C.L. Event-Rate Upper Limits.
"""
import os, sys, csv, glob, json, math, time
from collections import Counter, defaultdict
from multiprocessing import Pool
import numpy as np

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if _SCRIPT_DIR not in sys.path:
    sys.path.insert(0, _SCRIPT_DIR)
import repro_config as cfg

BASE = cfg.get_base_dir()
OUT_DIR = cfg.get_out_dir()
CAL_DIR = cfg.get_cal_dir()
STEP3_DIR = cfg.get_step3_dir()

ALL_SKY_DEG2 = 41252.96125
FWHM_DEG = 14.4 / 60.0  # 0.24 deg
POISSON_95 = -math.log(0.05)  # 2.99573227355


def monotone_iso(xs, ys):
    if not xs:
        return [], []
    pairs = sorted(zip(xs, ys), key=lambda t: t[0])
    ux, uys = [], []
    for x, y in pairs:
        if ux and abs(x - ux[-1]) < 1e-6:
            uys[-1].append(y)
        else:
            ux.append(x)
            uys.append([y])
    uy = [float(np.mean(v)) for v in uys]
    blocks = [[y, 1] for y in uy]
    i = 0
    while i < len(blocks) - 1:
        if blocks[i][0] > blocks[i + 1][0]:
            tw = blocks[i][1] + blocks[i + 1][1]
            avg = (blocks[i][0] * blocks[i][1] + blocks[i + 1][0] * blocks[i + 1][1]) / tw
            blocks[i] = [avg, tw]
            blocks.pop(i + 1)
            if i > 0:
                i -= 1
        else:
            i += 1
    out_y = []
    for val, cnt in blocks:
        out_y.extend([val] * cnt)
    return ux, out_y


def compute_survey_strata_weights():
    raw_cnt = Counter()
    with open(f"{BASE}/all_0929_candidates.tsv") as f:
        for r in csv.DictReader(f, delimiter="\t"):
            raw_cnt[r["file"]] += 1

    beams = []
    for d in sorted(glob.glob(os.path.join(cfg.get_data_root(), "**", "PM*_fil_v2"), recursive=True)):
        with os.scandir(d) as it:
            for e in it:
                if e.name.endswith(".fil"):
                    fn = e.name[:-4]
                    dur_s = max(0.0, (e.stat().st_size - 350.0) / 48000.0)
                    beams.append((fn, dur_s, raw_cnt.get(fn, 0)))

    tot_s = sum(x[1] for x in beams)
    tot_hr = tot_s / 3600.0
    tot_day = tot_hr / 24.0

    def calc_w(c_lo, c_hi):
        s_lo = sum(d for _, d, rc in beams if rc <= c_lo)
        s_md = sum(d for _, d, rc in beams if c_lo < rc <= c_hi)
        s_hi = sum(d for _, d, rc in beams if rc > c_hi)
        n_lo = sum(1 for _, _, rc in beams if rc <= c_lo)
        n_md = sum(1 for _, _, rc in beams if c_lo < rc <= c_hi)
        n_hi = sum(1 for _, _, rc in beams if rc > c_hi)
        return {
            "c_lo": c_lo, "c_hi": c_hi,
            "LOW": s_lo / tot_s, "MEDIUM": s_md / tot_s, "HIGH": s_hi / tot_s,
            "counts": {"LOW": n_lo, "MEDIUM": n_md, "HIGH": n_hi},
            "hours": {"LOW": round(s_lo / 3600.0, 2), "MEDIUM": round(s_md / 3600.0, 2), "HIGH": round(s_hi / 3600.0, 2)},
        }

    return {
        "n_beams": len(beams),
        "t_obs_hr": tot_hr,
        "t_obs_day": tot_day,
        "primary": calc_w(7, 38),
        "alt_tertile": calc_w(6, 30),
        "alt_wide": calc_w(10, 50),
    }


def load_13beam_offsets_deg():
    coords = cfg.load_beam_coords()
    pt0 = "PM0025_001"
    if f"{pt0}11" in coords:
        l0, b0 = coords[f"{pt0}11"]
        cosb = math.cos(math.radians(b0))
        offs = []
        for b in range(1, 14):
            bc = str(b) if b <= 9 else chr(ord("A") + b - 10)
            l, bb = coords[f"{pt0}{bc}1"]
            offs.append(((l - l0) * cosb, bb - b0))
        return np.array(offs, dtype=np.float64)
    # Standard Parkes 13-beam multibeam receiver footprint offsets (deg)
    r1 = 29.15 / 60.0
    r2 = math.sqrt(3.0) * r1
    r3 = 2.0 * r1
    offs = [(0.0, 0.0)]
    for k in range(6):
        ang = math.radians(k * 60.0)
        offs.append((r1 * math.cos(ang), r1 * math.sin(ang)))
    for k in range(6):
        if k % 2 == 0:
            ang = math.radians(k * 60.0)
            offs.append((r3 * math.cos(ang), r3 * math.sin(ang)))
        else:
            ang = math.radians(k * 60.0 + 30.0)
            offs.append((r2 * math.cos(ang), r2 * math.sin(ang)))
    return np.array(offs, dtype=np.float64)


def build_active_grid(beam_offs_deg, grid_step_deg, box_half_deg=1.55):
    xs = np.arange(-box_half_deg, box_half_deg + 0.5 * grid_step_deg, grid_step_deg)
    ys = np.arange(-box_half_deg, box_half_deg + 0.5 * grid_step_deg, grid_step_deg)
    gx, gy = np.meshgrid(xs, ys)
    r2 = (gx[:, :, None] - beam_offs_deg[None, None, :, 0]) ** 2 + (gy[:, :, None] - beam_offs_deg[None, None, :, 1]) ** 2
    B13 = np.where(r2 <= (2.5 * FWHM_DEG) ** 2, np.exp(-4.0 * math.log(2.0) * r2 / (FWHM_DEG ** 2)), 0.0)
    B13_act = np.ascontiguousarray(B13[B13.max(axis=2) > 0], dtype=np.float64)
    thetas = np.linspace(0.0, 2.5 * FWHM_DEG, 400)
    dth = thetas[1] - thetas[0]
    B1 = np.exp(-4.0 * math.log(2.0) * (thetas / FWHM_DEG) ** 2)
    return B13_act, grid_step_deg ** 2, thetas, dth, B1


def eval_curve_for_slice(sub_rows, pass_col, strata_w):
    curves = {}
    f_max_list, f_min_list = [], []
    for st in ("LOW", "MEDIUM", "HIGH"):
        sr = [r for r in sub_rows if r["stratum"] == st]
        if not sr:
            continue
        by_key = defaultdict(list)
        for r in sr:
            key = round(float(r["fluence_jy_ms"]), 0) if r["suite"] == "bright_end" else round(float(r["snr_inj"]), 1)
            by_key[key].append(r)
        xs = [float(np.mean([float(x["fluence_jy_ms"]) for x in grp])) for _, grp in sorted(by_key.items())]
        ys = [float(np.mean([int(x[pass_col]) for x in grp])) for _, grp in sorted(by_key.items())]
        fk, ck = monotone_iso(xs, ys)
        curves[st] = (np.array([0.85 * fk[0]] + fk, dtype=np.float64), np.array([0.0] + ck, dtype=np.float64))
        f_max_list.append(max(xs))
        f_min_list.append(min(xs))
    if not curves:
        return None, 0.0, 0.0
    w_sum = sum(strata_w[st] for st in curves)

    def eval_eta_vec(f_arr):
        tot = np.zeros_like(f_arr, dtype=np.float64)
        for st, (fx, cy) in curves.items():
            tot += (strata_w[st] / w_sum) * np.interp(f_arr, fx, cy, left=0.0, right=cy[-1])
        return tot

    return eval_eta_vec, float(np.median(f_max_list)), float(np.min(f_min_list))


def eval_omega_both(f0, eval_eta_vec, B13_act, pix_area, thetas=None, dth=None, B1=None):
    if eval_eta_vec is None:
        return 0.0, 0.0, 0.0
    f_act = f0 * B13_act
    p_act = np.where(f_act > 0, eval_eta_vec(f_act), 0.0)
    p_union = 1.0 - np.prod(1.0 - p_act, axis=1)
    om_13_per = float(np.sum(p_union) * pix_area / 13.0)
    if B1 is None:
        return om_13_per, 0.0, 0.0
    c1 = eval_eta_vec(f0 * B1)
    om_1b = float(np.sum(c1 * 2.0 * math.pi * thetas) * dth)
    om_vor_per = float(np.sum(np.max(p_act, axis=1)) * pix_area / 13.0)
    return om_13_per, om_1b, om_vor_per


# Global shared grid for Pool workers (initialized before fork!)
G = {}


def worker_task(arg):
    idx_task, label, dm_label, w_str, morph_lbl, sub_rows, f_list = arg
    w_prim = G["w_prim"]
    t_day = G["t_day"]
    pts_by_stratum = G["pts_by_stratum"]
    B13_f, pa_f, th_f, dth_f, B1_f = G["fine"]
    B13_b, pa_b = G["boot"]

    is_merged = label in ("MERGED_DM_500_7800_UNIF", "MORPH_DM_500_5000")
    if is_merged:
        dm_groups = defaultdict(list)
        for r in sub_rows:
            dm_groups[float(r["dm_inj"])].append(r)
        dm_keys = sorted(dm_groups.keys())
        fns_v2 = [eval_curve_for_slice(dm_groups[d], "pass_s5_v2", w_prim)[0] for d in dm_keys]
        fns_v1 = [eval_curve_for_slice(dm_groups[d], "pass_s5", w_prim)[0] for d in dm_keys]
        fvals = [float(r["fluence_jy_ms"]) for r in sub_rows]
        fmin, fmax = min(fvals), max(fvals)
    else:
        fn_v2, fmax, fmin = eval_curve_for_slice(sub_rows, "pass_s5_v2", w_prim)
        fn_v1, _, _ = eval_curve_for_slice(sub_rows, "pass_s5", w_prim)

    pt_rows = defaultdict(list)
    for r in sub_rows:
        pt_rows[r["pointing"]].append(r)

    rng = np.random.default_rng(20261206 + idx_task)
    # Build 120 pointing-level block-bootstrap curves ONCE per slice
    boot_fns = []
    for _ in range(120):
        b_sub = []
        for st, p_list in pts_by_stratum.items():
            for dp in rng.choice(p_list, size=len(p_list), replace=True):
                b_sub.extend(pt_rows.get(dp, []))
        if is_merged:
            b_dm = defaultdict(list)
            for r in b_sub:
                b_dm[float(r["dm_inj"])].append(r)
            bfns = [eval_curve_for_slice(b_dm[d], "pass_s5_v2", w_prim)[0] for d in dm_keys]
            if all(fn is not None for fn in bfns):
                boot_fns.append(bfns)
        else:
            bfn, _, _ = eval_curve_for_slice(b_sub, "pass_s5_v2", w_prim)
            if bfn is not None:
                boot_fns.append(bfn)

    out = []
    for f0 in f_list:
        if is_merged:
            om13_list, om1b_list, omvor_list, om13_v1_list = [], [], [], []
            for fv2, fv1 in zip(fns_v2, fns_v1):
                o13, o1b, ovor = eval_omega_both(f0, fv2, B13_f, pa_f, th_f, dth_f, B1_f)
                o13_1, _, _ = eval_omega_both(f0, fv1, B13_f, pa_f)
                om13_list.append(o13); om1b_list.append(o1b); omvor_list.append(ovor); om13_v1_list.append(o13_1)
            om13_v2 = float(np.mean(om13_list))
            om1b_v2 = float(np.mean(om1b_list))
            omvor_v2 = float(np.mean(omvor_list))
            om13_v1 = float(np.mean(om13_v1_list))
        else:
            om13_v2, om1b_v2, omvor_v2 = eval_omega_both(f0, fn_v2, B13_f, pa_f, th_f, dth_f, B1_f)
            om13_v1, _, _ = eval_omega_both(f0, fn_v1, B13_f, pa_f)

        exp_v2 = (om13_v2 / ALL_SKY_DEG2) * t_day
        exp_v1 = (om13_v1 / ALL_SKY_DEG2) * t_day
        r95_v2 = POISSON_95 / exp_v2 if exp_v2 > 0 else float("inf")
        r95_v1 = POISSON_95 / exp_v1 if exp_v1 > 0 else float("inf")
        ov_factor = om13_v2 / om1b_v2 if om1b_v2 > 0 else 1.0

        boot_r95 = []
        for bobj in boot_fns:
            if is_merged:
                bom13 = float(np.mean([eval_omega_both(f0, bfn, B13_b, pa_b)[0] for bfn in bobj]))
            else:
                bom13, _, _ = eval_omega_both(f0, bobj, B13_b, pa_b)
            bexp = (bom13 / ALL_SKY_DEG2) * t_day
            if bexp > 0:
                boot_r95.append(POISSON_95 / bexp)
        ci_str = f"[{np.percentile(boot_r95, 2.5):.0f}, {np.percentile(boot_r95, 97.5):.0f}]" if len(boot_r95) >= 20 else ""
        extrap = bool(f0 > fmax + 0.5)
        sat_note = "1bit_q0_cap_50ms(~62Jyms)" if (w_str == "50" and f0 >= 95.0) else ("extrapolated" if extrap else "calibrated")

        out.append({
            "scope": label, "dm_node": dm_label, "width_ms": w_str, "morphology": morph_lbl,
            "n_pulses": len(sub_rows), "f_min_inj": round(fmin, 1), "f_max_inj": round(fmax, 1),
            "f0_jy_ms": f0, "extrapolated": int(extrap), "cal_status": sat_note,
            "omega_1beam_deg2": round(om1b_v2, 5),
            "omega_13beam_per_beam_deg2": round(om13_v2, 5),
            "omega_voronoi_per_beam_deg2": round(omvor_v2, 5),
            "overlap_corr_ratio": round(ov_factor, 4),
            "sky_exp_v2_sky_day": f"{exp_v2:.5e}",
            "r95_v2_sky_day": round(r95_v2, 1) if math.isfinite(r95_v2) else "inf",
            "r95_v2_ci95": ci_str,
            "r95_v1_sky_day": round(r95_v1, 1) if math.isfinite(r95_v1) else "inf",
        })
    return out


def main():
    t0 = time.time()
    print(f"[{time.strftime('%H:%M:%S')}] Starting fast parallel Step 3 Task 5...", flush=True)

    survey_meta = compute_survey_strata_weights()
    w_prim = survey_meta["primary"]
    t_day = survey_meta["t_obs_day"]
    t_hr = survey_meta["t_obs_hr"]
    print(f"Survey exposure: {survey_meta['n_beams']} beams = {t_hr:.2f} beam-hr ({t_day:.2f} beam-days)", flush=True)
    print(f"Strata weights (primary rc<=7, 8..38, >=39): LOW={w_prim['LOW']:.4f} MED={w_prim['MEDIUM']:.4f} HIGH={w_prim['HIGH']:.4f} | counts={w_prim['counts']}", flush=True)
    print(f"Sensitivity tertile (rc<=6, <=30): LOW={survey_meta['alt_tertile']['LOW']:.4f} MED={survey_meta['alt_tertile']['MEDIUM']:.4f} HIGH={survey_meta['alt_tertile']['HIGH']:.4f}", flush=True)

    main_rows = list(csv.DictReader(open(f"{STEP3_DIR}/injection_per_pulse_v3.tsv"), delimiter="\t"))
    bright_rows = list(csv.DictReader(open(f"{STEP3_DIR}/injection_bright_end_v3.tsv"), delimiter="\t"))
    all_gauss = [r for r in main_rows if r["morphology"] == "gaussian"] + bright_rows
    scat_rows = [r for r in main_rows if r["morphology"] == "scattered"]
    pband_rows = [r for r in main_rows if r["morphology"] == "partial_band"]

    offs = load_13beam_offsets_deg()
    B13_f, pa_f, th_f, dth_f, B1_f = build_active_grid(offs, grid_step_deg=0.010, box_half_deg=1.55)
    B13_b, pa_b, _, _, _ = build_active_grid(offs, grid_step_deg=0.040, box_half_deg=1.55)
    print(f"Pre-sliced grids: fine active={len(B13_f)} px, boot active={len(B13_b)} px", flush=True)

    G["w_prim"] = w_prim
    G["t_day"] = t_day
    G["pts_by_stratum"] = {st: sorted({r["pointing"] for r in all_gauss if r["stratum"] == st}) for st in ("LOW", "MEDIUM", "HIGH")}
    G["fine"] = (B13_f, pa_f, th_f, dth_f, B1_f)
    G["boot"] = (B13_b, pa_b)

    tasks = []
    idx_t = 0
    f_eval = [10.0, 20.0, 50.0, 100.0, 200.0, 500.0]
    for dm_v in [500.0, 1500.0, 3000.0, 5000.0, 7800.0]:
        for w_v in [50.0, 100.0, 200.0, 350.0, 500.0]:
            sub = [r for r in all_gauss if float(r["dm_inj"]) == dm_v and float(r["width_inj_ms"]) == w_v]
            tasks.append((idx_t, "INDIVIDUAL_DM", f"{dm_v:.0f}", f"{w_v:.0f}", "gaussian", sub, f_eval)); idx_t += 1

    for w_v in [50.0, 100.0, 200.0, 350.0, 500.0]:
        sub = [r for r in all_gauss if 500.0 <= float(r["dm_inj"]) <= 7800.0 and float(r["width_inj_ms"]) == w_v]
        tasks.append((idx_t, "MERGED_DM_500_7800_UNIF", "500-7800(eq0.20)", f"{w_v:.0f}", "gaussian", sub, f_eval)); idx_t += 1

    for m_lbl, m_rows in [("scattered", scat_rows), ("partial_band", pband_rows)]:
        for w_v in [50.0, 100.0, 200.0, 350.0, 500.0]:
            sub = [r for r in m_rows if float(r["width_inj_ms"]) == w_v]
            tasks.append((idx_t, "MORPH_DM_500_5000", "500-5000(eq0.25)", f"{w_v:.0f}", m_lbl, sub, [20.0, 50.0, 100.0])); idx_t += 1

    with Pool(12) as pool:
        res_lists = pool.map(worker_task, tasks)
    all_ul_rows = [r for sub in res_lists for r in sub]

    out_ul = os.path.join(STEP3_DIR, "rate_upper_limits_v3.tsv")
    with open(out_ul, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(all_ul_rows[0].keys()), delimiter="\t")
        w.writeheader(); w.writerows(all_ul_rows)

    with open(os.path.join(STEP3_DIR, "survey_exposure_weights.json"), "w") as f:
        json.dump(survey_meta, f, indent=2)

    print(f"\n[{time.strftime('%H:%M:%S')}] === Step 3 Task 5 COMPLETE in {time.time()-t0:.1f}s ({len(all_ul_rows)} rows) ===")
    print("\n--- Merged DM 500-7800 (Uniform 0.20/DM, Gaussian, Survey-Weighted, 13-Beam Overlap Corrected) ---")
    for r in all_ul_rows:
        if r["scope"] == "MERGED_DM_500_7800_UNIF" and r["f0_jy_ms"] in (20.0, 50.0, 100.0, 200.0, 500.0):
            print(f"  W={r['width_ms']:3s}ms F0={r['f0_jy_ms']:5.1f} [{r['cal_status']:25s}] | Om1b={r['omega_1beam_deg2']:.4f} Om13/13={r['omega_13beam_per_beam_deg2']:.4f} (ov={r['overlap_corr_ratio']:.3f}) | R95_v2={r['r95_v2_sky_day']:6.1f} {r['r95_v2_ci95']:14s} (v1={r['r95_v1_sky_day']:6.1f})")

    print("\n--- Individual DM nodes @ F0=50 Jy ms (Gaussian, v2) ---")
    for r in all_ul_rows:
        if r["scope"] == "INDIVIDUAL_DM" and r["f0_jy_ms"] == 50.0 and r["width_ms"] in ("50", "200", "500"):
            print(f"  DM={r['dm_node']:4s} W={r['width_ms']:3s}ms | Fmax={r['f_max_inj']:5.1f} [{r['cal_status']:12s}] | R95_v2={r['r95_v2_sky_day']:6.1f} {r['r95_v2_ci95']}")


if __name__ == "__main__":
    main()
