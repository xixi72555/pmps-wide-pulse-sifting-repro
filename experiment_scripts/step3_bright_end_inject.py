#!/usr/bin/env python3
"""Step 3 Task 4A: Bright-End Injection Supplement (40-100 Jy ms, with 1-bit q0 <= 0.95 guard).
Covers 15 stratified backgrounds x 5 widths (50..500 ms) x 5 DM nodes (500..7800) x 3 bright fluences = 1,125 pulses.
Evaluated end-to-end through TX -> S1 -> S2 -> S3 -> S3b -> S4 (v1 & v2) -> S5 (v1 & v2),
plus Legacy Old Baseline. Cleans up all temporary .fil files immediately after evaluation.
"""
import csv, glob, json, math, os, shutil, sys, time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from multiprocessing import Pool
import numpy as np

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if _SCRIPT_DIR not in sys.path:
    sys.path.insert(0, _SCRIPT_DIR)
import repro_config as cfg
import pipeline
import run_step2_calibration as rs2
import step3_repro_v2 as s3r
from verify_all_ffa_matches import OUT_DIR, BASE, parse_fil_hdr

CAL_DIR = cfg.get_cal_dir()
STEP3_DIR = cfg.get_step3_dir()
BRIGHT_DIR = os.path.join(STEP3_DIR, "bright_end")


def build_bright_schedule(bg_rows):
    """Build 45 sim .fil jobs (15 backgrounds x 3 bright fluence tiers), 25 pulses per file (5W x 5DM) = 1,125 pulses."""
    # Exact target fluences per width (Jy ms):
    # W=50 ms saturates 1-bit q0 -> 0.95 around ~70 Jy ms, so test F={35, 50, 62} Jy ms and flag F=100 as 1-bit clipped!
    # W>=100 ms tests F={40, 65, 100} Jy ms directly with q0 < 0.72!
    f_tiers = {
        50.0:  [35.0, 50.0, 62.0],
        100.0: [40.0, 65.0, 100.0],
        200.0: [40.0, 65.0, 100.0],
        350.0: [40.0, 65.0, 100.0],
        500.0: [40.0, 65.0, 100.0],
    }
    widths = [50.0, 100.0, 200.0, 350.0, 500.0]
    dms = [500.0, 1500.0, 3000.0, 5000.0, 7800.0]

    # Measure background p0 & ngood once per background so F_target converts cleanly to snr_inj
    bg_cal = {}
    for bg in bg_rows:
        fn = bg["file"]
        fil_p = cfg.resolve_fil_path(fn)
        hdr, nsamp, p0, good = rs2.get_bg_stats_fast(fil_p)
        sens_ch = np.where(good, (1.0 - p0) / np.maximum(p0, 1e-6), 0.0)
        bg_cal[fn] = (fil_p, good, sens_ch, int(good.sum()))

    rng = np.random.default_rng(20261205)
    sim_jobs = []
    pid = 10001
    for bi, bg in enumerate(bg_rows):
        fn = bg["file"]; pt = bg["pointing"]; fil_p, good, sens_ch, ngood = bg_cal[fn]
        for ti in range(3):
            sim_name = f"br_{bi:02d}_t{ti}"
            # 25 pulses spaced cleanly by ~76 s across 60..1920 s
            times = 65.0 + np.arange(25) * 76.0 + rng.uniform(-6.0, 6.0, size=25)
            # Randomize (W, DM) assignment order per file
            pairs = [(w, dm) for w in widths for dm in dms]
            rng.shuffle(pairs)
            plist = []
            for k, (w, dm) in enumerate(pairs):
                f_tgt = f_tiers[w][ti]
                # Compute exact SNR_inj that gives F_bandavg = f_tgt on this background
                _, g_2d, a_c, _ = rs2.build_pulse_template("gaussian", w, good, pid)
                g2_sum_c = np.sum(g_2d ** 2, axis=0)
                g1_sum_c = np.sum(g_2d, axis=0)
                w_mf_sum_s = float(np.sum(a_c * g2_sum_c) * rs2.TSAMP)
                n_active = int(np.sum(a_c > 0))
                w_eff_mean_s = float(np.sum(a_c * g1_sum_c) * rs2.TSAMP / max(n_active, 1))
                # F_bandavg = snr_inj * (BETA*SEFD/sqrt(NPOL*BW*w_mf_sum_s)) * (w_eff_mean_s*1000) * (n_active/ngood)
                jyms_per_snr = (rs2.BETA_1BIT * rs2.SEFD_JY) / math.sqrt(rs2.NPOL * rs2.CHAN_BW_HZ * max(w_mf_sum_s, 1e-12)) * (w_eff_mean_s * 1000.0) * (n_active / max(ngood, 1))
                snr_inj = f_tgt / jyms_per_snr
                I2 = float(np.sum(sens_ch * g2_sum_c))
                q0_est = snr_inj / math.sqrt(max(I2, 1e-12))
                if q0_est > 0.94:
                    snr_inj = 0.94 * math.sqrt(max(I2, 1e-12))
                plist.append({
                    "pid": pid, "suite": "bright_end", "morphology": "gaussian",
                    "stratum": bg["stratum"], "pointing": pt,
                    "t_arr_s": round(float(times[k]), 2), "straddles_20s": 0,
                    "dm_inj": dm, "width_inj_ms": w,
                    "snr_inj": round(float(snr_inj), 2),
                    "f_target_jy_ms": f_tgt, "adj_gain": 1.0,
                })
                pid += 1
            sim_jobs.append((sim_name, fn, fil_p, plist, 8000 + bi * 10 + ti))
    return sim_jobs


def run_bright_eval_worker(arg):
    sim_name, bg_file, plist, sib_events_cache, atnf_list, coords = arg
    # Run exact Stages 1-4 (v1) via rs2.eval_sim_file_pipeline AND Stage 4-v2 bidirectional!
    _, pulse_rows, replot_v1_items, _ = rs2.eval_sim_file_pipeline(
        (BRIGHT_DIR, sim_name, plist, sib_events_cache, atnf_list, coords, {}, False)
    )
    fil_path = os.path.join(BRIGHT_DIR, f"{sim_name}.fil")
    tstart = plist[0]["tstart"]
    _, events = rs2.cluster_cands_for_sim(BRIGHT_DIR, sim_name)

    used_ev = set()
    matched_ev = {}
    for p in plist:
        t_inj = p["t_arr_s"]; tol_s = max(1.5, 2.0 * p["width_inj_ms"] / 1000.0)
        cand_idxs = [i for i, ev in enumerate(events) if i not in used_ev and abs((ev["mjd"] - tstart) * 86400.0 - t_inj) <= tol_s]
        ge15 = [i for i in cand_idxs if events[i]["dm"] >= 15.0]
        pool_i = ge15 if ge15 else cand_idxs
        if not pool_i:
            continue
        best_i = max(pool_i, key=lambda idx: (abs(events[idx]["dm"] - p["dm_inj"]) <= max(100.0, 0.5 * p["dm_inj"]), events[idx]["snr"]))
        used_ev.add(best_i)
        matched_ev[p["pid"]] = events[best_i]

    replot_v2_items = []
    for pr in pulse_rows:
        pid = pr["pid"]
        ev = matched_ev.get(pid)
        if pr["pass_s3b"] == 1 and ev is not None:
            s4v2_ok, s4v2_note, mz_dm, mz_dm0 = s3r.stage4_v2_single_pulse_veto(
                fil_path, bg_file, tstart, ev["mjd"], pr["s2_best_dm"], pr["s2_sbest"], pr["det_w_ms"], atnf_list, coords
            )
            pr["pass_s4_v2"] = int(s4v2_ok)
            pr["s4_v2_note"] = s4v2_note
            if s4v2_ok:
                replot_v2_items.append((pid, ev["raw_line"], pr["t_arr_s"], pr["width_inj_ms"]))
        else:
            pr["pass_s4_v2"] = 0
            pr["s4_v2_note"] = pr["drop_reason"]

    return sim_name, pulse_rows, replot_v2_items


def _w50_worker(arg):
    pid_i, fp, ta, dm_u, wtx = arg
    return pid_i, s3r.measure_profile_w50_ms(fp, ta, dm_u, wtx)


def main():
    t0 = time.time()
    os.makedirs(BRIGHT_DIR, exist_ok=True)
    print(f"[{time.strftime('%H:%M:%S')}] Starting Step 3 Task 4A: Bright-End Injection Supplement...", flush=True)
    bg_rows = list(csv.DictReader(open(os.path.join(cfg.MANIFESTS_DIR, "stratified_15_backgrounds.tsv")), delimiter="\t"))
    sib_events_cache = json.load(open(f"{CAL_DIR}/bg15_sibling_events.json"))
    atnf_list = rs2.load_atnf_list()
    coords = cfg.load_beam_coords()

    sim_jobs = build_bright_schedule(bg_rows)
    total_p = sum(len(j[3]) for j in sim_jobs)
    print(f"[{time.strftime('%H:%M:%S')}] Injecting {total_p} bright pulses across {len(sim_jobs)} .fil files...", flush=True)

    inj_tasks = [(BRIGHT_DIR, j[0], j[1], j[2], j[3], j[4]) for j in sim_jobs]
    with Pool(8) as pool:
        inj_res = pool.map(rs2.inject_one_fil, inj_tasks, chunksize=1)
    all_inj = [x for sub in inj_res for x in sub]
    by_sim = defaultdict(list)
    for x in all_inj:
        by_sim[x["sim_file"]].append(x)

    # Check q0 ceiling cleanly
    max_q0 = max(x["q0"] for x in all_inj)
    print(f"  Injected {len(all_inj)} pulses, max q0={max_q0:.4f}", flush=True)

    # Run TransientX in Docker across 45 files
    tx_tasks = [(BRIGHT_DIR, j[0]) for j in sim_jobs]
    print(f"[{time.strftime('%H:%M:%S')}] Running TransientX in Docker ({len(tx_tasks)} files, 8 workers)...", flush=True)
    with ThreadPoolExecutor(max_workers=8) as ex:
        futs = [ex.submit(rs2.run_tx_docker, t) for t in tx_tasks]
        for i, fut in enumerate(as_completed(futs), 1):
            sn, rc, dt = fut.result()
            if i % 9 == 0 or i == len(tx_tasks) or rc != 0:
                print(f"  TX [{i}/{len(tx_tasks)}] {sn} rc={rc} ({dt}s)", flush=True)

    # Evaluate Stages 1->4 (v1 & v2)
    eval_args = [(j[0], j[1], by_sim[j[0]], sib_events_cache, atnf_list, coords) for j in sim_jobs]
    with Pool(12) as pool:
        outs = pool.map(run_bright_eval_worker, eval_args)

    all_rows = []
    replot_tasks = []
    for sim_name, pr_list, rep_items in outs:
        all_rows.extend(pr_list)
        if rep_items:
            replot_tasks.append((BRIGHT_DIR, sim_name, rep_items))

    print(f"[{time.strftime('%H:%M:%S')}] Running Stage 5 replot_fil on {len(replot_tasks)} files ({sum(len(t[2]) for t in replot_tasks)} S4-v2 pulses)...", flush=True)
    replot_map = {}
    with ThreadPoolExecutor(max_workers=6) as ex:
        for sim_name, by_pid in ex.map(rs2.run_replot_for_sim, replot_tasks):
            replot_map.update(by_pid)

    # Measure W50_meas on all S4-v2 survivors
    w50_tasks = []
    for r in all_rows:
        if r["pass_s4_v2"] == 1:
            dm_r, w_r, snr_r = replot_map.get(r["pid"], (-1.0, -1.0, -1.0))
            dm_u = dm_r if dm_r >= 20.0 else r["s2_best_dm"]
            w50_tasks.append((r["pid"], os.path.join(BRIGHT_DIR, f"{r['sim_file']}.fil"), r["t_arr_s"], dm_u, r["det_w_ms"]))
    with Pool(12) as pool:
        w50_res = dict(pool.map(_w50_worker, w50_tasks, chunksize=8))

    # Delete ALL temporary .fil / rep_* / s4_* / .cands in BRIGHT_DIR!
    for p in glob.glob(os.path.join(BRIGHT_DIR, "*.fil")) + glob.glob(os.path.join(BRIGHT_DIR, "*.cands")):
        try: os.remove(p)
        except OSError: pass
    for p in glob.glob(os.path.join(BRIGHT_DIR, "rep_*")):
        shutil.rmtree(p, ignore_errors=True)
    print(f"[{time.strftime('%H:%M:%S')}] Cleaned up temporary .fil and replot dirs in {BRIGHT_DIR}.", flush=True)

    # Populate final v1 and v2 Stage 5 flags
    for r in all_rows:
        dm_r, w_r, snr_r = replot_map.get(r["pid"], (-1.0, -1.0, -1.0))
        w50_m, w10_m, psnr_m = w50_res.get(r["pid"], (-1.0, -1.0, -1.0))
        r["s5_replot_dm"] = round(dm_r, 1); r["s5_replot_w_ms"] = round(w_r, 1); r["s5_replot_snr"] = round(snr_r, 1)
        r["s5_v2_w50_meas_ms"] = w50_m; r["s5_v2_w10_meas_ms"] = w10_m
        r["pass_s5"] = int(r["pass_s4"] == 1 and (50.0 <= w_r <= 600.0) and (dm_r >= 20.0) and (snr_r >= 6.5))
        r["pass_s5_v2"] = int(r["pass_s4_v2"] == 1 and (dm_r >= 20.0) and (snr_r >= 6.5) and (20.0 <= w50_m <= 600.0))

    all_rows.sort(key=lambda x: x["pid"])
    out_tsv = os.path.join(STEP3_DIR, "injection_bright_end_v3.tsv")
    cols = list(all_rows[0].keys())
    with open(out_tsv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols, delimiter="\t")
        w.writeheader()
        w.writerows(all_rows)

    print(f"\n[{time.strftime('%H:%M:%S')}] === Bright-End Supplement COMPLETE in {time.time()-t0:.1f}s ({len(all_rows)} pulses) ===")
    for w_val in [50.0, 100.0, 200.0, 350.0, 500.0]:
        sub = [r for r in all_rows if r["width_inj_ms"] == w_val]
        print(f"  W={w_val:5.1f}ms: n={len(sub):3d} F=[{min(r['fluence_jy_ms'] for r in sub):.1f}, {max(r['fluence_jy_ms'] for r in sub):.1f}] max_q0={max(r['q0'] for r in sub):.3f} | TX={sum(r['pass_tx'] for r in sub)} S3b={sum(r['pass_s3b'] for r in sub)} S5_v1={sum(r['pass_s5'] for r in sub)} ({100*sum(r['pass_s5'] for r in sub)/len(sub):.1f}%) S5_v2={sum(r['pass_s5_v2'] for r in sub)} ({100*sum(r['pass_s5_v2'] for r in sub)/len(sub):.1f}%)")


if __name__ == "__main__":
    main()
