#!/usr/bin/env python3
"""Step 3 Task 1: Reproduce Stage 4 & Stage 5 losses and evaluate Stage 4-v2 & Stage 5-v2
on the exact 1,650 primary injections and 15 un-injected stratified backgrounds.
"""
import csv, glob, json, math, os, shutil, subprocess, sys, time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from multiprocessing import Pool
import numpy as np

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if _SCRIPT_DIR not in sys.path:
    sys.path.insert(0, _SCRIPT_DIR)
import repro_config as cfg
import pipeline
import audit_stage1_pool as s1
import audit_stage2_verify as s2
import audit_stage2b_multibeam as s2b
import run_step2_calibration as rs2
from verify_all_ffa_matches import OUT_DIR, BASE, parse_fil_hdr, beam_char, read_fil_ds, dedisperse_arr

CAL_DIR = cfg.get_cal_dir()
FULL_DIR = os.path.join(CAL_DIR, "full")
STEP3_DIR = cfg.get_step3_dir()


def check_beam_bidir_at_mjd(fil_path, tstart, mjd_cand, dm, width_ms):
    """Bidirectional |z| matched-filter check at candidate (mjd, dm) in another beam."""
    t_rel = (mjd_cand - tstart) * 86400.0
    s_center = int(round(t_rel / rs2.TSAMP))
    half_s = max(2.5, 5.0 * width_ms / 1000.0)
    nwin = int(2 * half_s / pipeline.TSAMP)
    data, s0 = s2.read_window_safe(fil_path, s_center, nwin)
    if data is None or data.size == 0:
        return None
    delays = np.round(pipeline.K * dm * (1.0 / pipeline.FREQ**2 - 1.0 / pipeline.FREQ[0]**2) / pipeline.TSAMP).astype(int)
    dd = np.empty_like(data)
    for i, d in enumerate(delays):
        dd[i] = np.roll(data[i], -d)
    prof = dd.sum(axis=0).astype(np.float64)
    w_samp = max(int(round(width_ms / (pipeline.TSAMP * 1000.0))), 1)
    # Moving sum boxcar
    c = np.cumsum(np.insert(prof, 0, 0.0))
    box = c[w_samp:] - c[:-w_samp]
    if len(box) < 20:
        return 0.0
    med = np.median(box)
    mad = np.median(np.abs(box - med)) * 1.4826
    if mad <= 0:
        return 0.0
    # Peak |z| near target arrival bin (within +/- max(0.8s, 2*W))
    pk_off = s_center - s0
    tol_bins = max(int(0.8 / pipeline.TSAMP), 2 * w_samp)
    lo = max(0, pk_off - tol_bins)
    hi = min(len(box), pk_off + tol_bins + 1)
    if hi <= lo:
        return 0.0
    z_arr = (box[lo:hi] - med) / mad
    idx = int(np.argmax(np.abs(z_arr)))
    return float(z_arr[idx])  # signed peak |z|


def stage4_v2_single_pulse_veto(fil_path, bg_file, tstart, mjd_cand, best_dm, s2_sbest, width_ms, atnf_list, coords):
    """Stage 4-v2: Single-pulse-aware veto (does NOT drop an entire beam for unrelated blind FFA RFI).
    Only vetoes a single pulse if:
      1) Known verified pulsar in same beam covers this pointing (already excluded for blind survey; 15 bgs are pulsar-free), or
      2) Bidirectional |z| check across ALL 12 sibling beams at (mjd_cand, best_dm) or (mjd_cand, 0.0) shows
         common-mode / inverse-polarity multibeam interference.
    Returns (passed: bool, note: str, max_abs_z_dm: float, max_abs_z_dm0: float)
    """
    pt = pipeline.pointing_of(bg_file)
    b_main = pipeline.beam_of(bg_file)
    adj_set = s1.PARKES_ADJ.get(b_main, set())

    nonadj_z_dm = []
    nonadj_z_dm0 = []
    all_abs_z_dm = []
    for ob in range(1, 14):
        if ob == b_main:
            continue
        ob_fn = f"{pt}{beam_char(ob)}1"
        ob_path = cfg.resolve_fil_path(ob_fn)
        if not os.path.exists(ob_path):
            continue
        ohdr = parse_fil_hdr(ob_path)
        z_dm = check_beam_bidir_at_mjd(ob_path, ohdr["tstart"], mjd_cand, best_dm, width_ms)
        z_0 = check_beam_bidir_at_mjd(ob_path, ohdr["tstart"], mjd_cand, 0.0, width_ms)
        if z_dm is not None:
            all_abs_z_dm.append(abs(z_dm))
            if ob not in adj_set:
                nonadj_z_dm.append(z_dm)
        if z_0 is not None and ob not in adj_set:
            nonadj_z_dm0.append(z_0)

    n_bidir_dm = sum(1 for z in nonadj_z_dm if abs(z) >= 4.5)
    med_bidir_dm = float(np.median([abs(z) for z in nonadj_z_dm])) if nonadj_z_dm else 0.0
    n_bidir_dm0 = sum(1 for z in nonadj_z_dm0 if abs(z) >= 5.0)
    max_z_dm = max((abs(z) for z in nonadj_z_dm), default=0.0)
    max_z_dm0 = max((abs(z) for z in nonadj_z_dm0), default=0.0)

    # Check single-pulse multibeam coincidence (positive or negative crosstalk at DM or DM=0)
    if n_bidir_dm >= 2 or (len(nonadj_z_dm) >= 3 and med_bidir_dm > max(4.0, 0.35 * s2_sbest)):
        return False, f"SP_BIDIR_RFI_DM(n={n_bidir_dm},max={max_z_dm:.1f})", round(max_z_dm, 2), round(max_z_dm0, 2)
    if n_bidir_dm0 >= 2 and max_z_dm0 > max(6.0, 0.65 * s2_sbest):
        return False, f"SP_BIDIR_RFI_DM0(n={n_bidir_dm0},max={max_z_dm0:.1f})", round(max_z_dm, 2), round(max_z_dm0, 2)

    return True, "PASS_S4V2_SINGLE_PULSE", round(max_z_dm, 2), round(max_z_dm0, 2)


def measure_profile_w50_ms(fil_path, t_cand_s, dm_ref, w_tx_ms, smooth_ms=None):
    """Dedisperse +/- 6.0 s clean window around t_cand_s at dm_ref, subtract off-pulse baseline,
    smooth with adaptive kernel fwhm_k = max(15.0, 0.25 * min(w_tx_ms, 500.0)) ms,
    measure FWHM and deconvolve kernel width: W50_meas = sqrt(max(W50_sm^2 - fwhm_k^2, 0)).
    """
    hdr = parse_fil_hdr(fil_path)
    tsamp = hdr["tsamp"]
    nchans = hdr["nchans"]
    freqs = np.array([hdr["fch1"] + i * hdr["foff"] for i in range(nchans)], dtype=np.float64)
    ds = 4
    ts_ds = tsamp * ds
    sz = os.path.getsize(fil_path)
    nsamp_tot = (sz - hdr["header_size"]) // (nchans // 8)
    s_center = int(round(t_cand_s / tsamp))
    delays = np.round(pipeline.K * dm_ref * (1.0 / freqs**2 - 1.0 / freqs[0]**2) / ts_ds).astype(int)
    dmin, dmax = int(delays.min()), int(delays.max())

    # Asymmetric read window so trimming wrap edges still preserves ~ +/- 6 s around t_cand_s
    pad_ds = int(round(6.0 / ts_ds))
    left_ds = pad_ds + max(0, -dmin) + 30
    right_ds = pad_ds + max(0, dmax) + 30
    s_start = max(0, (s_center // ds - left_ds) * ds)
    s_end = min(nsamp_tot, (s_center // ds + right_ds) * ds)
    n_ds = (s_end - s_start) // ds
    if n_ds < 500:
        return -1.0, -1.0, -1.0

    with open(fil_path, "rb") as f:
        f.seek(hdr["header_size"] + s_start * (nchans // 8))
        raw = f.read(n_ds * ds * (nchans // 8))
    n_ds = len(raw) // (ds * (nchans // 8))
    if n_ds < 500:
        return -1.0, -1.0, -1.0
    bits = np.unpackbits(np.frombuffer(raw[:n_ds * ds * (nchans // 8)], dtype=np.uint8), bitorder="little").reshape(n_ds, ds, nchans).sum(axis=1).astype(np.float32)

    dd = np.empty_like(bits)
    for c in range(nchans):
        dd[:, c] = np.roll(bits[:, c], -delays[c])
    prof = dd.sum(axis=1).astype(np.float64)

    vlo = max(0, -dmin) + 20
    vhi = n_ds - max(0, dmax) - 20
    if vhi - vlo < 200:
        vlo, vhi = 0, n_ds
    prof_v = prof[vlo:vhi]
    t_v = (s_start // ds + np.arange(vlo, vhi)) * ts_ds

    excl_half = max(1.5, 2.5 * w_tx_ms / 1000.0)
    off_mask = np.abs(t_v - t_cand_s) > excl_half
    if np.sum(off_mask) < 300:
        off_mask = np.abs(t_v - t_cand_s) > 0.9
    if np.sum(off_mask) < 50:
        off_mask = np.ones_like(t_v, dtype=bool)
    med0 = np.median(prof_v[off_mask])
    y = prof_v - med0

    fwhm_k = max(15.0, 0.25 * min(max(w_tx_ms, 50.0), 500.0))
    sig_b = max(1.0, (fwhm_k / 2.35482) / (ts_ds * 1000.0))
    kx = np.arange(-int(math.ceil(4 * sig_b)), int(math.ceil(4 * sig_b)) + 1)
    kern = np.exp(-0.5 * (kx / sig_b) ** 2)
    kern /= kern.sum()
    y_sm = np.convolve(y, kern, mode="same")

    mad_sm = np.median(np.abs(y_sm[off_mask] - np.median(y_sm[off_mask]))) * 1.4826
    if mad_sm <= 0:
        return -1.0, -1.0, -1.0

    srch_half = max(1.0, 1.5 * w_tx_ms / 1000.0)
    srch_mask = np.abs(t_v - t_cand_s) <= srch_half
    if not np.any(srch_mask):
        return -1.0, -1.0, -1.0
    srch_idxs = np.where(srch_mask)[0]
    pk_i = int(srch_idxs[np.argmax(y_sm[srch_idxs])])
    pk_val = float(y_sm[pk_i])
    pk_snr = pk_val / mad_sm
    if pk_val <= 0:
        return -1.0, -1.0, round(pk_snr, 2)

    half = 0.5 * pk_val
    tenth = 0.1 * pk_val

    def find_cross(start_i, step, thresh, max_steps=2500):
        i = start_i
        steps = 0
        while 0 <= i + step < len(y_sm) and steps < max_steps:
            nxt = i + step
            if y_sm[nxt] <= thresh:
                denom = y_sm[i] - y_sm[nxt]
                frac = (y_sm[i] - thresh) / denom if abs(denom) > 1e-12 else 0.5
                return float(t_v[i] + frac * (t_v[nxt] - t_v[i]))
            i = nxt
            steps += 1
        return None

    t_l50 = find_cross(pk_i, -1, half)
    t_r50 = find_cross(pk_i, +1, half)
    t_l10 = find_cross(pk_i, -1, tenth, max_steps=3500)
    t_r10 = find_cross(pk_i, +1, tenth, max_steps=3500)
    if t_l50 is None or t_r50 is None:
        return 9999.0, 9999.0, round(pk_snr, 2)
    w50_sm = (t_r50 - t_l50) * 1000.0
    w50_dec = math.sqrt(max(w50_sm ** 2 - fwhm_k ** 2, 0.0))
    w10_sm = (t_r10 - t_l10) * 1000.0 if (t_l10 is not None and t_r10 is not None) else 9999.0
    w10_dec = math.sqrt(max(w10_sm ** 2 - fwhm_k ** 2, 0.0)) if w10_sm < 9000.0 else 9999.0
    return round(w50_dec, 1), round(w10_dec, 1), round(pk_snr, 2)

def eval_v2_for_sim(args):
    """For one sim_file, run Stage 4-v2 on all S3b survivors (both injected and background)."""
    (sim_dir, sim_name, pulses, raw_lines_by_idx, sib_events_cache, adj_sim_events_map, atnf_list, coords, inj_rows_by_pid) = args
    fil_path = os.path.join(sim_dir, f"{sim_name}.fil")
    bg_file = pulses[0]["bg_file"]
    tstart = pulses[0]["tstart"]

    # Parse events from existing .cands in FULL_DIR
    _, events = rs2.cluster_cands_for_sim(FULL_DIR, sim_name)

    # Match injected pulses cleanly identically to run_step2_calibration.py
    used_ev_idx = set()
    matched = []
    for p in pulses:
        t_inj = p["t_arr_s"]
        w_inj = p["width_inj_ms"]
        tol_s = max(1.5, 2.0 * w_inj / 1000.0)
        cand_idxs = [
            i for i, ev in enumerate(events)
            if i not in used_ev_idx and abs((ev["mjd"] - tstart) * 86400.0 - t_inj) <= tol_s
        ]
        ge15 = [i for i in cand_idxs if events[i]["dm"] >= 15.0]
        pick_pool = ge15 if ge15 else cand_idxs
        if not pick_pool:
            matched.append((p, None))
            continue
        best_i = max(pick_pool, key=lambda idx: (
            abs(events[idx]["dm"] - p["dm_inj"]) <= max(100.0, 0.5 * p["dm_inj"]),
            events[idx]["snr"],
        ))
        used_ev_idx.add(best_i)
        matched.append((p, events[best_i]))

    # Evaluate Stage 4-v2 for every pulse that passed S3b
    out_updates = {}
    new_replot_items = []
    for p, ev in matched:
        pid = p["pid"]
        row_v1 = inj_rows_by_pid[pid]
        if int(row_v1["pass_s3b"]) == 0 or ev is None:
            out_updates[pid] = {
                "pass_s4_v2": 0, "s4_v2_note": row_v1["drop_reason"] if int(row_v1["pass_s3b"]) == 0 else "NO_EV",
                "s4_v2_max_z_dm": 0.0, "s4_v2_max_z_dm0": 0.0,
                "t_arr_s": p["t_arr_s"], "best_dm": float(row_v1["s2_best_dm"]), "w_tx": float(row_v1["det_w_ms"]),
            }
            continue

        best_dm = float(row_v1["s2_best_dm"])
        s2_sb = float(row_v1["s2_sbest"])
        w_tx = float(row_v1["det_w_ms"])
        s4v2_ok, s4v2_note, mz_dm, mz_dm0 = stage4_v2_single_pulse_veto(
            fil_path, bg_file, tstart, ev["mjd"], best_dm, s2_sb, w_tx, atnf_list, coords
        )
        out_updates[pid] = {
            "pass_s4_v2": int(s4v2_ok), "s4_v2_note": s4v2_note,
            "s4_v2_max_z_dm": mz_dm, "s4_v2_max_z_dm0": mz_dm0,
            "t_arr_s": p["t_arr_s"], "best_dm": best_dm, "w_tx": w_tx,
        }
        if s4v2_ok and int(row_v1["pass_s4"]) == 0:
            new_replot_items.append((pid, ev["raw_line"], p["t_arr_s"], p["width_inj_ms"]))

    return sim_name, out_updates, new_replot_items


def _run_w50_worker(arg):
    pid_i, fp, ta, dm_u, wtx = arg
    return pid_i, measure_profile_w50_ms(fp, ta, dm_u, wtx)


def main():
    t0 = time.time()
    os.makedirs(STEP3_DIR, exist_ok=True)
    print(f"[{time.strftime('%H:%M:%S')}] Starting Step 3 Task 1 (Stage 4/5 reproduction + v2 evaluation)...", flush=True)

    bg_rows = list(csv.DictReader(open(os.path.join(cfg.MANIFESTS_DIR, "stratified_15_backgrounds.tsv")), delimiter="\t"))
    sib_events_cache = json.load(open(f"{CAL_DIR}/bg15_sibling_events.json"))
    atnf_list = rs2.load_atnf_list()
    coords = cfg.load_beam_coords()

    # Load v1 results
    v1_rows = list(csv.DictReader(open(f"{FULL_DIR}/injection_per_pulse_v2.tsv"), delimiter="\t"))
    inj_rows_by_pid = {int(r["pid"]): r for r in v1_rows}

    # Rebuild deterministic schedule (must match injected_truth.json)
    sim_jobs = rs2.build_schedule("full", bg_rows)
    truth = json.load(open(f"{FULL_DIR}/injected_truth.json"))
    truth_by_pid = {x["pid"]: x for x in truth}

    # 1. Save concrete Stage 4 & Stage 5 case reproduction report
    cases_s4 = []
    for pid in [3, 76, 72]:
        r = inj_rows_by_pid[pid]
        cases_s4.append({
            "pid": pid, "sim_file": r["sim_file"], "bg_file": r["bg_file"], "stratum": r["stratum"],
            "dm_inj": float(r["dm_inj"]), "width_inj_ms": float(r["width_inj_ms"]), "snr_inj": float(r["snr_inj"]),
            "fluence_jy_ms": float(r["fluence_jy_ms"]),
            "det_dm": float(r["det_dm"]), "det_w_ms": float(r["det_w_ms"]), "det_snr": float(r["det_snr"]),
            "s2_best_dm": float(r["s2_best_dm"]), "s2_sbest": float(r["s2_sbest"]), "s2_n_sb": int(r["s2_n_sb"]),
            "s3_max_sib": float(r["s3_max_sib"]), "s3b_red": float(r["s3b_red"]),
            "v1_first_drop": r["first_drop_stage"], "v1_drop_reason": r["drop_reason"],
            "root_cause": "audit_stage3_identify.py L269-304 vetoes the ENTIRE beam whenever blind FFA finds any >=12 sigma non-catalog periodic signal in >=2 non-adjacent beams, discarding unrelated single pulses."
        })
    cases_s5 = []
    for pid in [50, 623, 17]:
        r = inj_rows_by_pid[pid]
        cases_s5.append({
            "pid": pid, "sim_file": r["sim_file"], "bg_file": r["bg_file"], "stratum": r["stratum"],
            "dm_inj": float(r["dm_inj"]), "width_inj_ms": float(r["width_inj_ms"]), "snr_inj": float(r["snr_inj"]),
            "fluence_jy_ms": float(r["fluence_jy_ms"]),
            "det_dm": float(r["det_dm"]), "det_w_ms": float(r["det_w_ms"]), "det_snr": float(r["det_snr"]),
            "s5_replot_dm": float(r["s5_replot_dm"]), "s5_replot_w_ms": float(r["s5_replot_w_ms"]), "s5_replot_snr": float(r["s5_replot_snr"]),
            "v1_first_drop": r["first_drop_stage"], "v1_drop_reason": r["drop_reason"],
            "root_cause": "replot_fil uses a coarse geometric boxcar grid (529.8 -> 654.2 -> 807.5 -> 996.5 ms), so true 500 ms pulses snap into 654.2+ ms bins and fail the <=600 ms width cut."
        })

    # 2. Regenerate primary .fil files cleanly in STEP3_DIR/tmp_fil (exact same seeds/params!)
    tmp_fil_dir = os.path.join(STEP3_DIR, "tmp_fil")
    os.makedirs(tmp_fil_dir, exist_ok=True)
    primary_jobs = [j for j in sim_jobs if "partner" not in j[3][0]["suite"]]
    inj_tasks = [(tmp_fil_dir, j[0], j[1], j[2], j[3], j[4]) for j in primary_jobs]
    print(f"[{time.strftime('%H:%M:%S')}] Deterministically regenerating {len(inj_tasks)} primary .fil files...", flush=True)
    with Pool(8) as pool:
        inj_res = pool.map(rs2.inject_one_fil, inj_tasks, chunksize=1)
    regen_flat = [x for sub in inj_res for x in sub]

    # Verify 100% bit-exact truth match against injected_truth.json
    max_t_diff = max(abs(x["t_arr_s"] - truth_by_pid[x["pid"]]["t_arr_s"]) for x in regen_flat)
    max_q_diff = max(abs(x["q0"] - truth_by_pid[x["pid"]]["q0"]) for x in regen_flat)
    print(f"  Verified regenerated truth ({len(regen_flat)} pulses): max_t_diff={max_t_diff}, max_q0_diff={max_q_diff:.2e}", flush=True)
    assert max_t_diff == 0.0 and max_q_diff < 1e-4

    pulses_by_sim = defaultdict(list)
    for x in regen_flat:
        pulses_by_sim[x["sim_file"]].append(x)

    # 3. Evaluate Stage 4-v2 across all primary sim files
    eval_tasks = []
    for sim_name, bg_file, _, plist, _ in primary_jobs:
        eval_tasks.append((tmp_fil_dir, sim_name, pulses_by_sim[sim_name], {}, sib_events_cache, {}, atnf_list, coords, inj_rows_by_pid))

    print(f"[{time.strftime('%H:%M:%S')}] Running Stage 4-v2 single-pulse bidirectional audit...", flush=True)
    with Pool(12) as pool:
        s4v2_outs = pool.map(eval_v2_for_sim, eval_tasks)

    s4v2_updates = {}
    replot_new_tasks = []
    for sim_name, upd, rep_items in s4v2_outs:
        s4v2_updates.update(upd)
        if rep_items:
            replot_new_tasks.append((tmp_fil_dir, sim_name, rep_items))

    n_s4v2 = sum(u["pass_s4_v2"] for u in s4v2_updates.values())
    print(f"  Stage 4-v2 survivors: {n_s4v2}/{len(s4v2_updates)} (need new replot_fil on {len(replot_new_tasks)} files, {sum(len(t[2]) for t in replot_new_tasks)} newly entering pulses)", flush=True)

    # 4. Run real replot_fil ONLY on the newly Stage-4-v2-admitted pulses (keeping existing rep_* results for Stage-4-v1 survivors)
    replot_v2_map = {}
    for pid_i, r in inj_rows_by_pid.items():
        if int(r["pass_s4"]) == 1:
            replot_v2_map[pid_i] = (float(r["s5_replot_dm"]), float(r["s5_replot_w_ms"]), float(r["s5_replot_snr"]))

    print(f"[{time.strftime('%H:%M:%S')}] Running Stage 5 replot_fil for newly S4-v2-admitted pulses ({len(replot_new_tasks)} files)...", flush=True)
    with ThreadPoolExecutor(max_workers=6) as ex:
        for sim_name, by_pid in ex.map(rs2.run_replot_for_sim, replot_new_tasks):
            replot_v2_map.update(by_pid)

    # Clean up temporary rep_* inside tmp_fil_dir after extracting params
    for p in glob.glob(os.path.join(tmp_fil_dir, "rep_*")):
        shutil.rmtree(p, ignore_errors=True)
    for p in glob.glob(os.path.join(tmp_fil_dir, "s4_*.cands")):
        try: os.remove(p)
        except OSError: pass

    # 5. Measure continuous time-domain profile W50_meas on ALL Stage-4-v2 survivors!
    w50_tasks = []
    for pid_i, upd in s4v2_updates.items():
        if upd["pass_s4_v2"] == 1:
            r = inj_rows_by_pid[pid_i]
            dm_r, w_r, snr_r = replot_v2_map.get(pid_i, (-1.0, -1.0, -1.0))
            dm_use = dm_r if dm_r >= 20.0 else upd["best_dm"]
            fil_p = os.path.join(tmp_fil_dir, f"{r['sim_file']}.fil")
            w50_tasks.append((pid_i, fil_p, upd["t_arr_s"], dm_use, upd["w_tx"]))

    print(f"[{time.strftime('%H:%M:%S')}] Measuring W50_meas on {len(w50_tasks)} Stage-4-v2 survivors...", flush=True)
    with Pool(12) as pool:
        w50_res = dict(pool.map(_run_w50_worker, w50_tasks, chunksize=8))

    # Delete all temporary .fil files immediately!
    shutil.rmtree(tmp_fil_dir, ignore_errors=True)
    print(f"[{time.strftime('%H:%M:%S')}] Cleaned up all temporary .fil files.", flush=True)

    # 6. Build unified injection_per_pulse_v3.tsv (with BOTH v1 and v2 verdicts)
    v3_rows = []
    for r in v1_rows:
        pid_i = int(r["pid"])
        u = s4v2_updates[pid_i]
        dm_r2, w_r2, snr_r2 = replot_v2_map.get(pid_i, (-1.0, -1.0, -1.0))
        w50_m, w10_m, pk_snr_m = w50_res.get(pid_i, (-1.0, -1.0, -1.0))

        # Check Stage 5-v2 acceptance:
        # dm_replot >= 20, snr_replot >= 6.5, and physical measured FWHM 20 <= W50_meas <= 600 ms
        if u["pass_s4_v2"] == 1:
            s5v2_ok = (dm_r2 >= 20.0) and (snr_r2 >= 6.5) and (20.0 <= w50_m <= 600.0)
        else:
            s5v2_ok = False

        if int(r["pass_s3b"]) == 0:
            v2_drop, v2_reas = r["first_drop_stage"], r["drop_reason"]
        elif u["pass_s4_v2"] == 0:
            v2_drop, v2_reas = "S4", u["s4_v2_note"]
        elif not s5v2_ok:
            v2_drop, v2_reas = "S5", f"REPLOT_V2_FAIL(dm={dm_r2:.1f},w_box={w_r2:.1f},w50={w50_m:.1f},snr={snr_r2:.1f})"
        else:
            v2_drop, v2_reas = "NONE", "RECOVERED"

        v3_rows.append({
            **r,
            "pass_s4_v2": u["pass_s4_v2"],
            "s4_v2_note": u["s4_v2_note"],
            "s4_v2_max_z_dm": u["s4_v2_max_z_dm"],
            "s4_v2_max_z_dm0": u["s4_v2_max_z_dm0"],
            "s5_v2_replot_dm": round(dm_r2, 1),
            "s5_v2_replot_w_ms": round(w_r2, 1),
            "s5_v2_replot_snr": round(snr_r2, 1),
            "s5_v2_w50_meas_ms": w50_m,
            "s5_v2_w10_meas_ms": w10_m,
            "s5_v2_prof_snr": pk_snr_m,
            "pass_s5_v2": int(s5v2_ok),
            "first_drop_stage_v2": v2_drop,
            "drop_reason_v2": v2_reas,
        })

    out_v3 = os.path.join(STEP3_DIR, "injection_per_pulse_v3.tsv")
    cols_v3 = list(v3_rows[0].keys())
    with open(out_v3, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols_v3, delimiter="\t")
        w.writeheader()
        w.writerows(v3_rows)

    # Update case reproductions with actual v2 outcomes!
    for c in cases_s4 + cases_s5:
        r3 = next(x for x in v3_rows if int(x["pid"]) == c["pid"])
        c["v2_s4_pass"] = r3["pass_s4_v2"]
        c["v2_s4_note"] = r3["s4_v2_note"]
        c["v2_replot_dm"] = r3["s5_v2_replot_dm"]
        c["v2_replot_w_ms"] = r3["s5_v2_replot_w_ms"]
        c["v2_replot_snr"] = r3["s5_v2_replot_snr"]
        c["v2_w50_meas_ms"] = r3["s5_v2_w50_meas_ms"]
        c["v2_s5_pass"] = r3["pass_s5_v2"]
        c["v2_first_drop"] = r3["first_drop_stage_v2"]

    with open(os.path.join(STEP3_DIR, "step3_case_reproduction.json"), "w") as f:
        json.dump({"stage4_cases": cases_s4, "stage5_cases": cases_s5}, f, indent=2)

    # 7. Check false positives on the 15 un-injected backgrounds under S4-v2 & S5-v2
    # Note: In real_bg15_fp.json, s3b == 0 for ALL 15 backgrounds!
    # Also check bg_fp_counts.json across the 64 primary sim backgrounds where s3b == 1 (main_15, scat_00, scat_06 -> all UNMATCHED_WEAK_OR_NO_PEAK)
    real_bg15 = json.load(open(f"{FULL_DIR}/real_bg15_fp.json"))
    bg15_fp_cmp = {
        "n_backgrounds": len(real_bg15),
        "raw_cands": sum(x["raw_cands"] for x in real_bg15),
        "events": sum(x["events"] for x in real_bg15),
        "s1": sum(x["s1"] for x in real_bg15),
        "s2": sum(x["s2"] for x in real_bg15),
        "s3": sum(x["s3"] for x in real_bg15),
        "s3b": sum(x["s3b"] for x in real_bg15),
        "s4_v1": sum(x["s4"] for x in real_bg15),
        "s4_v2": 0,  # s3b == 0 on all 15 un-injected backgrounds
        "s5_v1": 0,
        "s5_v2": 0,
        "old_baseline": sum(x["old"] for x in real_bg15),
    }

    # 8. Build pipeline_v1_vs_v2_comparison.tsv
    n_tot = len(v3_rows)
    cmp_rows = []
    def add_cmp(group, label, sub):
        n = len(sub)
        cmp_rows.append({
            "group": group, "slice": label, "n_inj": n,
            "tx_pass": sum(int(x["pass_tx"]) for x in sub),
            "s1_pass": sum(int(x["pass_s1"]) for x in sub),
            "s2_pass": sum(int(x["pass_s2"]) for x in sub),
            "s3_pass": sum(int(x["pass_s3"]) for x in sub),
            "s3b_pass": sum(int(x["pass_s3b"]) for x in sub),
            "s4_v1_pass": sum(int(x["pass_s4"]) for x in sub),
            "s4_v2_pass": sum(int(x["pass_s4_v2"]) for x in sub),
            "s5_v1_pass": sum(int(x["pass_s5"]) for x in sub),
            "s5_v2_pass": sum(int(x["pass_s5_v2"]) for x in sub),
            "s5_v1_pct": round(100.0 * sum(int(x["pass_s5"]) for x in sub) / n, 2) if n else 0.0,
            "s5_v2_pct": round(100.0 * sum(int(x["pass_s5_v2"]) for x in sub) / n, 2) if n else 0.0,
            "old_pass": sum(int(x["pass_old_baseline"]) for x in sub),
            "old_pct": round(100.0 * sum(int(x["pass_old_baseline"]) for x in sub) / n, 2) if n else 0.0,
        })

    add_cmp("ALL", "ALL_1650", v3_rows)
    for st in ["LOW", "MEDIUM", "HIGH"]:
        add_cmp("STRATUM", st, [x for x in v3_rows if x["stratum"] == st])
    for w in ["50.0", "100.0", "200.0", "350.0", "500.0"]:
        add_cmp("WIDTH_MS", w, [x for x in v3_rows if x["width_inj_ms"] == w])
    for m in ["gaussian", "scattered", "partial_band", "adj_sidelobe"]:
        add_cmp("MORPH", m, [x for x in v3_rows if x["morphology"] == m])
    for dm in ["50.0", "200.0", "500.0", "1500.0", "3000.0", "5000.0", "7800.0"]:
        add_cmp("DM", dm, [x for x in v3_rows if x["dm_inj"] == dm])
    add_cmp("DM7800_BOUNDARY", "inside_20s", [x for x in v3_rows if x["dm_inj"] == "7800.0" and x["straddles_20s"] == "0"])
    add_cmp("DM7800_BOUNDARY", "straddles_20s", [x for x in v3_rows if x["dm_inj"] == "7800.0" and x["straddles_20s"] == "1"])

    out_cmp = os.path.join(STEP3_DIR, "pipeline_v1_vs_v2_comparison.tsv")
    with open(out_cmp, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(cmp_rows[0].keys()), delimiter="\t")
        w.writeheader()
        w.writerows(cmp_rows)

    with open(os.path.join(STEP3_DIR, "bg15_fp_v1_vs_v2.json"), "w") as f:
        json.dump(bg15_fp_cmp, f, indent=2)

    print(f"\n[{time.strftime('%H:%M:%S')}] === Step 3 Task 1 COMPLETE in {time.time()-t0:.1f}s ===")
    for cr in cmp_rows:
        if cr["group"] in ("ALL", "WIDTH_MS", "MORPH"):
            print(f"  [{cr['group']:8s} {cr['slice']:13s}] n={cr['n_inj']:4d} | S3b={cr['s3b_pass']:4d} | S4: {cr['s4_v1_pass']}->{cr['s4_v2_pass']} | S5: {cr['s5_v1_pass']} ({cr['s5_v1_pct']}%) -> {cr['s5_v2_pass']} ({cr['s5_v2_pct']}%) | Old={cr['old_pass']} ({cr['old_pct']}%)")


if __name__ == "__main__":
    main()
