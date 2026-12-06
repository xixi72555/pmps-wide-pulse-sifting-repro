#!/usr/bin/env python3
"""Step 2 End-to-End Synthetic Injection Calibration (Pilot + Full).

Covers:
  - Unified Eq.(3)/Eq.(4) discrete matched-filter calibration (exact 2^(1/4) fluence correction for Gaussians)
  - 4 morphologies: gaussian, scattered (f^-4 tail), partial_band (50% BW), adj_sidelobe (2-beam gain)
  - DM grid extended to DM=5000 & 7800 (with 50% straddling -l 20s block boundaries)
  - 15 stratified real PMPS backgrounds (LOW / MEDIUM / HIGH RFI & red-noise strata)
  - Complete formal pipeline evaluation:
      TX -> Stage 1 (with real sibling .cands) -> Stage 2 -> Stage 3 (real 3 non-adjacent .fil)
      -> Stage 3b -> Stage 4 (real FFA + ATNF/CGCA + 3-beam RFI veto) -> Stage 5 (real replot_fil)
  - Old baseline comparison (pipeline.py stage_analyze + _dm_verify_one)
"""
import argparse, csv, glob, json, math, os, shutil, struct, subprocess, sys, time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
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
import audit_stage3_identify as s3id
import audit_stage3b_wide_clean as s3b
from verify_all_ffa_matches import OUT_DIR, BASE, parse_fil_hdr, beam_char, read_fil_ds, dedisperse_arr

CAL_DIR = cfg.get_cal_dir()
DDPLAN = cfg.get_ddplan_path()

K_DM = 4148.808
TSAMP = 0.00025
NCH = 96
BYTES_PER_SAMP = NCH // 8
FREQS = np.array([1516.5 + i * (-3.0) for i in range(NCH)], dtype=np.float64)
F_REF = FREQS[0]
F_MID = 1374.0

BETA_1BIT = math.sqrt(math.pi / 2.0)  # 1.253314
SEFD_JY = 28.0 / 0.64                 # 43.75 Jy
CHAN_BW_HZ = 3.0e6
NPOL = 2


def get_bg_stats_fast(fil_path):
    hdr = parse_fil_hdr(fil_path)
    sz = os.path.getsize(fil_path)
    nsamp = (sz - hdr["header_size"]) // BYTES_PER_SAMP
    with open(fil_path, "rb") as f:
        f.seek(hdr["header_size"])
        b1 = np.unpackbits(np.frombuffer(f.read(120000 * BYTES_PER_SAMP), dtype=np.uint8), bitorder="little").reshape(120000, NCH)
        f.seek(hdr["header_size"] + (nsamp // 2) * BYTES_PER_SAMP)
        b2 = np.unpackbits(np.frombuffer(f.read(120000 * BYTES_PER_SAMP), dtype=np.uint8), bitorder="little").reshape(120000, NCH)
    b = np.vstack([b1, b2])
    p0 = b.mean(axis=0)
    st = b.std(axis=0)
    good = (st > 1e-4) & (p0 > 0.05) & (p0 < 0.95)
    return hdr, nsamp, p0, good


def build_pulse_template(morphology, w_ms, good, seed_val):
    """Build normalized 2D relative-time template g[dt_bins, NCH] (peak <= 1) and channel mask a_c.
    Returns (t_rel_s_array, g_2d, a_c, band_note).
    """
    w_s = w_ms / 1000.0
    if morphology in ("gaussian", "adj_sidelobe"):
        sigma_s = w_s / 2.354820045
        lo_s = -4.0 * sigma_s
        hi_s = 4.0 * sigma_s
        t_rel = np.arange(math.floor(lo_s / TSAMP), math.ceil(hi_s / TSAMP) + 1, dtype=np.float64) * TSAMP
        prof = np.exp(-0.5 * (t_rel / sigma_s) ** 2)
        g_2d = np.broadcast_to(prof[:, None], (len(t_rel), NCH)).copy()
        a_c = good.astype(np.float64)
        note = "full"
    elif morphology == "partial_band":
        sigma_s = w_s / 2.354820045
        lo_s = -4.0 * sigma_s
        hi_s = 4.0 * sigma_s
        t_rel = np.arange(math.floor(lo_s / TSAMP), math.ceil(hi_s / TSAMP) + 1, dtype=np.float64) * TSAMP
        prof = np.exp(-0.5 * (t_rel / sigma_s) ** 2)
        g_2d = np.broadcast_to(prof[:, None], (len(t_rel), NCH)).copy()
        a_c = good.astype(np.float64)
        # Alternate upper-half (ch 0..47) vs lower-half (ch 48..95)
        if seed_val % 2 == 0:
            a_c[48:] = 0.0
            note = "upper50"
        else:
            a_c[:48] = 0.0
            note = "lower50"
    elif morphology == "scattered":
        # Intrinsic narrow Gaussian (sigma0 = 0.15 * W) convolved with exp(-t/tau_c), tau_c propto (f/1374)^-4
        # tau_mid = 0.85 * W gives effective width ~ W across the band
        sigma0 = 0.15 * w_s
        tau_mid = 0.85 * w_s
        tau_c = tau_mid * (FREQS / F_MID) ** (-4.0)
        lo_s = -4.0 * sigma0
        hi_s = 5.0 * float(np.max(tau_c)) + 4.0 * sigma0
        t_rel = np.arange(math.floor(lo_s / TSAMP), math.ceil(hi_s / TSAMP) + 1, dtype=np.float64) * TSAMP
        # Discrete convolution per channel via FFT or direct EMG-like exact discrete conv
        ig = np.exp(-0.5 * (t_rel / sigma0) ** 2)
        ig /= ig.sum()
        t_pos = np.maximum(t_rel, 0.0)
        nfft = 1 << (2 * len(t_rel) - 1).bit_length()
        IG = np.fft.rfft(ig, nfft)
        exp_mat = np.where(t_rel[:, None] >= 0.0, np.exp(-t_pos[:, None] / tau_c[None, :]), 0.0)
        conv_mat = np.fft.irfft(IG[:, None] * np.fft.rfft(exp_mat, nfft, axis=0), nfft, axis=0)
        idx0 = int(round(-lo_s / TSAMP))
        seg = conv_mat[idx0:idx0 + len(t_rel), :]
        mx = np.max(seg, axis=0, keepdims=True)
        g_2d = np.where((mx > 0) & good[None, :], seg / np.maximum(mx, 1e-12), 0.0)
        a_c = good.astype(np.float64)
        note = "scatt_f-4"
    else:
        raise ValueError(f"Unknown morphology: {morphology}")

    g_2d *= a_c[None, :]
    return t_rel, g_2d, a_c, note


def inject_one_fil(args):
    """Copy real background .fil, inject pulses with exact unified radiometer scaling."""
    sim_dir, sim_name, bg_file, bg_path, pulses_list, seed = args
    out_fil = os.path.join(sim_dir, f"{sim_name}.fil")
    shutil.copy2(bg_path, out_fil)
    hdr, nsamp, p0, good = get_bg_stats_fast(out_fil)
    hdr_sz = hdr["header_size"]
    rng = np.random.default_rng(seed)

    # Channel sensitivity factor (1-p0)/p0 per channel
    sens_ch = np.where(good, (1.0 - p0) / np.maximum(p0, 1e-6), 0.0)
    ngood = int(good.sum())

    mm = np.memmap(out_fil, dtype=np.uint8, mode="r+", offset=hdr_sz)
    injected_meta = []
    for p_item in pulses_list:
        pid = p_item["pid"]
        t_arr = p_item["t_arr_s"]
        dm = p_item["dm_inj"]
        w_ms = p_item["width_inj_ms"]
        snr_inj = p_item["snr_inj"]  # already scaled by adj_gain if secondary adj beam
        morph = p_item["morphology"]

        t_rel, g_2d, a_c, band_note = build_pulse_template(morph, w_ms, good, pid)
        # Exact discrete matched-filter norms
        g2_sum_c = np.sum(g_2d ** 2, axis=0)         # samples
        g1_sum_c = np.sum(g_2d, axis=0)              # samples
        I2 = float(np.sum(sens_ch * g2_sum_c))
        q0 = min(snr_inj / math.sqrt(max(I2, 1e-12)), 0.95)

        # Unified radiometer calibration: Eq.(3) matched-filter width W_mf -> physical S_peak & Fluence
        w_mf_sum_s = float(np.sum(a_c * g2_sum_c) * TSAMP)  # sum_{active ch} W_mf,c
        n_active = int(np.sum(a_c > 0))
        s_peak_jy = snr_inj * (BETA_1BIT * SEFD_JY) / math.sqrt(NPOL * CHAN_BW_HZ * max(w_mf_sum_s, 1e-12))
        # Band-averaged fluence over all active channels (and over full good band = F_active * n_active / ngood)
        w_eff_mean_s = float(np.sum(a_c * g1_sum_c) * TSAMP / max(n_active, 1))
        fluence_active_jy_ms = s_peak_jy * (w_eff_mean_s * 1000.0)
        fluence_bandavg_jy_ms = fluence_active_jy_ms * (n_active / max(ngood, 1))

        delays_bins = np.round(K_DM * dm * (FREQS**-2 - F_REF**-2) / TSAMP).astype(int)
        t_rel_bins = np.round(t_rel / TSAMP).astype(int)
        start_bin = int(round(t_arr / TSAMP))
        lo_bin = max(0, start_bin + int(t_rel_bins[0]))
        hi_bin = min(nsamp, start_bin + int(delays_bins.max()) + int(t_rel_bins[-1]) + 1)
        n_win = hi_bin - lo_bin

        raw_slice = mm[lo_bin * BYTES_PER_SAMP : hi_bin * BYTES_PER_SAMP]
        bits = np.unpackbits(raw_slice, bitorder="little").reshape(n_win, NCH).copy()
        q_mat = np.zeros((n_win, NCH), dtype=np.float64)
        for c in range(NCH):
            if a_c[c] <= 0.0:
                continue
            b_idx = start_bin + delays_bins[c] + t_rel_bins - lo_bin
            valid = (b_idx >= 0) & (b_idx < n_win)
            q_mat[b_idx[valid], c] = q0 * g_2d[valid, c]

        flips = (bits == 0) & (rng.random(bits.shape) < q_mat)
        bits[flips] = 1
        mm[lo_bin * BYTES_PER_SAMP : hi_bin * BYTES_PER_SAMP] = np.packbits(bits, bitorder="little")

        injected_meta.append({
            **p_item,
            "sim_file": sim_name,
            "bg_file": bg_file,
            "mjd_inj": hdr["tstart"] + t_arr / 86400.0,
            "tstart": hdr["tstart"],
            "q0": round(q0, 5),
            "ngood": ngood,
            "n_active_ch": n_active,
            "s_peak_jy": round(s_peak_jy, 5),
            "fluence_jy_ms": round(fluence_bandavg_jy_ms, 3),
            "fluence_active_jy_ms": round(fluence_active_jy_ms, 3),
            "band_note": band_note,
        })

    mm.flush()
    del mm
    return injected_meta


def run_tx_docker(args):
    if len(args) == 3:
        sim_dir, sim_name, fil_path = args
    else:
        sim_dir, sim_name = args
        fil_path = os.path.join(sim_dir, f"{sim_name}.fil")
    sim_dir_real = os.path.realpath(sim_dir)
    fil_real = os.path.realpath(fil_path)
    ddplan_real = os.path.realpath(cfg.get_ddplan_path())
    cname = f"tx_s2_{os.getpid()}_{sim_name}"[:60]
    subprocess.run(["docker", "rm", "-f", cname], capture_output=True)
    cmd = [
        "docker", "run", "--rm", "--name", cname, "--user", cfg.get_docker_user(),
        "-v", f"{sim_dir_real}:/sim",
        "-v", f"{os.path.dirname(fil_real)}:/filsrc:ro",
        "-v", f"{ddplan_real}:/ddplan_wide.txt:ro",
        cfg.get_docker_image(),
        "transientx_fil", "-v", "-o", f"/sim/tx_{sim_name}",
        "-t", "4", "--td", "40", "--ddplan", "/ddplan_wide.txt",
        "--thre", "7", "--zapthre", "3.0",
        "--maxw", "0.5", "--baseline", "0.0", "0.0",
        "-l", "20",
        "-f", f"/filsrc/{os.path.basename(fil_real)}",
    ]
    t0 = time.time()
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=1200)
    for p in glob.glob(os.path.join(sim_dir, f"tx_{sim_name}*.png")):
        try:
            os.remove(p)
        except OSError:
            pass
    return (sim_name, r.returncode, round(time.time() - t0, 1))


def cluster_cands_for_sim(sim_dir, sim_name):
    """Read tx_<sim_name>*.cands, filter 50<=W<=500 ms, cluster within 1.0s (preserving raw line for replot)."""
    raw_cands = []
    for cf in sorted(glob.glob(os.path.join(sim_dir, f"tx_{sim_name}*.cands"))):
        with open(cf) as f:
            for line in f:
                s = line.strip()
                if not s or s.startswith("#"):
                    continue
                p = s.split()
                if len(p) < 6:
                    continue
                try:
                    mjd = float(p[2]); dm = float(p[3]); w = float(p[4]); snr = float(p[5])
                except ValueError:
                    continue
                if 50.0 <= w <= 500.0:
                    raw_cands.append((mjd, dm, w, snr, s))
    raw_cands.sort(key=lambda x: x[0])
    clusters = []
    for c in raw_cands:
        if clusters and (c[0] - clusters[-1][-1][0]) * 86400.0 <= 1.0:
            clusters[-1].append(c)
        else:
            clusters.append([c])
    events = []
    for cl in clusters:
        best = max(cl, key=lambda x: x[3])
        dms = sorted(set(round(x[1], 1) for x in cl))
        events.append({
            "mjd": best[0],
            "dm": best[1],
            "width_ms": best[2],
            "snr": best[3],
            "dm_hits": len(dms),
            "raw_line": best[4],
        })
    return len(raw_cands), events


def old_stage_dm_eval(fil_path, mjd, dm0, w_ms, tstart):
    """Exact reproduction of original pipeline.py _dm_verify_one logic."""
    s_center = int((mjd - tstart) * 86400.0 / pipeline.TSAMP)
    nwin = int(4.0 / pipeline.TSAMP)
    data, s0 = pipeline.read_window(fil_path, s_center, nwin)
    if data.size == 0:
        return ("empty", -1.0, -1.0, -1.0)
    w_samp = max(int(w_ms / 0.25), 1)
    dmax = min(dm0 * 2.5, 1000.0)
    dms = np.concatenate([[0, 10], np.arange(20, max(dmax, 200), 15)])
    snrs = []
    for dm in dms:
        delays = np.round(pipeline.K * dm * (1.0 / pipeline.FREQ**2 - 1.0 / pipeline.FREQ[0]**2) / pipeline.TSAMP).astype(int)
        dd = np.empty_like(data)
        for i, d in enumerate(delays):
            dd[i] = np.roll(data[i], -d)
        prof = dd.sum(axis=0)
        snrs.append(pipeline.boxcar_snr(prof, w_samp))
    snrs = np.array(snrs)
    best = float(dms[np.argmax(snrs)])
    s0_dm = float(snrs[0])
    s_best = float(snrs.max())
    if s_best > s0_dm * 1.8 and abs(best - dm0) < dm0 * 0.35:
        verdict = "REAL"
    elif s0_dm > 0.8 * s_best:
        verdict = "RFI"
    else:
        verdict = "WEAK"
    return (verdict, best, s_best, s0_dm)


def load_atnf_list():
    atnf_list = []
    with open(cfg.get_atnf_psrcat_path()) as f:
        for line in f:
            p = line.split()
            if len(p) >= 7 and p[3] != "*" and p[5] != "*" and p[6] != "*":
                gl = float(p[5]); gb = float(p[6])
                if gl > 180.0: gl -= 360.0
                atnf_list.append((p[1], float(p[3]) * 1000.0, float(p[4]) if p[4] != "*" else -1.0, gl, gb))
    return atnf_list


def eval_stage4_exact(fil_path, bg_file, s3b_surv_list, atnf_list, coords):
    """Exact reproduction of audit_stage3_identify.py on the simulated .fil at its actual Stage-3b surviving DMs."""
    if not s3b_surv_list:
        return False, "NO_S3B"
    gl, gb = coords.get(bg_file, (0.0, 0.0))
    cosb = math.cos(math.radians(gb))
    cat = []
    for name, p_ms, dm_c, l2, b2 in atnf_list:
        d = math.hypot((l2 - gl) * cosb, b2 - gb)
        if d <= 1.0:
            cat.append((name, p_ms, dm_c, d))

    # Select top 1-2 representative DMs exactly like audit_stage3_identify.py lines 349-356
    dm_buckets = defaultdict(list)
    for dm_v, s_v in s3b_surv_list:
        dm_buckets[round(dm_v / 20.0) * 20.0].append((dm_v, s_v))
    top_dms = []
    for _, vals in sorted(dm_buckets.items(), key=lambda x: (-len(x[1]), -max(v[1] for v in x[1])))[:2]:
        top_dms.append(round(float(np.median([v[0] for v in vals])), 1))

    from riptide import TimeSeries
    from riptide.search import ffa_search
    hdr, ts_ds, freqs, arr = read_fil_ds(fil_path, ds=4)

    top_clean_peaks = []
    for test_dm in top_dms:
        ts_arr = dedisperse_arr(arr, freqs, ts_ds, test_dm)
        ts = TimeSeries.from_numpy_array(ts_arr.astype(np.float32), ts_ds)
        _, pg = ffa_search(ts, period_min=max(0.08, ts_ds * 80), period_max=20.0, fpmin=4, bins_min=64, bins_max=96, ducy_max=0.25, wtsp=1.3)
        max_per_p = np.asarray(pg.snrs).max(axis=1)
        order = np.argsort(max_per_p)[::-1]
        peaks_clean = []
        for idx in order:
            p = float(pg.periods[idx]); s = float(max_per_p[idx])
            if s < 8.0:
                break
            if any(abs(p - ep) / ep < 0.01 for ep, _ in peaks_clean):
                continue
            if not s3id.is_rfi_period(p):
                peaks_clean.append((p, s))
            if len(peaks_clean) >= 15:
                break
        for p, s in peaks_clean[:5]:
            top_clean_peaks.append((test_dm, p, s))
        m = s3id.match_catalog_peaks(peaks_clean, cat, test_dm)
        if m is not None:
            return True, f"CATALOG_ABSORB:{m[1]}(P={m[5]:.3f}s,d={m[4]:.2f})"

    # Targeted FFA fallback for d <= 0.35 deg
    cands_near = [(nm, pm, dmc, d) for nm, pm, dmc, d in cat if d <= 0.35 and pm >= 80.0 and (dmc < 0 or any(abs(td - dmc) <= 150.0 for td in top_dms))]
    cands_near.sort(key=lambda x: x[3])
    for nm, pm, dmc, d in cands_near[:5]:
        dm_test = dmc if dmc > 0 else top_dms[0]
        p_det, snr = s3id.targeted_ffa(fil_path, dm_test, pm / 1000.0)
        if snr >= 10.0 and abs(p_det * 1000.0 - pm) / pm < 0.01:
            return True, f"TARGETED_FFA_ABSORB:{nm}"

    # Check strongest clean peak against 3 real non-adjacent beams (audit_stage3_identify lines 269-304)
    if top_clean_peaks:
        top_clean_peaks.sort(key=lambda x: -x[2])
        dm_u, p_det, snr = top_clean_peaks[0]
        if snr >= 12.0:
            pt = pipeline.pointing_of(bg_file)
            b = pipeline.beam_of(bg_file)
            excl = {b} | s1.PARKES_ADJ.get(b, set())
            other_snrs = []
            checked = 0
            for ob in range(13, 0, -1):
                if ob in excl: continue
                opath = cfg.resolve_fil_path(f"{pt}{beam_char(ob)}1")
                if os.path.exists(opath):
                    _, osnr = s3id.targeted_ffa(opath, dm_u, p_det)
                    other_snrs.append(round(osnr, 1))
                    checked += 1
                n_hit = sum(1 for x in other_snrs if x >= 6.0)
                if n_hit >= 2 or (checked == 2 and n_hit == 0) or checked >= 3:
                    break
            if sum(1 for x in other_snrs if x >= 6.0) >= 2:
                return True, f"COMMON_MODE_RFI(P={p_det:.3f}s,DM={dm_u:.0f},S={snr:.1f},sib={other_snrs})"
            return False, f"UNMATCHED_PERIODIC(P={p_det:.3f}s,S={snr:.1f})"
    return False, "UNMATCHED_WEAK_OR_NO_PEAK"


def eval_sim_file_pipeline(args):
    """Evaluate TX + Stage1 + Stage2 + Stage3 + Stage3b + Stage4 + OldBaseline for one sim file."""
    (sim_dir, sim_name, pulses, sib_events_cache, atnf_list, coords, adj_sim_events_map, bg_only_mode) = args
    fil_path = os.path.join(sim_dir, f"{sim_name}.fil")
    # Run TX clustering (skipping if bg_only_mode uses all_0929_events)
    if bg_only_mode:
        events = sib_events_cache.get(sim_name, [])
        n_raw_cands = len(events)
        fil_path = cfg.resolve_fil_path(sim_name)
        hdr = parse_fil_hdr(fil_path)
        tstart = hdr["tstart"]
    else:
        n_raw_cands, events = cluster_cands_for_sim(sim_dir, sim_name)
        tstart = pulses[0]["tstart"]

    # Determine primary beam & pointing
    bg_file = pulses[0]["bg_file"] if pulses else sim_name
    pt = pipeline.pointing_of(bg_file)
    b_main = pipeline.beam_of(bg_file)

    # Build combined pointing events list (this sim's events + real sibling beams' events, swapping adj beam if in adj_sim_events_map)
    pt_events = []
    for idx_e, ev in enumerate(events):
        pt_events.append({**ev, "ev_idx": idx_e, "file": bg_file, "beam": b_main, "is_sim": True})
    for ob in range(1, 14):
        if ob == b_main:
            continue
        ob_fn = f"{pt}{beam_char(ob)}1"
        if ob_fn in adj_sim_events_map:
            for ev in adj_sim_events_map[ob_fn]:
                pt_events.append({**ev, "file": ob_fn, "beam": ob, "is_sim": False})
        else:
            for ev in sib_events_cache.get(ob_fn, []):
                pt_events.append({**ev, "file": ob_fn, "beam": ob, "is_sim": False})

    # Group into 1-second buckets across pointing (matching audit_stage1_pool's round(mjd_f, 5) ~ 0.86s bucket)
    by_bucket = defaultdict(list)
    for ev in pt_events:
        if ev["dm"] < 15.0:
            continue
        by_bucket[round(ev["mjd"], 5)].append(ev)

    # Determine Stage 1 survival per event of this file
    # Map event index (id(ev)) -> stage1 verdict
    s1_map = {}
    for _, bevs in by_bucket.items():
        beams = sorted({e["beam"] for e in bevs})
        n_beams = len(beams)
        if n_beams == 1:
            for e in bevs:
                if e["is_sim"]:
                    pool_tag = "manyDM" if e["dm_hits"] >= 5 else "survivor"
                    s1_map[e["ev_idx"]] = (True, pool_tag, n_beams)
        elif n_beams in (2, 3) and s1.is_connected(beams):
            best_e = max(bevs, key=lambda x: x["snr"])
            for e in bevs:
                if e["is_sim"]:
                    if e is best_e:
                        s1_map[e["ev_idx"]] = (True, "adj_multibeam", n_beams)
                    else:
                        # Neighbor won highest S/N in adjacent multibeam pair
                        s1_map[e["ev_idx"]] = (False, f"ADJ_LOST_TO_BEAM_{best_e['beam']}", n_beams)
        else:
            for e in bevs:
                if e["is_sim"]:
                    s1_map[e["ev_idx"]] = (False, f"MULTIBEAM_VETO_n{n_beams}", n_beams)

    # Helper to run Stage 2, Stage 3, Stage 3b, Stage 4, Old Baseline on an event
    def run_stages_for_ev(ev_idx, ev):
        mjd = ev["mjd"]; dm0 = ev["dm"]; w_ms = ev["width_ms"]; snr_tx = ev["snr"]
        # Old baseline: stage_analyze drops adj_multibeam (n_beams > 1) and dm_hits >= 5
        old_s1_ok = (dm0 >= 10.0) and s1_map.get(ev_idx, (False, "", 0))[1] == "survivor"
        if old_s1_ok:
            o_ver, o_bdm, o_sb, o_s0 = old_stage_dm_eval(fil_path, mjd, dm0, w_ms, tstart)
            pass_old = (o_ver == "REAL")
        else:
            pass_old = False

        s1_ok, s1_tag, n_beams = s1_map.get(ev_idx, (False, "LOW_DM<15" if dm0 < 15.0 else "STAGE1_DROP", 1))
        res_ev = {
            "pass_s1": int(s1_ok), "s1_tag": s1_tag, "pass_old": int(pass_old),
            "pass_s2": 0, "s2_verdict": "", "s2_best_dm": -1.0, "s2_sbest": 0.0, "s2_n_sb": 0,
            "pass_s3": 0, "s3_max_sib": 0.0,
            "pass_s3b": 0, "s3b_red": 0.0, "s3b_verdict": "",
            "pass_s4": 0, "s4_note": "",
        }
        if not s1_ok:
            return res_ev

        # Stage 2
        s_center = int((mjd - tstart) * 86400.0 / pipeline.TSAMP)
        r2 = s2.verify_one_pulse(fil_path, s_center, dm0, w_ms)
        res_ev["s2_verdict"] = r2["verdict"]
        res_ev["s2_best_dm"] = r2["best_dm"]
        res_ev["s2_sbest"] = r2["s_best"]
        res_ev["s2_n_sb"] = r2["n_sb_pos"]
        if r2["verdict"] != "REAL_V2":
            return res_ev
        res_ev["pass_s2"] = 1

        # Stage 3: 3 REAL non-adjacent beams from the pointing
        excl = {b_main} | s1.PARKES_ADJ.get(b_main, set())
        other_snrs = []
        for ob in range(13, 0, -1):
            if ob in excl:
                continue
            ob_fn = f"{pt}{beam_char(ob)}1"
            ob_path = cfg.resolve_fil_path(ob_fn)
            if not os.path.exists(ob_path):
                continue
            ohdr = parse_fil_hdr(ob_path)
            sn = s2b.check_beam_at_mjd(ob_path, ohdr["tstart"], mjd, r2["best_dm"], w_ms)
            if sn is not None:
                other_snrs.append(sn)
            if len(other_snrs) >= 3:
                break
        n_ge45 = sum(x > 4.5 for x in other_snrs)
        med_other = float(np.median(other_snrs)) if other_snrs else 0.0
        res_ev["s3_max_sib"] = round(max(other_snrs), 2) if other_snrs else 0.0
        if len(other_snrs) >= 2 and (n_ge45 >= 2 or med_other > 0.35 * r2["s_best"]):
            return res_ev
        res_ev["pass_s3"] = 1

        # Stage 3b (W >= 200 ms)
        if w_ms >= 200.0:
            r3b = s3b.check_wide_20s(fil_path, s_center, r2["best_dm"], w_ms)
            res_ev["s3b_red"] = r3b["red"]
            res_ev["s3b_verdict"] = r3b["verdict"]
            if r3b["verdict"] != "WIDE_CLEAN":
                return res_ev
        else:
            res_ev["s3b_red"] = 1.0
            res_ev["s3b_verdict"] = "NARROW_PASS"
        res_ev["pass_s3b"] = 1

        # Defer Stage 4 beam FFA check until all Stage-3b survivors in this file are collected
        return res_ev

    # Match injected pulses cleanly (strict 1-to-1 within arrival tolerance)
    used_ev_idx = set()
    matched_stage_res = []
    bg_fp_events = []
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
            matched_stage_res.append((p, None, None))
            continue
        best_i = max(pick_pool, key=lambda idx: (
            abs(events[idx]["dm"] - p["dm_inj"]) <= max(100.0, 0.5 * p["dm_inj"]),
            events[idx]["snr"],
        ))
        used_ev_idx.add(best_i)
        ev = events[best_i]
        sr = run_stages_for_ev(best_i, ev)
        matched_stage_res.append((p, ev, sr))

    # Count non-injected background events & collect all Stage-3b surviving (dm, sbest) for exact Stage 4
    bg_fp_counts = {"raw_cands": n_raw_cands, "events": len(events) - len(used_ev_idx), "s1": 0, "s2": 0, "s3": 0, "s3b": 0, "s4": 0, "old": 0}
    s3b_surv_for_s4 = []
    bg_sr_list = []
    for i, ev in enumerate(events):
        if i in used_ev_idx:
            continue
        sr = run_stages_for_ev(i, ev)
        bg_sr_list.append(sr)
        bg_fp_counts["s1"] += sr["pass_s1"]
        bg_fp_counts["s2"] += sr["pass_s2"]
        bg_fp_counts["s3"] += sr["pass_s3"]
        bg_fp_counts["s3b"] += sr["pass_s3b"]
        bg_fp_counts["old"] += sr["pass_old"]
        if sr["pass_s3b"]:
            s3b_surv_for_s4.append((sr["s2_best_dm"], sr["s2_sbest"]))

    for _, _, sr in matched_stage_res:
        if sr and sr["pass_s3b"]:
            s3b_surv_for_s4.append((sr["s2_best_dm"], sr["s2_sbest"]))

    s4_absorbed, s4_note = eval_stage4_exact(fil_path, bg_file, s3b_surv_for_s4, atnf_list, coords)
    bg_fp_counts["s4"] = 0 if s4_absorbed else bg_fp_counts["s3b"]
    bg_fp_counts["s4_note"] = s4_note

    pulse_rows = []
    replot_raw_lines = []
    for p, ev, sr in matched_stage_res:
        if ev is None:
            pulse_rows.append({
                **p,
                "pass_tx": 0, "pass_s1": 0, "pass_s2": 0, "pass_s3": 0, "pass_s3b": 0,
                "pass_s4": 0, "pass_s5": 0, "pass_old_baseline": 0,
                "first_drop_stage": "TX", "drop_reason": "TX_MISSED_SUBTHRE",
                "det_t_s": -1, "det_dm": -1, "det_w_ms": -1, "det_snr": -1,
                "s2_best_dm": -1, "s2_sbest": 0, "s2_n_sb": 0, "s3_max_sib": 0, "s3b_red": 0,
                "s5_replot_dm": -1, "s5_replot_w_ms": -1, "s5_replot_snr": -1,
            })
            continue

        if sr["pass_s3b"]:
            sr["s4_note"] = s4_note
            sr["pass_s4"] = 0 if s4_absorbed else 1
            if sr["pass_s4"] and not bg_only_mode:
                replot_raw_lines.append((p["pid"], ev["raw_line"], p["t_arr_s"], p["width_inj_ms"]))

        if not sr["pass_s1"]:
            f_drop, d_reas = "S1", sr["s1_tag"]
        elif not sr["pass_s2"]:
            f_drop, d_reas = "S2", sr["s2_verdict"]
        elif not sr["pass_s3"]:
            f_drop, d_reas = "S3", f"MULTIBEAM_SIB_{sr['s3_max_sib']}"
        elif not sr["pass_s3b"]:
            f_drop, d_reas = "S3b", sr["s3b_verdict"]
        elif not sr["pass_s4"]:
            f_drop, d_reas = "S4", sr["s4_note"]
        else:
            f_drop, d_reas = "SURVIVED_S4", "PASS"

        pulse_rows.append({
            **p,
            "pass_tx": 1,
            "pass_s1": sr["pass_s1"], "pass_s2": sr["pass_s2"], "pass_s3": sr["pass_s3"],
            "pass_s3b": sr["pass_s3b"], "pass_s4": sr["pass_s4"],
            "pass_s5": 0,
            "pass_old_baseline": sr["pass_old"],
            "first_drop_stage": f_drop, "drop_reason": d_reas,
            "det_t_s": round((ev["mjd"] - tstart) * 86400.0, 3),
            "det_dm": round(ev["dm"], 1), "det_w_ms": round(ev["width_ms"], 1), "det_snr": round(ev["snr"], 1),
            "s2_best_dm": round(sr["s2_best_dm"], 1), "s2_sbest": round(sr["s2_sbest"], 2), "s2_n_sb": sr["s2_n_sb"],
            "s3_max_sib": sr["s3_max_sib"], "s3b_red": round(sr["s3b_red"], 2),
            "s5_replot_dm": -1.0, "s5_replot_w_ms": -1.0, "s5_replot_snr": -1.0,
        })

    return sim_name, pulse_rows, replot_raw_lines, bg_fp_counts


def run_replot_for_sim(args):
    sim_dir, sim_name, replot_items = args
    if not replot_items:
        return sim_name, {}
    candfile = os.path.join(sim_dir, f"s4_{sim_name}.cands")
    with open(candfile, "w") as f:
        for _, raw_line, _, _ in replot_items:
            f.write(raw_line + "\n")
    replot_out = os.path.join(sim_dir, f"rep_{sim_name}")
    os.makedirs(replot_out, exist_ok=True)
    cname = f"rep_s2_{os.getpid()}_{sim_name}"[:60]
    subprocess.run(["docker", "rm", "-f", cname], capture_output=True)
    cmd = [
        "docker", "run", "--rm", "--name", cname, "--user", cfg.get_docker_user(),
        "-w", "/replot_out",
        "-v", f"{os.path.realpath(sim_dir)}:/sim:ro",
        "-v", f"{os.path.realpath(replot_out)}:/replot_out",
        cfg.get_docker_image(),
        "replot_fil", "-t", "4",
        "--candfile", f"/sim/s4_{sim_name}.cands",
        "-f", f"/sim/{sim_name}.fil",
        "--nw", "20",
    ]
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
    # Remove generated pngs immediately
    for p in glob.glob(os.path.join(replot_out, "*.png")):
        try: os.remove(p)
        except OSError: pass

    hdr = parse_fil_hdr(os.path.join(sim_dir, f"{sim_name}.fil"))
    tstart = hdr["tstart"]
    rep_entries = []
    for cf in glob.glob(os.path.join(replot_out, "*_replot.cands")):
        for line in open(cf):
            p = line.split()
            if len(p) < 6: continue
            try:
                t_rel = (float(p[2]) - tstart) * 86400.0
                rep_entries.append((t_rel, float(p[3]), float(p[4]), float(p[5])))
            except ValueError:
                continue

    by_pid = {}
    for pid, _, t_inj, w_inj in replot_items:
        tol = max(2.5, 2.5 * w_inj / 1000.0)
        best = None
        for t_rel, dm_r, w_r, snr_r in rep_entries:
            dt = abs(t_rel - t_inj)
            if dt <= tol and (best is None or dt < best[0]):
                best = (dt, dm_r, w_r, snr_r)
        if best is not None:
            by_pid[pid] = best[1:]
        else:
            by_pid[pid] = (-1.0, -1.0, -1.0)
    return sim_name, by_pid


def build_schedule(mode, bg_rows):
    """Build exact injection file plans and pulse assignments for pilot or full mode."""
    by_stratum = defaultdict(list)
    for r in bg_rows:
        by_stratum[r["stratum"]].append(r)

    rng = np.random.default_rng(20261203)
    sim_jobs = []
    pid = 1

    if mode == "pilot":
        bg_pick = [by_stratum["LOW"][0], by_stratum["MEDIUM"][0], by_stratum["HIGH"][0]]
        # 1) Main Gaussian small pilot covering wide/DM up to 7800 (with boundary straddle!)
        pilot_grid = [
            (50.0, 50.0, 14.0), (100.0, 500.0, 14.0), (200.0, 1500.0, 20.0),
            (350.0, 3000.0, 20.0), (500.0, 5000.0, 20.0), (500.0, 7800.0, 30.0),
            (200.0, 7800.0, 20.0), (350.0, 500.0, 10.0),
        ]
        for idx, bg in enumerate(bg_pick):
            pulses = []
            for k, (w, dm, snr) in enumerate(pilot_grid):
                straddle = (dm >= 7000 and k % 2 == 0)
                t_arr = (k + 1) * 180.0 - (3.5 if straddle else 50.0)
                pulses.append({
                    "pid": pid, "suite": "pilot_main", "morphology": "gaussian",
                    "stratum": bg["stratum"], "pointing": bg["pointing"],
                    "t_arr_s": round(t_arr, 2), "straddles_20s": int(straddle),
                    "dm_inj": dm, "width_inj_ms": w, "snr_inj": snr, "adj_gain": 1.0,
                })
                pid += 1
            # Also add 2 scattered + 2 partial_band into each pilot file
            for m_type, w, dm, snr, off in [
                ("scattered", 200.0, 1500.0, 20.0, 1650.0),
                ("scattered", 500.0, 3000.0, 20.0, 1740.0),
                ("partial_band", 100.0, 1500.0, 20.0, 1830.0),
                ("partial_band", 350.0, 3000.0, 20.0, 1920.0),
            ]:
                pulses.append({
                    "pid": pid, "suite": f"pilot_{m_type}", "morphology": m_type,
                    "stratum": bg["stratum"], "pointing": bg["pointing"],
                    "t_arr_s": off, "straddles_20s": 0,
                    "dm_inj": dm, "width_inj_ms": w, "snr_inj": snr, "adj_gain": 1.0,
                })
                pid += 1
            sim_jobs.append((f"pilot_{idx:02d}", bg["file"], cfg.resolve_fil_path(bg["file"]), pulses, 1000 + idx))

        # 2) Adjacent-beam synchronous pilot pair on MEDIUM[1]
        bg_adj = by_stratum["MEDIUM"][1]
        pt = bg_adj["pointing"]
        b_main = pipeline.beam_of(bg_adj["file"])
        b_sib = sorted(s1.PARKES_ADJ[b_main])[0]
        sib_fn = f"{pt}{beam_char(b_sib)}1"
        p_main, p_sib = [], []
        for k, (w, dm, snr, gain) in enumerate([
            (100.0, 500.0, 20.0, 0.55), (200.0, 1500.0, 20.0, 0.55),
            (350.0, 3000.0, 25.0, 0.65), (500.0, 1500.0, 25.0, 0.45),
        ]):
            t_arr = 120.0 + k * 250.0
            p_main.append({
                "pid": pid, "suite": "pilot_adj_sidelobe", "morphology": "adj_sidelobe",
                "stratum": bg_adj["stratum"], "pointing": pt,
                "t_arr_s": t_arr, "straddles_20s": 0,
                "dm_inj": dm, "width_inj_ms": w, "snr_inj": snr, "adj_gain": gain,
                "adj_beam_file": sib_fn,
            })
            p_sib.append({
                "pid": 900000 + pid, "suite": "pilot_adj_partner", "morphology": "adj_sidelobe",
                "stratum": bg_adj["stratum"], "pointing": pt,
                "t_arr_s": t_arr, "straddles_20s": 0,
                "dm_inj": dm, "width_inj_ms": w, "snr_inj": round(snr * gain, 2), "adj_gain": gain,
            })
            pid += 1
        sim_jobs.append(("pilot_adj_main", bg_adj["file"], cfg.resolve_fil_path(bg_adj["file"]), p_main, 2001))
        sim_jobs.append(("pilot_adj_sib", sib_fn, cfg.resolve_fil_path(sib_fn), p_sib, 2002))
        return sim_jobs

    # FULL MODE
    # Order 15 backgrounds cycling LOW, MEDIUM, HIGH evenly
    bg_cycle = []
    for i in range(5):
        bg_cycle.extend([by_stratum["LOW"][i], by_stratum["MEDIUM"][i], by_stratum["HIGH"][i]])

    def pack_into_files(pulse_dicts, prefix, base_seed, max_per_file=25):
        n_files = math.ceil(len(pulse_dicts) / max_per_file)
        jobs = []
        idx_p = 0
        for fi in range(n_files):
            bg = bg_cycle[fi % len(bg_cycle)]
            take = len(pulse_dicts) // n_files + (1 if fi < len(pulse_dicts) % n_files else 0)
            chunk = pulse_dicts[idx_p:idx_p + take]
            idx_p += take
            # Assign arrival times cleanly spaced >= 75s across 60..1980s (25 slots max)
            slots = np.linspace(75.0, 1920.0, len(chunk))
            p_list = []
            for s_t, item in zip(slots, chunk):
                # Snap to 20s boundary straddle if flagged
                if item.get("straddles_20s", 0) == 1:
                    k20 = max(4, min(95, int(round(s_t / 20.0))))
                    t_arr = k20 * 20.0 - 3.5
                else:
                    # Place safely near center of 20s segment
                    k20 = max(3, min(95, int(s_t // 20.0)))
                    t_arr = k20 * 20.0 + 4.0
                p_list.append({**item, "stratum": bg["stratum"], "pointing": bg["pointing"], "t_arr_s": round(float(t_arr), 2)})
            jobs.append((f"{prefix}_{fi:02d}", bg["file"], cfg.resolve_fil_path(bg["file"]), p_list, base_seed + fi))
        return jobs

    # Suite 1: Main Gaussian 5W x 7DM x 5SNR x 6 trials = 1050 pulses (42 files -> 25 pulses/file)
    W_MAIN = [50.0, 100.0, 200.0, 350.0, 500.0]
    DM_MAIN = [50.0, 200.0, 500.0, 1500.0, 3000.0, 5000.0, 7800.0]
    SNR_MAIN = [7.0, 10.0, 14.0, 20.0, 30.0]
    main_items = []
    for tr in range(6):
        for dm in DM_MAIN:
            for w in W_MAIN:
                for snr in SNR_MAIN:
                    straddle = 1 if (dm == 7800.0 and tr % 2 == 1) else 0
                    main_items.append({
                        "pid": pid, "suite": "main_gaussian", "morphology": "gaussian",
                        "straddles_20s": straddle, "dm_inj": dm, "width_inj_ms": w,
                        "snr_inj": snr, "adj_gain": 1.0,
                    })
                    pid += 1
    rng.shuffle(main_items)
    sim_jobs.extend(pack_into_files(main_items, "main", 3000, max_per_file=25))

    # Suite 2: Scattered-tail 5W x 4DM x 4SNR x 3 trials = 240 pulses (10 files)
    DM_MORPH = [500.0, 1500.0, 3000.0, 5000.0]
    SNR_MORPH = [10.0, 14.0, 20.0, 30.0]
    scat_items = []
    for tr in range(3):
        for dm in DM_MORPH:
            for w in W_MAIN:
                for snr in SNR_MORPH:
                    scat_items.append({
                        "pid": pid, "suite": "morph_scattered", "morphology": "scattered",
                        "straddles_20s": 0, "dm_inj": dm, "width_inj_ms": w,
                        "snr_inj": snr, "adj_gain": 1.0,
                    })
                    pid += 1
    rng.shuffle(scat_items)
    sim_jobs.extend(pack_into_files(scat_items, "scat", 4000, max_per_file=24))

    # Suite 3: 50% Partial-band 240 pulses (10 files)
    pb_items = []
    for tr in range(3):
        for dm in DM_MORPH:
            for w in W_MAIN:
                for snr in SNR_MORPH:
                    pb_items.append({
                        "pid": pid, "suite": "morph_partial_band", "morphology": "partial_band",
                        "straddles_20s": 0, "dm_inj": dm, "width_inj_ms": w,
                        "snr_inj": snr, "adj_gain": 1.0,
                    })
                    pid += 1
    rng.shuffle(pb_items)
    sim_jobs.extend(pack_into_files(pb_items, "pband", 5000, max_per_file=24))

    # Suite 4: Adjacent-beam synchronous gain-attenuated: 6 stratified pointings (2 per stratum) x 20 pulses = 120 pulses
    adj_bgs = [by_stratum["LOW"][0], by_stratum["LOW"][1], by_stratum["MEDIUM"][0], by_stratum["MEDIUM"][1], by_stratum["HIGH"][0], by_stratum["HIGH"][1]]
    for ai, bg in enumerate(adj_bgs):
        pt = bg["pointing"]
        b_main = pipeline.beam_of(bg["file"])
        b_sib = sorted(s1.PARKES_ADJ[b_main])[0]
        sib_fn = f"{pt}{beam_char(b_sib)}1"
        p_main, p_sib = [], []
        slots = np.linspace(80.0, 1900.0, 20)
        grid20 = [(w, dm, snr, g) for w in W_MAIN for dm, snr, g in [(500.0, 14.0, 0.50), (1500.0, 20.0, 0.65), (3000.0, 20.0, 0.45), (5000.0, 30.0, 0.60)]]
        for s_t, (w, dm, snr, gain) in zip(slots, grid20):
            p_main.append({
                "pid": pid, "suite": "adj_sidelobe", "morphology": "adj_sidelobe",
                "stratum": bg["stratum"], "pointing": pt,
                "t_arr_s": round(float(s_t), 2), "straddles_20s": 0,
                "dm_inj": dm, "width_inj_ms": w, "snr_inj": snr, "adj_gain": gain,
                "adj_beam_file": sib_fn,
            })
            p_sib.append({
                "pid": 900000 + pid, "suite": "adj_sidelobe_partner", "morphology": "adj_sidelobe",
                "stratum": bg["stratum"], "pointing": pt,
                "t_arr_s": round(float(s_t), 2), "straddles_20s": 0,
                "dm_inj": dm, "width_inj_ms": w, "snr_inj": round(snr * gain, 2), "adj_gain": gain,
            })
            pid += 1
        sim_jobs.append((f"adjm_{ai:02d}", bg["file"], cfg.resolve_fil_path(bg["file"]), p_main, 6000 + 2 * ai))
        sim_jobs.append((f"adjs_{ai:02d}", sib_fn, cfg.resolve_fil_path(sib_fn), p_sib, 6001 + 2 * ai))

    return sim_jobs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["pilot", "full"], required=True)
    ap.add_argument("--skip-tx", action="store_true")
    ap.add_argument("--keep-fil", action="store_true")
    args = ap.parse_args()

    t_start = time.time()
    cal_dir = cfg.get_cal_dir()
    sim_dir = os.path.join(cal_dir, args.mode)
    os.makedirs(sim_dir, exist_ok=True)
    bg_rows = list(csv.DictReader(open(os.path.join(cfg.MANIFESTS_DIR, "stratified_15_backgrounds.tsv")), delimiter="\t"))
    sib_events_cache = json.load(open(os.path.join(cal_dir, "bg15_sibling_events.json")))

    sim_jobs = build_schedule(args.mode, bg_rows)
    total_primary = sum(len(j[3]) for j in sim_jobs if "partner" not in j[3][0]["suite"])
    print(f"[{time.strftime('%H:%M:%S')}] Mode={args.mode}: {len(sim_jobs)} sim files, {total_primary} primary injected pulses", flush=True)

    atnf_list = load_atnf_list()
    coords = cfg.load_beam_coords()

    if not args.skip_tx:
        inj_tasks = [(sim_dir, j[0], j[1], j[2], j[3], j[4]) for j in sim_jobs]
        print(f"[{time.strftime('%H:%M:%S')}] Injecting into {len(inj_tasks)} .fil copies...", flush=True)
        with Pool(8) as pool:
            inj_results = pool.map(inject_one_fil, inj_tasks, chunksize=1)
        all_injected = [item for sub in inj_results for item in sub]
        with open(os.path.join(sim_dir, "injected_truth.json"), "w") as f:
            json.dump(all_injected, f, indent=1)

        # Group pulses by sim_name
        pulses_by_sim = defaultdict(list)
        for item in all_injected:
            pulses_by_sim[item["sim_file"]].append(item)

        tx_tasks = [(sim_dir, j[0]) for j in sim_jobs]
        print(f"[{time.strftime('%H:%M:%S')}] Running TransientX in Docker ({len(tx_tasks)} files, 8 workers)...", flush=True)
        with ThreadPoolExecutor(max_workers=8) as ex:
            futs = [ex.submit(run_tx_docker, t) for t in tx_tasks]
            for i, fut in enumerate(as_completed(futs), 1):
                sn, rc, dt = fut.result()
                if i % 5 == 0 or i == len(tx_tasks) or rc != 0:
                    print(f"  TX [{i}/{len(tx_tasks)}] {sn} rc={rc} ({dt}s)", flush=True)
    else:
        all_injected = json.load(open(os.path.join(sim_dir, "injected_truth.json")))
        pulses_by_sim = defaultdict(list)
        for item in all_injected:
            pulses_by_sim[item["sim_file"]].append(item)

    # First parse partner (adjacent sibling) simulated .cands so primary adj_sidelobe files can see them in Stage 1!
    partner_sim_map = {}
    for sim_name, bg_file, _, plist, _ in sim_jobs:
        if "partner" in plist[0]["suite"]:
            _, evs = cluster_cands_for_sim(sim_dir, sim_name)
            b_sib = pipeline.beam_of(bg_file)
            partner_sim_map[bg_file] = [{**ev, "beam": b_sib} for ev in evs]

    # Evaluate primary sim files through Stage 1 -> Stage 4 + Old Baseline
    eval_tasks = []
    for sim_name, bg_file, _, plist, _ in sim_jobs:
        if "partner" in plist[0]["suite"]:
            continue
        adj_map = {}
        if plist[0].get("adj_beam_file") and plist[0]["adj_beam_file"] in partner_sim_map:
            afn = plist[0]["adj_beam_file"]
            adj_map[afn] = partner_sim_map[afn]
        eval_tasks.append((sim_dir, sim_name, pulses_by_sim[sim_name], sib_events_cache, atnf_list, coords, adj_map, False))

    print(f"[{time.strftime('%H:%M:%S')}] Evaluating Stages 1->4 + OldBaseline on {len(eval_tasks)} primary sim files...", flush=True)
    with Pool(12) as pool:
        eval_outs = pool.map(eval_sim_file_pipeline, eval_tasks)

    all_pulse_rows = []
    replot_tasks = []
    bg_fp_summary = []
    for sim_name, pr_list, rep_items, fp_cnt in eval_outs:
        all_pulse_rows.extend(pr_list)
        bg_fp_summary.append({"sim_file": sim_name, **fp_cnt})
        if rep_items:
            replot_tasks.append((sim_dir, sim_name, rep_items))

    # Run Stage 5 real replot_fil on ALL surviving S4 pulses!
    print(f"[{time.strftime('%H:%M:%S')}] Running Stage 5 replot_fil on {len(replot_tasks)} files...", flush=True)
    replot_map = {}
    with ThreadPoolExecutor(max_workers=6) as ex:
        for sim_name, by_pid in ex.map(run_replot_for_sim, replot_tasks):
            replot_map.update(by_pid)

    for r in all_pulse_rows:
        if r["pass_s4"] == 1:
            dm_r, w_r, snr_r = replot_map.get(r["pid"], (-1.0, -1.0, -1.0))
            r["s5_replot_dm"] = round(dm_r, 1)
            r["s5_replot_w_ms"] = round(w_r, 1)
            r["s5_replot_snr"] = round(snr_r, 1)
            # Formal Stage 5 criterion: physical width 50-600 ms, dm >= 20 (or within tolerance for DM=50 -> >=20), snr >= 6.5
            s5_ok = (50.0 <= w_r <= 600.0) and (dm_r >= 20.0) and (snr_r >= 6.5)
            r["pass_s5"] = int(s5_ok)
            if s5_ok:
                r["first_drop_stage"] = "NONE"
                r["drop_reason"] = "RECOVERED"
            else:
                r["first_drop_stage"] = "S5"
                r["drop_reason"] = f"REPLOT_FAIL(dm={dm_r:.1f},w={w_r:.1f},snr={snr_r:.1f})"

    all_pulse_rows.sort(key=lambda x: x["pid"])
    out_tsv = os.path.join(sim_dir, "injection_per_pulse_v2.tsv")
    cols = [
        "pid", "suite", "morphology", "stratum", "pointing", "bg_file", "sim_file",
        "t_arr_s", "straddles_20s", "dm_inj", "width_inj_ms", "snr_inj", "q0", "ngood",
        "n_active_ch", "s_peak_jy", "fluence_jy_ms", "adj_gain",
        "pass_tx", "pass_s1", "pass_s2", "pass_s3", "pass_s3b", "pass_s4", "pass_s5",
        "first_drop_stage", "drop_reason", "det_t_s", "det_dm", "det_w_ms", "det_snr",
        "s2_best_dm", "s2_sbest", "s2_n_sb", "s3_max_sib", "s3b_red",
        "s5_replot_dm", "s5_replot_w_ms", "s5_replot_snr", "pass_old_baseline",
    ]
    with open(out_tsv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols, delimiter="\t", extrasaction="ignore")
        w.writeheader()
        w.writerows(all_pulse_rows)

    with open(os.path.join(sim_dir, "bg_fp_counts.json"), "w") as f:
        json.dump(bg_fp_summary, f, indent=2)

    # Also evaluate the 15 UN-INJECTED real background files for real false-positive counts (Old vs New)
    if args.mode == "full":
        bg15_tasks = [
            (sim_dir, bg["file"], [], sib_events_cache, atnf_list, coords, {}, True)
            for bg in bg_rows
        ]
        # Attach dummy pulses[0]['bg_file'] workaround via file argument directly: wait - eval_sim_file_pipeline reads pulses[0]['bg_file'] if pulses else sim_name! Works cleanly!
        # Wait: for bg_only_mode, eval_sim_file_pipeline uses sim_name as bg_file and looks up sib_events_cache[sim_name]!
        with Pool(12) as pool:
            bg15_outs = pool.map(eval_sim_file_pipeline, bg15_tasks)
        real_bg_fp = []
        for fn, _, _, fp_cnt in bg15_outs:
            row_bg = next(b for b in bg_rows if b["file"] == fn)
            real_bg_fp.append({"file": fn, "stratum": row_bg["stratum"], **fp_cnt})
        with open(os.path.join(sim_dir, "real_bg15_fp.json"), "w") as f:
            json.dump(real_bg_fp, f, indent=2)

    # Clean up copied .fil files unless --keep-fil is set
    if not args.keep_fil:
        for p in glob.glob(os.path.join(sim_dir, "*.fil")):
            try:
                os.remove(p)
            except OSError:
                pass

    n = len(all_pulse_rows)
    print(f"\n[{time.strftime('%H:%M:%S')}] === {args.mode.upper()} DONE in {time.time() - t_start:.1f}s ({n} pulses) ===")
    for k in ["pass_tx", "pass_s1", "pass_s2", "pass_s3", "pass_s3b", "pass_s4", "pass_s5", "pass_old_baseline"]:
        cnt = sum(r[k] for r in all_pulse_rows)
        print(f"  {k:18s}: {cnt:4d}/{n} ({100.0*cnt/n:5.1f}%)")


if __name__ == "__main__":
    main()
