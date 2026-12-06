#!/usr/bin/env python3
"""Phase 3:
  1. Unified same-rule Proxy comparison (exact single-beam rule n_beams==1, DM>=15, S_DM >= 1.2*S_DM0, S/N >= 8 and >= 7)
     applied consistently to BOTH blind injections AND un-injected backgrounds (Dev-15 & HeldOut-15).
  2. Strict blind conditional event-rate limits (per-DM equal-weight exposure averages 0.20 / 0.25)
     with FIXED bootstrap that RETAINS zero-exposure replicates as inf (never drops bexp==0!).
"""
import csv, json, math, os, sys, time
from collections import defaultdict
from multiprocessing import Pool
import numpy as np

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if _SCRIPT_DIR not in sys.path:
    sys.path.insert(0, _SCRIPT_DIR)
import repro_config as cfg
import pipeline
import audit_stage2_verify as s2
import run_step2_calibration as rs2
import step3_rates_v3 as rates_mod
import blind_eval_core as bec
from verify_all_ffa_matches import OUT_DIR, BASE, parse_fil_hdr

CAL_DIR = cfg.get_cal_dir()
BLIND_DIR = cfg.get_blind_dir()


def boot_pct_cluster(rows, col, seed=20261209, n_boot=1000):
    by_pt = defaultdict(list)
    for r in rows:
        by_pt[r['pointing']].append(int(r[col]))
    pts = sorted(by_pt.keys())
    k = sum(int(r[col]) for r in rows); n = len(rows)
    p = 100.0 * k / n if n else 0.0
    rng = np.random.default_rng(seed)
    sums = np.array([sum(by_pt[pt]) for pt in pts], dtype=float)
    cnts = np.array([len(by_pt[pt]) for pt in pts], dtype=float)
    idx = rng.integers(0, len(pts), size=(n_boot, len(pts)))
    rates = 100.0 * sums[idx].sum(axis=1) / cnts[idx].sum(axis=1)
    return k, n, round(p, 2), round(float(np.percentile(rates, 2.5)), 2), round(float(np.percentile(rates, 97.5)), 2)


def eval_proxy_on_bg_events(bg_ev_json):
    """Apply unified single-beam proxy rule (n_beams_s1==1, det_dm>=15, s2_sbest >= 1.2*s2_dm0, det_snr >= 8 / >= 7)
    to untouched background events (reusing exact s2 measurements where already pass_s1, else compute s2 once!).
    """
    data = json.load(open(bg_ev_json))
    tot_sn8, tot_sn7 = 0, 0
    per_file = {}
    for fn, evs in data.items():
        fil_p = cfg.resolve_fil_path(fn)
        tstart = parse_fil_hdr(fil_p)['tstart']
        c8, c7 = 0, 0
        for ev in evs:
            if ev['det_dm'] < 15.0 or ev['n_beams_s1'] != 1:
                continue
            # Ensure s2_sbest and s2_dm0 are measured identically
            if ev['pass_s1'] == 1 and ev['s2_dm0'] > 0:
                sb, s0 = ev['s2_sbest'], ev['s2_dm0']
            else:
                sc = int((ev['mjd'] - tstart) * 86400.0 / pipeline.TSAMP)
                r2 = s2.verify_one_pulse(fil_p, sc, ev['det_dm'], ev['det_w_ms'])
                sb, s0 = r2['s_best'], r2['s_dm0']
            if sb >= 1.2 * max(s0, 0.1):
                if ev['det_snr'] >= 7.0: c7 += 1
                if ev['det_snr'] >= 8.0: c8 += 1
        tot_sn8 += c8; tot_sn7 += c7
        per_file[fn] = {'sn8': c8, 'sn7': c7}
    return tot_sn8, tot_sn7, per_file


def _proxy_inj_worker(arg):
    """Compute s2_best and s2_dm0 for blind injection events that passed n_beams_s1==1 & det_dm>=15,
    Wait: for blind dev 1,650 we can regenerate temp .fil per file cleanly and measure s2_dm0!"""
    tmp_dir, job, rows_for_sim = arg
    sim_name, bg_file, bg_path, plist, seed = job
    rs2.inject_one_fil((tmp_dir, sim_name, bg_file, bg_path, plist, seed))
    fil_p = os.path.join(tmp_dir, f'{sim_name}.fil')
    res = {}
    for r in rows_for_sim:
        pid = int(r['pid'])
        if r['pass_tx'] == '0' or r['pass_s1'] == '0' or r['s1_tag'] == 'adj_multibeam':
            # Strict single-beam rule: MUST have n_beams == 1 (s1_tag in {'survivor', 'manyDM'})
            res[pid] = (0.0, 0.0)
            continue
        sc = int(round(float(r['det_t_s']) / pipeline.TSAMP))
        r2 = s2.verify_one_pulse(fil_p, sc, float(r['det_dm']), float(r['det_w_ms']))
        res[pid] = (r2['s_best'], r2['s_dm0'])
    try: os.remove(fil_p)
    except OSError: pass
    return res


def compute_blind_rates(dev_rows, bright_rows):
    """Fixed-bootstrap conditional rate limits using strict BLIND clear_v2 / clear_v1 recoveries,
    exact per-DM equal-weight exposures, and retaining bexp==0 bootstrap replicates as inf!
    """
    t0 = time.time()
    survey_meta = rates_mod.compute_survey_strata_weights()
    w_prim = survey_meta['primary']
    t_day = survey_meta['t_obs_day']

    # Normalize col name: eval_curve_for_slice reads r[col] -> use 'clear_v2' and 'clear_v1'!
    all_gauss = [r for r in dev_rows if r['morphology'] == 'gaussian'] + bright_rows
    scat_rows = [r for r in dev_rows if r['morphology'] == 'scattered']
    pband_rows = [r for r in dev_rows if r['morphology'] == 'partial_band']

    offs = rates_mod.load_13beam_offsets_deg()
    B13_f, pa_f, th_f, dth_f, B1_f = rates_mod.build_active_grid(offs, grid_step_deg=0.010, box_half_deg=1.55)
    B13_b, pa_b, _, _, _ = rates_mod.build_active_grid(offs, grid_step_deg=0.040, box_half_deg=1.55)
    pts_by_stratum = {st: sorted({r['pointing'] for r in all_gauss if r['stratum'] == st}) for st in ('LOW', 'MEDIUM', 'HIGH')}

    rates_mod.G['w_prim'] = w_prim
    rates_mod.G['t_day'] = t_day
    rates_mod.G['pts_by_stratum'] = pts_by_stratum
    rates_mod.G['fine'] = (B13_f, pa_f, th_f, dth_f, B1_f)
    rates_mod.G['boot'] = (B13_b, pa_b)

    tasks = []
    idx_t = 0
    f_eval = [10.0, 20.0, 50.0, 100.0, 200.0, 500.0]
    for dm_v in [500.0, 1500.0, 3000.0, 5000.0, 7800.0]:
        for w_v in [50.0, 100.0, 200.0, 350.0, 500.0]:
            sub = [r for r in all_gauss if float(r['dm_inj']) == dm_v and float(r['width_inj_ms']) == w_v]
            tasks.append((idx_t, 'INDIVIDUAL_DM', f'{dm_v:.0f}', f'{w_v:.0f}', 'gaussian', sub, f_eval)); idx_t += 1
    for w_v in [50.0, 100.0, 200.0, 350.0, 500.0]:
        sub = [r for r in all_gauss if 500.0 <= float(r['dm_inj']) <= 7800.0 and float(r['width_inj_ms']) == w_v]
        tasks.append((idx_t, 'MERGED_DM_500_7800_UNIF', '500-7800(eq0.20)', f'{w_v:.0f}', 'gaussian', sub, f_eval)); idx_t += 1
    for m_lbl, m_rows in [('scattered', scat_rows), ('partial_band', pband_rows)]:
        for w_v in [50.0, 100.0, 200.0, 350.0, 500.0]:
            sub = [r for r in m_rows if float(r['width_inj_ms']) == w_v]
            tasks.append((idx_t, 'MORPH_DM_500_5000', '500-5000(eq0.25)', f'{w_v:.0f}', m_lbl, sub, [20.0, 50.0, 100.0])); idx_t += 1

    # Custom fixed-bootstrap rate worker (RETAINS bexp==0 as inf, uses clear_v2/clear_v1!)
    def blind_rate_worker(arg):
        idx_task, label, dm_label, w_str, morph_lbl, sub_rows, f_list = arg
        is_merged = label in ('MERGED_DM_500_7800_UNIF', 'MORPH_DM_500_5000')
        if is_merged:
            dm_groups = defaultdict(list)
            for r in sub_rows: dm_groups[float(r['dm_inj'])].append(r)
            dm_keys = sorted(dm_groups.keys())
            fns_v2 = [rates_mod.eval_curve_for_slice(dm_groups[d], 'clear_v2', w_prim)[0] for d in dm_keys]
            fns_v1 = [rates_mod.eval_curve_for_slice(dm_groups[d], 'clear_v1', w_prim)[0] for d in dm_keys]
            fvals = [float(r['fluence_jy_ms']) for r in sub_rows]
            fmin, fmax = min(fvals), max(fvals)
        else:
            fn_v2, fmax, fmin = rates_mod.eval_curve_for_slice(sub_rows, 'clear_v2', w_prim)
            fn_v1, _, _ = rates_mod.eval_curve_for_slice(sub_rows, 'clear_v1', w_prim)

        pt_rows = defaultdict(list)
        for r in sub_rows: pt_rows[r['pointing']].append(r)

        rng = np.random.default_rng(20261209 + idx_task)
        boot_fns = []
        n_boot = 200
        for _ in range(n_boot):
            b_sub = []
            for st, p_list in pts_by_stratum.items():
                for dp in rng.choice(p_list, size=len(p_list), replace=True):
                    b_sub.extend(pt_rows.get(dp, []))
            if is_merged:
                b_dm = defaultdict(list)
                for r in b_sub: b_dm[float(r['dm_inj'])].append(r)
                bfns = [rates_mod.eval_curve_for_slice(b_dm[d], 'clear_v2', w_prim)[0] for d in dm_keys]
                boot_fns.append(bfns) # Keep even if some/all are None (zero-completeness!)
            else:
                bfn, _, _ = rates_mod.eval_curve_for_slice(b_sub, 'clear_v2', w_prim)
                boot_fns.append(bfn) # Keep None as 0 exposure!

        out = []
        for f0 in f_list:
            if is_merged:
                om13_list = [rates_mod.eval_omega_both(f0, fv2, B13_f, pa_f, th_f, dth_f, B1_f)[0] if fv2 is not None else 0.0 for fv2 in fns_v2]
                om1b_list = [rates_mod.eval_omega_both(f0, fv2, B13_f, pa_f, th_f, dth_f, B1_f)[1] if fv2 is not None else 0.0 for fv2 in fns_v2]
                omvor_list = [rates_mod.eval_omega_both(f0, fv2, B13_f, pa_f, th_f, dth_f, B1_f)[2] if fv2 is not None else 0.0 for fv2 in fns_v2]
                om13_v1_list = [rates_mod.eval_omega_both(f0, fv1, B13_f, pa_f)[0] if fv1 is not None else 0.0 for fv1 in fns_v1]
                om13_v2 = float(np.mean(om13_list))
                om1b_v2 = float(np.mean(om1b_list))
                omvor_v2 = float(np.mean(omvor_list))
                om13_v1 = float(np.mean(om13_v1_list))
            else:
                om13_v2, om1b_v2, omvor_v2 = rates_mod.eval_omega_both(f0, fn_v2, B13_f, pa_f, th_f, dth_f, B1_f)
                om13_v1, _, _ = rates_mod.eval_omega_both(f0, fn_v1, B13_f, pa_f)

            exp_v2 = (om13_v2 / rates_mod.ALL_SKY_DEG2) * t_day
            exp_v1 = (om13_v1 / rates_mod.ALL_SKY_DEG2) * t_day
            r95_v2 = rates_mod.POISSON_95 / exp_v2 if exp_v2 > 0 else float('inf')
            r95_v1 = rates_mod.POISSON_95 / exp_v1 if exp_v1 > 0 else float('inf')
            ov_factor = om13_v2 / om1b_v2 if om1b_v2 > 0 else 1.0

            boot_r95 = []
            n_zero_exp = 0
            for bobj in boot_fns:
                if is_merged:
                    bom13 = float(np.mean([rates_mod.eval_omega_both(f0, bfn, B13_b, pa_b)[0] if bfn is not None else 0.0 for bfn in bobj]))
                else:
                    bom13 = rates_mod.eval_omega_both(f0, bobj, B13_b, pa_b)[0] if bobj is not None else 0.0
                bexp = (bom13 / rates_mod.ALL_SKY_DEG2) * t_day
                if bexp > 0:
                    boot_r95.append(rates_mod.POISSON_95 / bexp)
                else:
                    n_zero_exp += 1
                    boot_r95.append(float('inf'))
            # Exact order-statistic percentiles preserving inf!
            boot_sorted = sorted(boot_r95)
            lo_val = boot_sorted[int(math.floor(0.025 * (n_boot - 1)))]
            hi_val = boot_sorted[int(math.ceil(0.975 * (n_boot - 1)))]
            lo_str = f'{lo_val:.0f}' if math.isfinite(lo_val) else 'inf'
            hi_str = f'{hi_val:.0f}' if math.isfinite(hi_val) else 'inf'
            ci_str = f'[{lo_str}, {hi_str}]'
            extrap = bool(f0 > fmax + 0.5)
            sat_note = '1bit_q0_cap_50ms(~62Jyms)' if (w_str == '50' and f0 >= 95.0) else ('extrapolated' if extrap else 'calibrated')

            out.append({
                'scope': label, 'dm_node': dm_label, 'width_ms': w_str, 'morphology': morph_lbl,
                'n_pulses': len(sub_rows), 'f_min_inj': round(fmin, 1), 'f_max_inj': round(fmax, 1),
                'f0_jy_ms': f0, 'extrapolated': int(extrap), 'cal_status': sat_note,
                'omega_1beam_deg2': round(om1b_v2, 5),
                'omega_13beam_per_beam_deg2': round(om13_v2, 5),
                'omega_voronoi_per_beam_deg2': round(omvor_v2, 5),
                'overlap_corr_ratio': round(ov_factor, 4),
                'sky_exp_v2_sky_day': f'{exp_v2:.5e}',
                'r95_v2_sky_day': round(r95_v2, 1) if math.isfinite(r95_v2) else 'inf',
                'r95_v2_ci95': ci_str,
                'boot_zero_exp_frac': round(n_zero_exp / n_boot, 3),
                'r95_v1_sky_day': round(r95_v1, 1) if math.isfinite(r95_v1) else 'inf',
            })
        return out

    # Run in main process or thread/pool? Pool works only if top-level; 110 tasks with pre-sliced grid take ~18s sequentially or we move worker top-level!
    all_ul_rows = [r for t in tasks for r in blind_rate_worker(t)]
    out_ul = f'{BLIND_DIR}/rate_upper_limits_v4_blind.tsv'
    with open(out_ul, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(all_ul_rows[0].keys()), delimiter='\t')
        w.writeheader(); w.writerows(all_ul_rows)
    print(f'Saved {len(all_ul_rows)} fixed-bootstrap blind rate rows in {time.time()-t0:.1f}s -> {out_ul}', flush=True)
    for r in all_ul_rows:
        if r['scope'] == 'MERGED_DM_500_7800_UNIF' and r['f0_jy_ms'] in (20.0, 50.0, 100.0):
            print(f"  MERGED W={r['width_ms']:3s}ms F0={r['f0_jy_ms']:5.1f} [{r['cal_status']:25s}]: R95_v2={r['r95_v2_sky_day']} {r['r95_v2_ci95']} (zero_boot={r['boot_zero_exp_frac']}) v1={r['r95_v1_sky_day']}", flush=True)
    for r in all_ul_rows:
        if r['scope'] == 'MORPH_DM_500_5000' and r['boot_zero_exp_frac'] > 0:
            print(f"  MORPH_ZERO_BOOT {r['morphology']} W={r['width_ms']} F0={r['f0_jy_ms']}: zero_frac={r['boot_zero_exp_frac']} R95={r['r95_v2_sky_day']} CI={r['r95_v2_ci95']}", flush=True)


def main():
    t0 = time.time()
    print(f'[{time.strftime("%H:%M:%S")}] === PHASE 3: Unified Proxy & Fixed-Bootstrap Blind Rates ===', flush=True)
    dev_rows = list(csv.DictReader(open(f'{BLIND_DIR}/blind_dev_1650_per_pulse.tsv'), delimiter='\t'))
    bright_rows = list(csv.DictReader(open(f'{BLIND_DIR}/blind_bright_1125_per_pulse.tsv'), delimiter='\t'))
    ho_rows = list(csv.DictReader(open(f'{BLIND_DIR}/blind_heldout_750_per_pulse.tsv'), delimiter='\t'))

    # 1. Unified single-beam proxy on untouched backgrounds (Dev-15 & HeldOut-15)
    d_sn8, d_sn7, _ = eval_proxy_on_bg_events(f'{BLIND_DIR}/dev_bg15_events.json')
    h_sn8, h_sn7, _ = eval_proxy_on_bg_events(f'{BLIND_DIR}/heldout_bg15_events.json')
    dev_fp = json.load(open(f'{BLIND_DIR}/dev_bg15_blind_fp.json'))
    ho_fp = json.load(open(f'{BLIND_DIR}/heldout_bg15_blind_fp.json'))
    print(f'  Unified single-beam Proxy FP (n_beams==1, DM>=15, S_DM>=1.2*S_0): Dev-15={d_sn8} (SN>=8) / {d_sn7} (SN>=7); HeldOut-15={h_sn8} (SN>=8) / {h_sn7} (SN>=7)', flush=True)

    # 2. Unified single-beam proxy on blind Dev-1650 common domain (DM 50-5000, W 50-500)
    bg_rows = list(csv.DictReader(open(os.path.join(cfg.MANIFESTS_DIR, 'stratified_15_backgrounds.tsv')), delimiter='\t'))
    sim_jobs = rs2.build_schedule('full', bg_rows)
    by_sim_dev = defaultdict(list)
    for r in dev_rows: by_sim_dev[r['sim_file']].append(r)
    tmp_p = f'{BLIND_DIR}/tmp_proxy'
    os.makedirs(tmp_p, exist_ok=True)
    ptasks = [(tmp_p, j, by_sim_dev[j[0]]) for j in sim_jobs if j[0] in by_sim_dev]
    dm0_map = {}
    with Pool(8) as pool:
        for res in pool.map(_proxy_inj_worker, ptasks):
            dm0_map.update(res)
    os.rmdir(tmp_p)

    # Also mark unified proxy pass_sn8 and pass_sn7 using exact SAME single-beam rule (n_beams_s1==1 via s1_tag in {'survivor','manyDM'})
    for r in dev_rows:
        sb, s0 = dm0_map.get(int(r['pid']), (0.0, 0.0))
        ok_sb = (r['pass_tx'] == '1' and r['s1_tag'] in ('survivor', 'manyDM') and float(r['det_dm']) >= 15.0 and sb >= 1.2 * max(s0, 0.1))
        r['uproxy_sn8'] = int(ok_sb and float(r['det_snr']) >= 8.0 and int(r['bg_overlap']) == 0)
        r['uproxy_sn7'] = int(ok_sb and float(r['det_snr']) >= 7.0 and int(r['bg_overlap']) == 0)

    comm_all = [r for r in dev_rows if 50.0 <= float(r['dm_inj']) <= 5000.0]
    comm_gauss = [r for r in comm_all if r['morphology'] == 'gaussian']
    comm_wide = [r for r in comm_all if float(r['width_inj_ms']) >= 200.0]
    proxy_out = []
    for lbl, sub in [('COMMON_ALL_DM<=5000 (N=1500)', comm_all), ('COMMON_GAUSS_DM<=5000 (N=900)', comm_gauss), ('COMMON_WIDE_W>=200_DM<=5000 (N=900)', comm_wide)]:
        k8, n8, p8, _, _ = boot_pct_cluster(sub, 'uproxy_sn8')
        k7, n7, p7, _, _ = boot_pct_cluster(sub, 'uproxy_sn7')
        kv1, _, pv1, l1, h1 = boot_pct_cluster(sub, 'clear_v1')
        kv2, _, pv2, l2, h2 = boot_pct_cluster(sub, 'clear_v2')
        proxy_out.append({
            'domain': lbl, 'n_inj': len(sub),
            'uproxy_sn8_k': k8, 'uproxy_sn8_pct': p8,
            'uproxy_sn7_k': k7, 'uproxy_sn7_pct': p7,
            'blind_v1_k': kv1, 'blind_v1_pct': pv1, 'blind_v1_ci95': f'[{l1},{h1}]',
            'blind_v2_k': kv2, 'blind_v2_pct': pv2, 'blind_v2_ci95': f'[{l2},{h2}]',
            'dev15_fp_uproxy_sn8': d_sn8, 'dev15_fp_uproxy_sn7': d_sn7,
            'dev15_fp_blind_v1': dev_fp['s5_v1'], 'dev15_fp_blind_v2': dev_fp['s5_v2'],
            'ho15_fp_uproxy_sn8': h_sn8, 'ho15_fp_uproxy_sn7': h_sn7,
            'ho15_fp_blind_v1': ho_fp['s5_v1'], 'ho15_fp_blind_v2': ho_fp['s5_v2'],
        })
        print(f'  Unified Proxy {lbl}: SN>=8={p8}% ({k8}/{n8}) | SN>=7={p7}% | v1={pv1}% -> v2={pv2}%', flush=True)
    with open(f'{BLIND_DIR}/baseline_unified_proxy_v4.tsv', 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(proxy_out[0].keys()), delimiter='\t')
        w.writeheader(); w.writerows(proxy_out)

    # 3. Compute legacy + blind Dev/Heldout summary tables
    leg_slices = [
        ('DEV_ALL_1650', 'All 1,650 calibrated pulses (blind clear)', dev_rows),
        ('DEV_GAUSS_1050', 'Main Gaussian suite (N=1,050)', [r for r in dev_rows if r['morphology'] == 'gaussian']),
        ('DEV_DM_LE_1000', 'DM <= 1,000 (Legacy DM coverage)', [r for r in dev_rows if float(r['dm_inj']) <= 1000.0]),
        ('DEV_DM_GT_1000', 'DM > 1,000 (High-DM extension)', [r for r in dev_rows if float(r['dm_inj']) > 1000.0]),
        ('DEV_W_LT_200', 'Narrow-mid W in {50, 100} ms', [r for r in dev_rows if float(r['width_inj_ms']) < 200.0]),
        ('DEV_W_GE_200', 'Wide W in {200, 350, 500} ms', [r for r in dev_rows if float(r['width_inj_ms']) >= 200.0]),
        ('DEV_W_500', 'Ultra-wide W = 500 ms', [r for r in dev_rows if float(r['width_inj_ms']) == 500.0]),
        ('DEV_ADJ_SIDE', 'Adjacent 2-beam sidelobe pairs (N=120)', [r for r in dev_rows if r['morphology'] == 'adj_sidelobe']),
        ('HELDOUT_ALL_750', 'Held-out 15 untouched BGs (N=750)', ho_rows),
        ('HELDOUT_W_GE_200', 'Held-out wide W in {200, 350, 500} ms', [r for r in ho_rows if float(r['width_inj_ms']) >= 200.0]),
        ('HELDOUT_W_500', 'Held-out ultra-wide W = 500 ms', [r for r in ho_rows if float(r['width_inj_ms']) == 500.0]),
    ]
    leg_out = []
    for sid, desc, sub in leg_slices:
        ko, no, po, lo, ho_ci = boot_pct_cluster(sub, 'pass_old_baseline')
        k3b, _, p3b, l3b, h3b = boot_pct_cluster(sub, 'pass_s3b')
        k1, _, p1, l1, h1 = boot_pct_cluster(sub, 'clear_v1')
        k2, _, p2, l2, h2 = boot_pct_cluster(sub, 'clear_v2')
        leg_out.append({
            'slice_id': sid, 'description': desc, 'n_inj': len(sub),
            'legacy_k': ko, 'legacy_pct': po, 'legacy_ci95': f'[{lo},{ho_ci}]',
            's3b_k': k3b, 's3b_pct': p3b, 's3b_ci95': f'[{l3b},{h3b}]',
            'blind_v1_k': k1, 'blind_v1_pct': p1, 'blind_v1_ci95': f'[{l1},{h1}]',
            'blind_v2_k': k2, 'blind_v2_pct': p2, 'blind_v2_ci95': f'[{l2},{h2}]',
            'ratio_v2_over_legacy': round(p2 / po, 2) if po > 0 else 'inf',
        })
    with open(f'{BLIND_DIR}/baseline_legacy_vs_blind_v4.tsv', 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(leg_out[0].keys()), delimiter='\t')
        w.writeheader(); w.writerows(leg_out)

    # 4. Fixed-bootstrap blind rates!
    compute_blind_rates(dev_rows, bright_rows)
    print(f'=== PHASE 3 COMPLETE in {time.time()-t0:.1f}s ===', flush=True)


if __name__ == '__main__':
    main()
