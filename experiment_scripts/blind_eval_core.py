#!/usr/bin/env python3
"""Zero-truth-leakage blind evaluation core for PMPS 50-500 ms wide single-pulse search."""
import csv, glob, json, math, os, re, shutil, struct, subprocess, sys, time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
import numpy as np

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if _SCRIPT_DIR not in sys.path:
    sys.path.insert(0, _SCRIPT_DIR)
import repro_config as cfg
import pipeline
import audit_stage1_pool as s1
import audit_stage2_verify as s2
import audit_stage2b_multibeam as s2b
import audit_stage3b_wide_clean as s3b
import run_step2_calibration as rs2
from verify_all_ffa_matches import OUT_DIR, BASE, parse_fil_hdr, beam_char, read_fil_ds, dedisperse_arr

K_DM_S = 4148.808 * (1231.5 ** -2 - 1516.5 ** -2)


_CANDS_INDEX_CACHE = {}


def _get_cands_index(root_dir):
    if root_dir not in _CANDS_INDEX_CACHE:
        idx = {}
        if os.path.isdir(root_dir):
            for fn in os.listdir(root_dir):
                if fn.endswith('.cands') and len(fn) >= 12:
                    idx.setdefault(fn[:12], os.path.join(root_dir, fn))
        _CANDS_INDEX_CACHE[root_dir] = idx
    return _CANDS_INDEX_CACHE[root_dir]


def get_sibling_events_for_bg(bg_file, cands_roots=None):
    """Load un-injected sibling-beam clustered events for a pointing (used only by Stage 1 pooling)."""
    pt = bg_file[:10]
    b_main = pipeline.beam_of(bg_file)
    if cands_roots is None:
        cands_roots = [cfg.get_cands_root()]
    sib_map = {}
    for ob in range(1, 14):
        if ob == b_main:
            continue
        ob_fn = f'{pt}{beam_char(ob)}1'
        cf = None
        for rt in cands_roots:
            cf = _get_cands_index(rt).get(ob_fn)
            if cf:
                break
        if cf is None:
            continue
        raw_cands = []
        with open(cf) as f:
            for line in f:
                if line.startswith('#') or not line.strip():
                    continue
                ps = line.split()
                if len(ps) < 6:
                    continue
                try:
                    raw_cands.append((int(ps[0]), float(ps[2]), float(ps[3]), float(ps[4]), float(ps[5]), line.strip()))
                except ValueError:
                    continue
        if not raw_cands:
            sib_map[ob_fn] = []
            continue
        raw_cands.sort(key=lambda x: x[1])
        evs = []
        cur = [raw_cands[0]]
        for c in raw_cands[1:]:
            if (c[1] - cur[-1][1]) * 86400.0 <= 1.0:
                cur.append(c)
            else:
                pk = max(cur, key=lambda x: x[4])
                evs.append({'mjd': pk[1], 'dm': pk[2], 'width_ms': pk[3], 'snr': pk[4],
                            'dm_hits': len({round(x[2], 1) for x in cur})})
                cur = [c]
        pk = max(cur, key=lambda x: x[4])
        evs.append({'mjd': pk[1], 'dm': pk[2], 'width_ms': pk[3], 'snr': pk[4],
                    'dm_hits': len({round(x[2], 1) for x in cur})})
        sib_map[ob_fn] = evs
    return sib_map


def parse_raw_and_cluster_blind(sim_dir, sim_name):
    return rs2.cluster_cands_for_sim(sim_dir, sim_name)


def run_blind_stage1_to_stage4(fil_path, bg_file, sim_dir, sim_name, sib_events_cache,
                               atnf_list, coords, partner_events=None):
    """Run completely blind Stage 1 -> Stage 4 (v1 & v2) on ALL TransientX events in fil_path."""
    hdr = parse_fil_hdr(fil_path)
    tstart = hdr['tstart']
    pt = bg_file[:10]
    b_main = pipeline.beam_of(bg_file)

    n_raw_cands, events = parse_raw_and_cluster_blind(sim_dir, sim_name)
    for idx, ev in enumerate(events):
        ev['ev_id'] = idx
        ev['t_det_s'] = (ev['mjd'] - tstart) * 86400.0

    pt_events = []
    for ev in events:
        pt_events.append({**ev, 'beam': b_main, 'is_sim': True})
    for ob in range(1, 14):
        if ob == b_main:
            continue
        ob_fn = f'{pt}{beam_char(ob)}1'
        if partner_events and ob_fn in partner_events:
            evs_ob = partner_events[ob_fn]
        else:
            evs_ob = sib_events_cache.get(ob_fn, [])
        for sev in evs_ob:
            pt_events.append({**sev, 'beam': ob, 'is_sim': False})

    by_bucket = defaultdict(list)
    for ev in pt_events:
        if ev['dm'] < 15.0:
            continue
        by_bucket[round(ev['mjd'], 5)].append(ev)

    s1_map = {}
    for _, bevs in by_bucket.items():
        beams = sorted({e['beam'] for e in bevs})
        n_beams = len(beams)
        if n_beams == 1:
            for e in bevs:
                if e['is_sim']:
                    pool_tag = 'manyDM' if e['dm_hits'] >= 5 else 'survivor'
                    s1_map[e['ev_id']] = (True, pool_tag, n_beams)
        elif n_beams in (2, 3) and s1.is_connected(beams):
            best_e = max(bevs, key=lambda x: x['snr'])
            for e in bevs:
                if e['is_sim']:
                    if e is best_e:
                        s1_map[e['ev_id']] = (True, 'adj_multibeam', n_beams)
                    else:
                        s1_map[e['ev_id']] = (False, f'ADJ_LOST_TO_BEAM_{best_e["beam"]}', n_beams)
        else:
            for e in bevs:
                if e['is_sim']:
                    s1_map[e['ev_id']] = (False, f'MULTIBEAM_VETO_n{n_beams}', n_beams)

    ev_records = []
    s3b_surv_v1_pairs = []
    for ev in events:
        eid = ev['ev_id']
        mjd = ev['mjd']; dm0 = ev['dm']; w_ms = ev['width_ms']; snr_tx = ev['snr']
        s1_ok, s1_tag, n_beams = s1_map.get(eid, (False, 'LOW_DM<15' if dm0 < 15.0 else 'STAGE1_DROP', 1))

        old_s1_ok = (dm0 >= 10.0) and (s1_tag == 'survivor')
        pass_old = False
        if old_s1_ok:
            try:
                o_ver, _, _, _ = rs2.old_stage_dm_eval(fil_path, mjd, dm0, w_ms, tstart)
                pass_old = (o_ver == 'REAL')
            except ValueError:
                pass_old = False

        rec = {
            'ev_id': eid, 'mjd': mjd, 't_det_s': ev['t_det_s'],
            'det_dm': dm0, 'det_w_ms': w_ms, 'det_snr': snr_tx, 'dm_hits': ev['dm_hits'],
            'raw_line': ev['raw_line'],
            'pass_tx': 1, 'pass_s1': int(s1_ok), 's1_tag': s1_tag, 'n_beams_s1': n_beams,
            'pass_old': int(pass_old),
            'pass_s2': 0, 's2_verdict': 'S1_DROP', 's2_best_dm': -1.0, 's2_sbest': 0.0, 's2_dm0': 0.0, 's2_n_sb': 0,
            'pass_s3': 0, 's3_max_sib': 0.0,
            'pass_s3b': 0, 's3b_red': 0.0, 's3b_verdict': '',
            'pass_s4_v1': 0, 's4_v1_note': '',
            'pass_s4_v2': 0, 's4_v2_note': '', 's4_v2_max_z_dm': 0.0, 's4_v2_max_z_dm0': 0.0,
            's5_replot_dm': -1.0, 's5_replot_w_ms': -1.0, 's5_replot_snr': -1.0, 's5_replot_t_s': -1.0,
            's5_v2_w50_meas_ms': -1.0, 's5_v2_w10_meas_ms': -1.0, 's5_v2_prof_snr': -1.0,
            'pass_s5_v1': 0, 'pass_s5_v2': 0,
        }
        ev_records.append(rec)
        if not s1_ok:
            continue

        s_center = int((mjd - tstart) * 86400.0 / pipeline.TSAMP)
        r2 = s2.verify_one_pulse(fil_path, s_center, dm0, w_ms)
        rec['s2_verdict'] = r2['verdict']; rec['s2_best_dm'] = r2['best_dm']
        rec['s2_sbest'] = r2['s_best']; rec['s2_dm0'] = r2['s_dm0']; rec['s2_n_sb'] = r2['n_sb_pos']
        if r2['verdict'] != 'REAL_V2':
            continue
        rec['pass_s2'] = 1

        excl = {b_main} | s1.PARKES_ADJ.get(b_main, set())
        other_snrs = []
        for ob in range(13, 0, -1):
            if ob in excl:
                continue
            ob_fn = f'{pt}{beam_char(ob)}1'
            ob_path = cfg.resolve_fil_path(ob_fn)
            if not os.path.exists(ob_path):
                continue
            ohdr = parse_fil_hdr(ob_path)
            sn = s2b.check_beam_at_mjd(ob_path, ohdr['tstart'], mjd, r2['best_dm'], w_ms)
            if sn is not None:
                other_snrs.append(sn)
            if len(other_snrs) >= 3:
                break
        n_ge45 = sum(x > 4.5 for x in other_snrs)
        med_other = float(np.median(other_snrs)) if other_snrs else 0.0
        rec['s3_max_sib'] = round(max(other_snrs), 2) if other_snrs else 0.0
        if len(other_snrs) >= 2 and (n_ge45 >= 2 or med_other > 0.35 * r2['s_best']):
            continue
        rec['pass_s3'] = 1

        if w_ms >= 200.0:
            r3b = s3b.check_wide_20s(fil_path, s_center, r2['best_dm'], w_ms)
            rec['s3b_red'] = r3b['red']; rec['s3b_verdict'] = r3b['verdict']
            if r3b['verdict'] != 'WIDE_CLEAN':
                continue
        else:
            rec['s3b_red'] = 1.0; rec['s3b_verdict'] = 'NARROW_PASS'
        rec['pass_s3b'] = 1
        s3b_surv_v1_pairs.append((r2['best_dm'], r2['s_best']))

    if s3b_surv_v1_pairs:
        s4_absorbed_v1, s4_v1_note = rs2.eval_stage4_exact(fil_path, bg_file, s3b_surv_v1_pairs, atnf_list, coords)
    else:
        s4_absorbed_v1, s4_v1_note = False, 'NO_S3B'

    import step3_repro_v2 as s3r
    for rec in ev_records:
        if rec['pass_s3b'] == 0:
            continue
        rec['s4_v1_note'] = s4_v1_note
        rec['pass_s4_v1'] = 0 if s4_absorbed_v1 else 1
        ok_v2, note_v2, mz_dm, mz_dm0 = s3r.stage4_v2_single_pulse_veto(
            fil_path, bg_file, tstart, rec['mjd'], rec['s2_best_dm'], rec['s2_sbest'],
            rec['det_w_ms'], atnf_list, coords
        )
        rec['pass_s4_v2'] = int(ok_v2); rec['s4_v2_note'] = note_v2
        rec['s4_v2_max_z_dm'] = mz_dm; rec['s4_v2_max_z_dm0'] = mz_dm0

    return n_raw_cands, ev_records


def run_blind_replot_for_file(sim_dir, sim_name, fil_path, ev_records):
    """Run Docker replot_fil blindly on ALL Stage 4-v2 (or v1) survivors in one .fil."""
    s4_evs = [r for r in ev_records if r['pass_s4_v2'] == 1 or r['pass_s4_v1'] == 1]
    if not s4_evs:
        return
    candfile = os.path.join(sim_dir, f's4b_{sim_name}.cands')
    with open(candfile, 'w') as f:
        for r in s4_evs:
            f.write(r['raw_line'] + '\n')
    rep_out = os.path.join(sim_dir, f'repb_{sim_name}')
    shutil.rmtree(rep_out, ignore_errors=True)
    os.makedirs(rep_out, exist_ok=True)
    cname = f'repb_{os.getpid()}_{sim_name}'[:60]
    subprocess.run(['docker', 'rm', '-f', cname], capture_output=True)
    cmd = [
        'docker', 'run', '--rm', '--name', cname, '--user', cfg.get_docker_user(),
        '-w', '/replot_out',
        '-v', f'{os.path.realpath(sim_dir)}:/sim:ro',
        '-v', f'{os.path.dirname(os.path.realpath(fil_path))}:/filsrc:ro',
        '-v', f'{os.path.realpath(rep_out)}:/replot_out',
        cfg.get_docker_image(),
        'replot_fil', '-t', '4',
        '--candfile', f'/sim/s4b_{sim_name}.cands',
        '-f', f'/filsrc/{os.path.basename(os.path.realpath(fil_path))}',
        '--nw', '20',
    ]
    subprocess.run(cmd, capture_output=True, text=True, timeout=600)
    for p in glob.glob(os.path.join(rep_out, '*.png')):
        try: os.remove(p)
        except OSError: pass

    hdr = parse_fil_hdr(fil_path)
    tstart = hdr['tstart']
    rep_entries = []
    for cf in glob.glob(os.path.join(rep_out, '*_replot.cands')):
        for line in open(cf):
            ps = line.split()
            if len(ps) < 6:
                continue
            try:
                t_rel = (float(ps[2]) - tstart) * 86400.0
                rep_entries.append((t_rel, float(ps[3]), float(ps[4]), float(ps[5])))
            except ValueError:
                continue

    used_rep = set()
    for r in sorted(s4_evs, key=lambda x: -x['det_snr']):
        tol = max(1.5, 2.0 * r['det_w_ms'] / 1000.0)
        best = None
        for ri, (t_rel, dm_r, w_r, snr_r) in enumerate(rep_entries):
            if ri in used_rep:
                continue
            dt = abs(t_rel - r['t_det_s'])
            if dt <= tol and (best is None or dt < best[0]):
                best = (dt, ri, t_rel, dm_r, w_r, snr_r)
        if best is not None:
            _, ri, t_rel, dm_r, w_r, snr_r = best
            used_rep.add(ri)
            r['s5_replot_t_s'] = round(t_rel, 3)
            r['s5_replot_dm'] = round(dm_r, 1)
            r['s5_replot_w_ms'] = round(w_r, 1)
            r['s5_replot_snr'] = round(snr_r, 1)


def finalize_stage5_blind_w50(fil_path, ev_records):
    """Measure Stage 5-v2 W50_meas strictly centered on BLIND trigger/replot time (NEVER truth!)."""
    import step3_repro_v2 as s3r
    for r in ev_records:
        if r['pass_s4_v1'] == 0 and r['pass_s4_v2'] == 0:
            continue
        dm_r = r['s5_replot_dm']; w_r = r['s5_replot_w_ms']; snr_r = r['s5_replot_snr']
        r['pass_s5_v1'] = int(r['pass_s4_v1'] == 1 and (50.0 <= w_r <= 600.0) and (dm_r >= 20.0) and (snr_r >= 6.5))

        if r['pass_s4_v2'] == 1:
            t_blind = r['s5_replot_t_s'] if (r['s5_replot_t_s'] > 0 and dm_r >= 20.0) else r['t_det_s']
            dm_blind = dm_r if dm_r >= 20.0 else r['s2_best_dm']
            w50_m, w10_m, psnr_m = s3r.measure_profile_w50_ms(fil_path, t_blind, dm_blind, r['det_w_ms'])
            r['s5_v2_w50_meas_ms'] = w50_m
            r['s5_v2_w10_meas_ms'] = w10_m
            r['s5_v2_prof_snr'] = psnr_m
            r['pass_s5_v2'] = int((dm_r >= 20.0) and (snr_r >= 6.5) and (20.0 <= w50_m <= 600.0))


def strict_posthoc_truth_match(pulses, ev_records, untouched_bg_events=None):
    """Strictly post-hoc 1-to-1 match blind events to injected pulses AFTER Stage 5 completes."""
    def find_bg_overlap(ev_rec, stage_key):
        if not untouched_bg_events:
            return False
        for bev in untouched_bg_events:
            if bev.get(stage_key, 0) == 1 and abs(bev['t_det_s'] - ev_rec['t_det_s']) <= 1.5 and abs(bev['det_dm'] - ev_rec['det_dm']) <= max(50.0, 0.3 * max(bev['det_dm'], 1.0)):
                return True
        return False

    pairs = []
    for p in pulses:
        t_inj = float(p['t_arr_s'])
        dm_inj = float(p['dm_inj'])
        w_s = float(p['width_inj_ms']) / 1000.0
        mid_tol = max(0.50, 1.5 * w_s)
        dm_delay_tol = max(0.20, 1.5 * w_s, 0.25 * K_DM_S * dm_inj)
        for ev in ev_records:
            dm_eval = ev['s2_best_dm'] if ev['pass_s2'] else ev['det_dm']
            for dm_cand_chk in ({dm_eval, ev['det_dm']} - {-1.0}):
                d_dm = dm_cand_chk - dm_inj
                dt_high = ev['t_det_s'] - t_inj
                dt_mid = dt_high + 0.5 * K_DM_S * d_dm
                s_ddm = abs(K_DM_S * d_dm)
                if abs(dt_mid) <= mid_tol and s_ddm <= dm_delay_tol:
                    score = (ev['pass_s5_v2'] * 100 + ev['pass_s5_v1'] * 50 + ev['pass_s3b'] * 20 + ev['pass_s2'] * 10 + ev['pass_s1'] * 5,
                             -abs(dt_mid), -s_ddm, ev['det_snr'])
                    pairs.append((score, p['pid'], ev['ev_id']))
                    break

    pairs.sort(reverse=True)
    matched_p = {}
    used_ev = set()
    for score, pid, eid in pairs:
        if pid in matched_p or eid in used_ev:
            continue
        matched_p[pid] = eid
        used_ev.add(eid)

    ev_by_id = {e['ev_id']: e for e in ev_records}
    out_rows = []
    for p in pulses:
        pid = p['pid']
        eid = matched_p.get(pid)
        if eid is None:
            out_rows.append({
                **p,
                'pass_tx': 0, 'pass_s1': 0, 'pass_s2': 0, 'pass_s3': 0, 'pass_s3b': 0,
                'pass_s4_v1': 0, 'pass_s4_v2': 0, 'pass_s5_v1': 0, 'pass_s5_v2': 0,
                's1_tag': 'TX_MISS', 'n_beams_s1': 0,
                'pass_old_baseline': 0, 'bg_overlap': 0, 'clear_v1': 0, 'clear_v2': 0,
                'rescued_by': 'NONE', 'first_drop_v1': 'TX', 'first_drop_v2': 'TX', 'drop_reason': 'TX_MISSED_OR_DM_INCOMPAT',
                'det_t_s': -1.0, 'det_t_diff_s': -999.0, 'det_dm': -1.0, 'det_w_ms': -1.0, 'det_snr': -1.0,
                's2_best_dm': -1.0, 's2_sbest': 0.0, 's2_n_sb': 0, 's3_max_sib': 0.0, 's3b_red': 0.0,
                's5_replot_t_s': -1.0, 's5_replot_dm': -1.0, 's5_replot_w_ms': -1.0, 's5_replot_snr': -1.0,
                's5_v2_w50_meas_ms': -1.0, 's5_v2_w10_meas_ms': -1.0,
            })
            continue
        ev = ev_by_id[eid]
        ov_any = int(find_bg_overlap(ev, 'pass_tx'))
        cv1 = int(ev['pass_s5_v1'] == 1 and not find_bg_overlap(ev, 'pass_s5_v1'))
        cv2 = int(ev['pass_s5_v2'] == 1 and not find_bg_overlap(ev, 'pass_s5_v2'))

        if ev['pass_s5_v2'] == 1 and ev['pass_s5_v1'] == 0:
            s4_dropped = (ev['pass_s4_v1'] == 0)
            s5_dropped = (ev['pass_s4_v1'] == 1 and ev['pass_s5_v1'] == 0)
            if s4_dropped and ev['s5_replot_w_ms'] > 600.0:
                rescued_by = 'BOTH_S4_S5'
            elif s4_dropped:
                rescued_by = 'S4_ONLY'
            elif s5_dropped:
                rescued_by = 'S5_ONLY'
            else:
                rescued_by = 'OTHER'
        else:
            rescued_by = 'NONE'

        def first_drop(is_v2):
            if not ev['pass_s1']: return 'S1'
            if not ev['pass_s2']: return 'S2'
            if not ev['pass_s3']: return 'S3'
            if not ev['pass_s3b']: return 'S3b'
            if is_v2:
                if not ev['pass_s4_v2']: return 'S4'
                if not ev['pass_s5_v2']: return 'S5'
                return 'NONE'
            else:
                if not ev['pass_s4_v1']: return 'S4'
                if not ev['pass_s5_v1']: return 'S5'
                return 'NONE'

        d1 = first_drop(False); d2 = first_drop(True)
        d_reas = 'PASS' if d2 == 'NONE' else (
            ev['s1_tag'] if d2 == 'S1' else (
            ev['s2_verdict'] if d2 == 'S2' else (
            f'MULTIBEAM_SIB_{ev["s3_max_sib"]}' if d2 == 'S3' else (
            ev['s3b_verdict'] if d2 == 'S3b' else (
            ev['s4_v2_note'] if d2 == 'S4' else f'S5V2_FAIL(dm={ev["s5_replot_dm"]},w50={ev["s5_v2_w50_meas_ms"]},snr={ev["s5_replot_snr"]})')))))

        out_rows.append({
            **p,
            'pass_tx': 1, 'pass_s1': ev['pass_s1'], 'pass_s2': ev['pass_s2'], 'pass_s3': ev['pass_s3'],
            'pass_s3b': ev['pass_s3b'], 'pass_s4_v1': ev['pass_s4_v1'], 'pass_s4_v2': ev['pass_s4_v2'],
            'pass_s5_v1': ev['pass_s5_v1'], 'pass_s5_v2': ev['pass_s5_v2'],
            's1_tag': ev['s1_tag'], 'n_beams_s1': ev['n_beams_s1'],
            'pass_old_baseline': ev['pass_old'], 'bg_overlap': ov_any,
            'clear_v1': cv1, 'clear_v2': cv2, 'rescued_by': rescued_by,
            'first_drop_v1': d1, 'first_drop_v2': d2, 'drop_reason': d_reas,
            'det_t_s': round(ev['t_det_s'], 3),
            'det_t_diff_s': round(ev['t_det_s'] - float(p['t_arr_s']), 3),
            'det_dm': round(ev['det_dm'], 1), 'det_w_ms': round(ev['det_w_ms'], 1), 'det_snr': round(ev['det_snr'], 1),
            's2_best_dm': round(ev['s2_best_dm'], 1), 's2_sbest': round(ev['s2_sbest'], 2), 's2_n_sb': ev['s2_n_sb'],
            's3_max_sib': ev['s3_max_sib'], 's3b_red': round(ev['s3b_red'], 2),
            's5_replot_t_s': ev['s5_replot_t_s'], 's5_replot_dm': ev['s5_replot_dm'],
            's5_replot_w_ms': ev['s5_replot_w_ms'], 's5_replot_snr': ev['s5_replot_snr'],
            's5_v2_w50_meas_ms': ev['s5_v2_w50_meas_ms'], 's5_v2_w10_meas_ms': ev['s5_v2_w10_meas_ms'],
        })
    return out_rows

def match_single_version_fair(pulses, ev_records, pass_col, untouched_bg_events=None):
    """Strictly version-independent 1-to-1 post-hoc matching on ONLY final surviving events (ev[pass_col] == 1),
    ranked purely by physical proximity (-abs(dt_mid), -s_ddm, ev['det_snr']) with zero cross-version bias."""
    def find_bg_overlap(ev_rec, stage_key):
        if not untouched_bg_events:
            return False
        for bev in untouched_bg_events:
            if bev.get(stage_key, 0) == 1 and abs(bev['t_det_s'] - ev_rec['t_det_s']) <= 1.5 and abs(bev['det_dm'] - ev_rec['det_dm']) <= max(50.0, 0.3 * max(bev['det_dm'], 1.0)):
                return True
        return False

    surv_evs = [ev for ev in ev_records if ev.get(pass_col, 0) == 1]

    # Count ambiguity both across all clustered events and across this version's final survivors
    ambig_all_tol = 0
    ambig_surv_tol = 0
    for p in pulses:
        t_inj = float(p['t_arr_s']); dm_inj = float(p['dm_inj']); w_s = float(p['width_inj_ms']) / 1000.0
        mid_tol = max(0.50, 1.5 * w_s)
        dm_delay_tol = max(0.20, 1.5 * w_s, 0.25 * K_DM_S * dm_inj)
        cnt_all = 0
        for ev in ev_records:
            dm_eval = ev['s2_best_dm'] if ev['pass_s2'] else ev['det_dm']
            for dm_cand_chk in ({dm_eval, ev['det_dm']} - {-1.0}):
                d_dm = dm_cand_chk - dm_inj
                dt_mid = (ev['t_det_s'] - t_inj) + 0.5 * K_DM_S * d_dm
                if abs(dt_mid) <= mid_tol and abs(K_DM_S * d_dm) <= dm_delay_tol:
                    cnt_all += 1
                    break
        if cnt_all >= 2:
            ambig_all_tol += 1

    pairs = []
    surv_hits_per_pid = defaultdict(int)
    for p in pulses:
        t_inj = float(p['t_arr_s']); dm_inj = float(p['dm_inj']); w_s = float(p['width_inj_ms']) / 1000.0
        mid_tol = max(0.50, 1.5 * w_s)
        dm_delay_tol = max(0.20, 1.5 * w_s, 0.25 * K_DM_S * dm_inj)
        for ev in surv_evs:
            dm_eval = ev['s2_best_dm'] if ev['pass_s2'] else ev['det_dm']
            for dm_cand_chk in ({dm_eval, ev['det_dm']} - {-1.0}):
                d_dm = dm_cand_chk - dm_inj
                dt_mid = (ev['t_det_s'] - t_inj) + 0.5 * K_DM_S * d_dm
                s_ddm = abs(K_DM_S * d_dm)
                if abs(dt_mid) <= mid_tol and s_ddm <= dm_delay_tol:
                    surv_hits_per_pid[p['pid']] += 1
                    # Pure physical proximity score: ZERO version preference!
                    score = (-abs(dt_mid), -s_ddm, ev['det_snr'])
                    pairs.append((score, p['pid'], ev['ev_id']))
                    break
    ambig_surv_tol = sum(1 for v in surv_hits_per_pid.values() if v >= 2)
    pairs.sort(reverse=True)
    matched_p = {}
    used_ev = set()
    for _, pid, eid in pairs:
        if pid in matched_p or eid in used_ev:
            continue
        matched_p[pid] = eid
        used_ev.add(eid)
    ev_by_id = {e['ev_id']: e for e in surv_evs}
    clear_map = {}
    for p in pulses:
        eid = matched_p.get(p['pid'])
        if eid is None:
            clear_map[p['pid']] = 0
        else:
            clear_map[p['pid']] = int(not find_bg_overlap(ev_by_id[eid], pass_col))
    return clear_map, {'ambig_all_tol': ambig_all_tol, 'ambig_surv_tol': ambig_surv_tol}
