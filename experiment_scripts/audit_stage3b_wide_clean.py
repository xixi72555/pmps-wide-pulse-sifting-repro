#!/usr/bin/env python3
"""Step 3b: Centered 20s red-noise & flat-dropout filter for W >= 200 ms CLEAN_ASTRO events.

Builds stage4_targets.tsv combining:
  - All W < 200 ms not-already-KNOWN CLEAN_ASTRO events
  - All WIDE_CLEAN W >= 200 ms not-already-KNOWN CLEAN_ASTRO events
  - All 27 original UNKNOWN + PENDING_CGCA events from all_0929b_summary.tsv
"""
import argparse
import csv
import math
import os
import sys
import time
from collections import Counter
from multiprocessing import Pool

import numpy as np

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if _SCRIPT_DIR not in sys.path:
    sys.path.insert(0, _SCRIPT_DIR)
import repro_config as cfg  # noqa: E402
import pipeline  # noqa: E402
from audit_stage2_verify import TS_DS, read_window_safe  # noqa: E402

BASE = cfg.get_base_dir()
OUT_DIR = cfg.get_out_dir()


def check_wide_20s(path, s_center, dm0, w_ms):
    """Centered 20s red-noise, flat-dropout, and negative-dip check."""
    win_s = 20.0
    max_sweep_s = min(0.00095 * max(dm0 * 1.2, 200.0) + 0.5, 9.0)
    tot_s = min(win_s + 2.0 * max_sweep_s, 36.0)
    res = read_window_safe(path, s_center, int(tot_s / pipeline.TSAMP))
    if res[0] is None:
        return dict(verdict="ERR_SHORT", n_flat=0, red=99.0, neg_dip=99.0,
                    pos_dm=0.0, pos_0=0.0, pos_neg=0.0)
    data, s0 = res
    good = data.std(axis=1) > 0.05
    n_good = int(good.sum())
    if n_good < 48:
        return dict(verdict="ERR_DEADCH", n_flat=0, red=99.0, neg_dip=99.0,
                    pos_dm=0.0, pos_0=0.0, pos_neg=0.0)
    data = data - data.mean(axis=1, keepdims=True)
    data[~good] = 0.0

    t_raw = data.mean(axis=0)
    nb = len(t_raw) // 400
    if nb < 10:
        return dict(verdict="ERR_SHORT", n_flat=0, red=99.0, neg_dip=99.0,
                    pos_dm=0.0, pos_0=0.0, pos_neg=0.0)
    bstds = np.std(t_raw[:nb * 400].reshape(nb, 400), axis=1)
    n_flat = int(np.sum(bstds < 0.015))

    n_ds = data.shape[1] // 4
    d_ds = data[:, :n_ds * 4].reshape(96, n_ds, 4).sum(axis=2)
    w_ds = max(int(round(w_ms)), 1)
    pad = min(int(max_sweep_s / TS_DS), max((n_ds - max(4000, w_ds + 1000)) // 2, 0))
    inner = n_ds - 2 * pad
    if inner <= w_ds + 400:
        return dict(verdict="ERR_SHORT", n_flat=n_flat, red=99.0, neg_dip=99.0,
                    pos_dm=0.0, pos_0=0.0, pos_neg=0.0)

    kernel = np.ones(w_ds, dtype=np.float32) / w_ds
    c_idx = int((s_center - s0) / 4.0 - pad - w_ds / 2.0)

    def eval_dm(dm):
        delays = np.round(pipeline.K * dm * (1.0 / pipeline.FREQ**2 - 1.0 / pipeline.FREQ[0]**2) / TS_DS).astype(int)
        dd = np.empty((96, inner), dtype=np.float32)
        for i, d in enumerate(delays):
            st = pad + d
            if st < 0 or st + inner > n_ds:
                dd[i] = np.roll(d_ds[i], -d)[pad:pad + inner]
            else:
                dd[i] = d_ds[i, st:st + inner]
        prof = dd.sum(axis=0)
        sm = np.convolve(prof, kernel, mode="valid")
        lo = max(0, c_idx - int(1.5 / TS_DS))
        hi = min(len(sm), c_idx + int(1.5 / TS_DS))
        if hi <= lo:
            lo, hi = 0, len(sm)
        pk = lo + int(np.argmax(sm[lo:hi]))
        mask = np.ones(len(sm), dtype=bool)
        mask[max(0, pk - 2 * w_ds):min(len(sm), pk + 2 * w_ds + 1)] = False
        off = sm[mask] if int(mask.sum()) > 500 else sm
        med = np.median(off)
        mad = float(np.median(np.abs(off - med)) * 1.4826)
        sig_white = math.sqrt(n_good / float(w_ds))
        if mad <= 0:
            return 0.0, 99.0, 99.0
        pos_snr = float((sm[pk] - med) / mad)
        neg_dip = float((med - np.min(off)) / mad)
        red_ratio = float(mad / sig_white) if sig_white > 0 else 99.0
        return pos_snr, neg_dip, red_ratio

    pos_dm, neg_dip, red = eval_dm(dm0)
    pos_0, _, _ = eval_dm(0.0)
    pos_neg, _, _ = eval_dm(-dm0)

    passed = (
        n_flat == 0
        and red < 2.2
        and neg_dip < 6.0
        and pos_dm >= 7.0
        and pos_dm >= pos_0 * 1.03
        and pos_dm >= pos_neg * 1.05
    )
    verdict = "WIDE_CLEAN" if passed else (
        "FLAT_DROPOUT" if n_flat > 0 else (
            "RED_NOISE" if (red >= 2.2 or neg_dip >= 6.0) else "WIDE_WEAK_OR_NODISP"
        )
    )
    return dict(
        verdict=verdict,
        n_flat=n_flat,
        red=round(red, 2),
        neg_dip=round(neg_dip, 2),
        pos_dm=round(pos_dm, 2),
        pos_0=round(pos_0, 2),
        pos_neg=round(pos_neg, 2),
    )


def _worker(arg):
    row, tstart = arg
    fn = row["file"]
    path = cfg.resolve_fil_path(fn)
    if not os.path.exists(path):
        return (row, dict(verdict="NOFILE", n_flat=0, red=99.0, neg_dip=99.0, pos_dm=0.0, pos_0=0.0, pos_neg=0.0))
    s_c = int((float(row["mjd"]) - tstart) * 86400.0 / pipeline.TSAMP)
    res = check_wide_20s(path, s_c, float(row["best_dm"]), float(row["width_ms"]))
    return (row, res)


def run_selftest():
    print("=== SELFTEST: 4 injected 300/500ms pulses (must be 4/4 WIDE_CLEAN) ===")
    inj = f"{BASE}/PM0025_00111_inj_long.fil"
    passed = 0
    for t_arr, dm0, w_ms in [(90.0, 100.0, 300.0), (120.0, 400.0, 500.0), (150.0, 800.0, 300.0), (180.0, 200.0, 500.0)]:
        r = check_wide_20s(inj, int(t_arr / pipeline.TSAMP), dm0, w_ms)
        print(f"  INJ t={t_arr} DM={dm0} W={w_ms} -> {r}")
        if r["verdict"] == "WIDE_CLEAN":
            passed += 1
    print(f"SELFTEST: {passed}/4 passed")
    if passed != 4:
        sys.exit(2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--workers", type=int, default=24)
    args = ap.parse_args()

    if args.selftest:
        run_selftest()
        return

    meta = pipeline.load_meta(f"{BASE}/file_meta_all.txt")
    known_beams = set()
    orig_27 = {}
    with open(f"{BASE}/all_0929b_summary.tsv") as f:
        for r in csv.DictReader(f, delimiter="\t"):
            if r["status"].startswith("KNOWN"):
                known_beams.add(r["file"])
            elif r["status"] in ("UNKNOWN", "PENDING_CGCA"):
                orig_27[(r["file"], r["mjd"])] = r

    narrow_keep = []
    wide_tasks = []
    present_keys = set()
    with open(f"{OUT_DIR}/clean_astro.tsv") as f:
        for r in csv.DictReader(f, delimiter="\t"):
            if r["file"] in known_beams:
                continue
            present_keys.add((r["file"], r["mjd"]))
            if float(r["width_ms"]) < 200.0:
                narrow_keep.append((r, "NARROW_CLEAN"))
            else:
                if r["file"] in meta:
                    wide_tasks.append((r, meta[r["file"]][0]))

    print(f"[{time.strftime('%H:%M:%S')}] Not-KNOWN CLEAN_ASTRO: W<200ms={len(narrow_keep)}, W>=200ms={len(wide_tasks)} (workers={args.workers})", flush=True)
    t0 = time.time()
    verdicts = Counter()
    wide_keep = []
    with open(f"{OUT_DIR}/wide_20s_check.tsv", "w") as wlog:
        wlog.write("file\tmjd\tdm_cand\tbest_dm\twidth_ms\tsnr_tx\ts_best\tn_flat\tred\tneg_dip\tpos_dm\tpos_0\tpos_neg\twide_verdict\n")
        with Pool(args.workers) as pool:
            for i, (r, res) in enumerate(pool.imap_unordered(_worker, wide_tasks, chunksize=16)):
                verdicts[res["verdict"]] += 1
                wlog.write("\t".join([
                    r["file"], r["mjd"], r["dm_cand"], r["best_dm"], r["width_ms"],
                    r["snr_tx"], r["s_best"], str(res["n_flat"]), str(res["red"]),
                    str(res["neg_dip"]), str(res["pos_dm"]), str(res["pos_0"]),
                    str(res["pos_neg"]), res["verdict"],
                ]) + "\n")
                if res["verdict"] == "WIDE_CLEAN":
                    r_copy = dict(r)
                    r_copy["s_best"] = str(res["pos_dm"])
                    wide_keep.append((r_copy, "WIDE_CLEAN"))
                if (i + 1) % 2000 == 0:
                    print(f"[{time.strftime('%H:%M:%S')}] {i+1}/{len(wide_tasks)} ({time.time()-t0:.0f}s) {dict(verdicts)}", flush=True)

    print(f"[{time.strftime('%H:%M:%S')}] Wide check done in {time.time()-t0:.0f}s: {dict(verdicts)}", flush=True)

    # Combine narrow_keep + wide_keep + ensure all 27 original UNKNOWN/PENDING_CGCA are present
    final_rows = []
    seen_targets = set()
    for r, tag in narrow_keep + wide_keep:
        seen_targets.add((r["file"], r["mjd"]))
        final_rows.append((
            r["file"], r["mjd"], r["dm_cand"], r["best_dm"], r["width_ms"],
            r["snr_tx"], r["s_best"], r["pool"], r["orig_status"], tag,
        ))
    added_27 = 0
    for (fn, mjd), r in sorted(orig_27.items()):
        if (fn, mjd) not in seen_targets:
            added_27 += 1
            final_rows.append((
                fn, mjd, r["dm"], r["dm"], r["width_ms"],
                r["snr"], r["snr"], "orig_27", r["status"], "ORIG_27_ENSURED",
            ))

    out_path = f"{OUT_DIR}/stage4_targets.tsv"
    final_rows.sort(key=lambda x: (-float(x[6]), x[0], x[1]))
    with open(out_path, "w") as out:
        out.write("file\tmjd\tdm_cand\tbest_dm\twidth_ms\tsnr_tx\ts_best\tpool\torig_status\tfilter_tag\n")
        for r in final_rows:
            out.write("\t".join(str(x) for x in r) + "\n")

    beams_all = {r[0] for r in final_rows}
    beams_narrow = {r[0] for r in final_rows if float(r[4]) < 200.0}
    beams_wide = {r[0] for r in final_rows if float(r[4]) >= 200.0}
    n_low_dm = sum(1 for r in final_rows if float(r[3]) < 100.0)
    n_hi_dm = sum(1 for r in final_rows if float(r[3]) > 1530.0)
    print(f"\n=== stage4_targets.tsv SUMMARY ===")
    print(f"Total events: {len(final_rows)} (added_orig_27={added_27})")
    print(f"Unique beams: {len(beams_all)} (W<200ms={len(beams_narrow)}, W>=200ms={len(beams_wide)})")
    print(f"Events with DM<100: {n_low_dm}, DM>1530: {n_hi_dm}")


if __name__ == "__main__":
    main()
