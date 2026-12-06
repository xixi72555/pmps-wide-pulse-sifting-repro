#!/usr/bin/env python3
"""Raw multi-beam common-mode RFI rejection on REAL_V2 events.

For each REAL_V2 event (file, mjd, best_dm, width_ms, s_best):
  - Picks up to 3 non-adjacent beams of the same pointing (b not in {beam} | PARKES_ADJ[beam])
  - Extracts identical time window around mjd (using each beam's own tstart from file_meta_all.txt)
  - Dedisperses at best_dm and DM=0, computes boxcar S/N within +-0.25 s of candidate arrival
  - Flags COMMON_MODE_RFI if >=2 non-adjacent beams have S/N > 4.5 (at best_dm or DM=0)
    OR median(other_snrs) > 0.35 * s_best
  - Otherwise keeps as CLEAN_ASTRO.
"""
import argparse
import csv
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
from audit_stage1_pool import PARKES_ADJ  # noqa: E402
from audit_stage2_verify import TS_DS, read_window_safe  # noqa: E402

BASE = cfg.get_base_dir()
OUT_DIR = cfg.get_out_dir()
BEAM_CHARS = ["1", "2", "3", "4", "5", "6", "7", "8", "9", "A", "B", "C", "D"]


def beam_char(b):
    return str(b) if b <= 9 else chr(ord("A") + b - 10)


def check_beam_at_mjd(path, tstart, mjd_f, dm, w_ms):
    """Compute peak boxcar S/N within +-0.25 s of mjd_f at both dm and DM=0."""
    s_center = int((mjd_f - tstart) * 86400.0 / pipeline.TSAMP)
    win_s = 6.0
    max_sweep_s = 0.00095 * max(dm, 100.0) + 0.5
    tot_s = min(win_s + 2.0 * max_sweep_s, 20.0)
    nwin = int(tot_s / pipeline.TSAMP)

    data, s0 = read_window_safe(path, s_center, nwin)
    if data is None:
        return None
    data = data - data.mean(axis=1, keepdims=True)
    good = data.std(axis=1) > 0.05
    if int(good.sum()) < 48:
        return None
    data[~good] = 0.0

    n_ds = data.shape[1] // 4
    if n_ds < 800:
        return None
    d_ds = data[:, :n_ds * 4].reshape(96, n_ds, 4).sum(axis=2)
    w_ds = max(int(round(w_ms)), 1)
    pad = min(int(max_sweep_s / TS_DS), max((n_ds - max(1500, w_ds + 400)) // 2, 0))
    inner_len = n_ds - 2 * pad
    if inner_len <= w_ds + 200:
        return None

    kernel = np.ones(w_ds, dtype=np.float32) / w_ds
    # expected center index in sm
    s_center_ds = (s_center - s0) / 4.0 - pad - w_ds / 2.0
    tol_bins = int(0.25 / TS_DS) + w_ds // 2

    best_snr = 0.0
    for test_dm in (0.0, dm):
        delays = np.round(pipeline.K * test_dm * (1.0 / pipeline.FREQ**2 - 1.0 / pipeline.FREQ[0]**2) / TS_DS).astype(int)
        dd = np.empty((96, inner_len), dtype=np.float32)
        for i, d in enumerate(delays):
            st = pad + d
            if st < 0 or st + inner_len > n_ds:
                dd[i] = np.roll(d_ds[i], -d)[pad:pad + inner_len]
            else:
                dd[i] = d_ds[i, st:st + inner_len]
        prof = dd.sum(axis=0)
        sm = np.convolve(prof, kernel, mode="valid")
        lo = max(0, int(s_center_ds - tol_bins))
        hi = min(len(sm), int(s_center_ds + tol_bins) + 1)
        if hi <= lo:
            continue
        pk_local = lo + int(np.argmax(sm[lo:hi]))
        mask = np.ones(len(sm), dtype=bool)
        mask[max(0, pk_local - 2 * w_ds):min(len(sm), pk_local + 2 * w_ds + 1)] = False
        off = sm[mask] if int(mask.sum()) > 100 else sm
        med = np.median(off)
        mad = np.median(np.abs(off - med)) * 1.4826
        if mad > 0:
            s = float((sm[pk_local] - med) / mad)
            if s > best_snr:
                best_snr = s
    return best_snr


def _worker(arg):
    row, other_beams = arg
    fn = row["file"]
    mjd_f = float(row["mjd"])
    best_dm = float(row["best_dm"])
    w_ms = float(row["width_ms"])
    s_best = float(row["s_best"])

    other_snrs = []
    for ofn, otstart in other_beams:
        opath = cfg.resolve_fil_path(ofn)
        s = check_beam_at_mjd(opath, otstart, mjd_f, best_dm, w_ms)
        if s is not None:
            other_snrs.append(round(s, 2))

    n_hit = sum(1 for s in other_snrs if s > 4.5)
    med_other = float(np.median(other_snrs)) if other_snrs else 0.0
    if n_hit >= 2 or (other_snrs and med_other > 0.35 * s_best):
        mb_verdict = "COMMON_MODE_RFI"
    else:
        mb_verdict = "CLEAN_ASTRO"

    return (
        fn, row["mjd"], row["dm_cand"], row["width_ms"], row["snr_tx"],
        row["dm_hits"], row["beam"], row["n_beams"], row["pool"], row["orig_status"],
        row["best_dm"], row["s_best"], row["s_dm0"], row["s_neg"],
        row["max_ch_frac"], row["n_sb_pos"],
        len(other_snrs), ",".join(str(x) for x in other_snrs), round(med_other, 2), mb_verdict,
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--verified", default=f"{OUT_DIR}/verified_v2.tsv")
    ap.add_argument("--out", default=f"{OUT_DIR}/clean_astro.tsv")
    ap.add_argument("--workers", type=int, default=16)
    args = ap.parse_args()

    meta = pipeline.load_meta(f"{BASE}/file_meta_all.txt")
    tasks = []
    with open(args.verified) as fh:
        for r in csv.DictReader(fh, delimiter="\t"):
            if r["verdict"] != "REAL_V2":
                continue
            fn = r["file"]
            pt = pipeline.pointing_of(fn)
            b = int(r["beam"])
            excl = {b} | PARKES_ADJ.get(b, set())
            # Prefer distant outer beams first (reverse order 13..1) for cleanest non-adjacent check
            others = []
            for ob in range(13, 0, -1):
                if ob in excl:
                    continue
                ofn = f"{pt}{beam_char(ob)}1"
                opath = cfg.resolve_fil_path(ofn)
                if ofn in meta and os.path.exists(opath):
                    others.append((ofn, meta[ofn][0]))
                if len(others) >= 3:
                    break
            tasks.append((r, others))

    print(f"[{time.strftime('%H:%M:%S')}] Checking {len(tasks)} REAL_V2 events against non-adjacent beams (workers={args.workers})", flush=True)
    t0 = time.time()
    cnt = Counter()
    all_out = f"{OUT_DIR}/multibeam_checked.tsv"
    with open(all_out, "w") as out_all, open(args.out, "w") as out_clean:
        hdr = "file\tmjd\tdm_cand\twidth_ms\tsnr_tx\tdm_hits\tbeam\tn_beams\tpool\torig_status\tbest_dm\ts_best\ts_dm0\ts_neg\tmax_ch_frac\tn_sb_pos\tn_other_beams\tother_snrs\tmed_other_snr\tmb_verdict\n"
        out_all.write(hdr)
        out_clean.write(hdr)
        with Pool(args.workers) as pool:
            for i, res in enumerate(pool.imap_unordered(_worker, tasks, chunksize=8)):
                cnt[res[-1]] += 1
                line = "\t".join(str(x) for x in res) + "\n"
                out_all.write(line)
                if res[-1] == "CLEAN_ASTRO":
                    out_clean.write(line)
                if (i + 1) % 500 == 0:
                    print(f"[{time.strftime('%H:%M:%S')}] {i+1}/{len(tasks)} ({time.time()-t0:.0f}s) {dict(cnt)}", flush=True)

    print(f"[{time.strftime('%H:%M:%S')}] Done in {time.time()-t0:.0f}s: {dict(cnt)}", flush=True)
    print(f"-> {args.out}")


if __name__ == "__main__":
    main()
