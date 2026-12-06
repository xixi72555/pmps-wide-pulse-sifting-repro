#!/usr/bin/env python3
"""Step 4: Fixed period identification & catalog cross-match on stage4_targets.tsv.

Fixes over identify_periods.py:
  1. CGCA cone query (radius=1.0 deg, NO DM window) with persistent JSON cache
  2. Blind FFA (0.02-20 s) masking known RFI families (0.18, 0.25, 0.5, 1.0, 1.5467, 2.0, 2.048, 3.0934, 4.096, 8.192 s)
  3. Inspects top 15 distinct unmasked peaks (S/N >= 10) with harmonic matching (1, 2, 3, 0.5, 1/3)
  4. Targeted narrow FFA fallback around nearby catalog pulsars (dist <= 0.35 deg, |DM - DM_cat| <= 150)
  5. Automatic 3-non-adjacent-beam check for any unmatched strong periodic peak (S/N >= 12)
"""
import argparse
import csv
import http.cookiejar
import json
import os
import re
import sys
import time
import urllib.parse
import urllib.request
from collections import Counter, defaultdict
from multiprocessing import Pool
from multiprocessing.pool import ThreadPool

import numpy as np

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if _SCRIPT_DIR not in sys.path:
    sys.path.insert(0, _SCRIPT_DIR)
import repro_config as cfg  # noqa: E402
import pipeline  # noqa: E402
from audit_stage1_pool import PARKES_ADJ  # noqa: E402

BASE = cfg.get_base_dir()
OUT_DIR = cfg.get_out_dir()
CGCA_URL = "https://pulsar.cgca-hub.org/search"
RFI_PERIODS_S = [0.180, 0.250, 0.256, 0.500, 0.512, 1.000, 1.024, 1.5467, 2.000, 2.048, 3.0934, 4.096, 8.192]
HARMONICS = (1.0, 2.0, 3.0, 0.5, 1.0 / 3.0)


def beam_char(b):
    return str(b) if b <= 9 else chr(ord("A") + b - 10)


def is_rfi_period(p_s):
    for rp in RFI_PERIODS_S:
        if abs(p_s - rp) / rp < 0.006:
            return True
    return False


def cgca_cone_with_retry(ra, dec):
    coord = f"{ra} {dec}"
    for attempt in range(3):
        try:
            cj = http.cookiejar.CookieJar()
            opener = urllib.request.build_opener(urllib.request.HTTPCookieProcessor(cj))
            html = opener.open(CGCA_URL, timeout=30).read().decode("utf-8", "replace")
            m = re.search(r'name="csrf_token" type="hidden" value="([^"]+)"', html)
            if not m:
                raise RuntimeError("no csrf_token")
            data = {
                "csrf_token": m.group(1),
                "coordinates": coord,
                "lb_or_radec": "y",
                "radius": "1.0",
                "dm": "",
                "dmtol": "",
                "search": "Search",
            }
            req = urllib.request.Request(CGCA_URL, data=urllib.parse.urlencode(data).encode())
            page = opener.open(req, timeout=60).read().decode("utf-8", "replace")
            out = []
            for row in re.findall(r"<tr[^>]*>(.*?)</tr>", page, re.S):
                cells = [re.sub(r"<[^>]+>", "", c).strip()
                         for c in re.findall(r"<t[dh][^>]*>(.*?)</t[dh]>", row, re.S)]
                if len(cells) >= 9 and cells[1] and cells[1] != "PSR":
                    try:
                        p_ms = float(cells[4])
                    except ValueError:
                        continue
                    try:
                        dm_v = float(cells[5])
                    except ValueError:
                        dm_v = -1.0
                    try:
                        dist = float(cells[8])
                    except ValueError:
                        continue
                    out.append((cells[1], p_ms, dm_v, dist))
            return out
        except Exception:
            if attempt == 2:
                return None
            time.sleep(2)
    return None


def ffa_peaks(path, dm, pmin=0.02, pmax=20.0):
    from riptide import TimeSeries
    from riptide.search import ffa_search

    prof, tsamp = pipeline.dedisperse_ts(path, dm)
    ts = TimeSeries.from_numpy_array(prof.astype(np.float32), tsamp)
    _, pg = ffa_search(
        ts, period_min=max(pmin, tsamp * 80), period_max=pmax,
        fpmin=4, bins_min=64, bins_max=96, ducy_max=0.25, wtsp=1.3,
    )
    max_per_p = np.asarray(pg.snrs).max(axis=1)
    order = np.argsort(max_per_p)[::-1]
    peaks_all = []
    peaks_clean = []
    for idx in order:
        p = float(pg.periods[idx])
        s = float(max_per_p[idx])
        if s < 8.0:
            break
        if any(abs(p - ep) / ep < 0.01 for ep, _ in peaks_all):
            continue
        peaks_all.append((p, s))
        if not is_rfi_period(p):
            peaks_clean.append((p, s))
        if len(peaks_clean) >= 15 and len(peaks_all) >= 20:
            break
    return peaks_all, peaks_clean


def targeted_ffa(path, dm, p_cat_s):
    from riptide import TimeSeries
    from riptide.search import ffa_search

    if p_cat_s >= 0.2:
        # Fast 1 ms downsampled dedispersion (4x faster, >=200 samples/period for P>=0.2s)
        import struct
        with open(path, "rb") as f:
            raw = f.read(4096)
            pos = 0
            hdr = {}
            while True:
                n = struct.unpack("I", raw[pos:pos + 4])[0]
                nm = raw[pos + 4:pos + 4 + n].decode("latin-1")
                pos += 4 + n
                if nm == "HEADER_START":
                    continue
                if nm == "HEADER_END":
                    break
                if nm in ("rawdatafile", "source_name"):
                    sl = struct.unpack("I", raw[pos:pos + 4])[0]
                    pos += 4 + sl
                elif nm in ("az_start", "za_start", "src_raj", "src_dej", "tsamp", "fch1", "foff", "tstart", "period"):
                    hdr[nm] = struct.unpack("d", raw[pos:pos + 8])[0]
                    pos += 8
                else:
                    hdr[nm] = struct.unpack("I", raw[pos:pos + 4])[0]
                    pos += 4
            hs = pos
            f.seek(0, 2)
            fsize = f.tell()
        tsamp = hdr["tsamp"] * 4.0
        nchans = hdr["nchans"]
        nsamp = ((fsize - hs) * 8 // nchans) // 4
        freqs = np.array([hdr["fch1"] + i * hdr["foff"] for i in range(nchans)])
        delays = np.round(pipeline.K * dm * (1.0 / freqs**2 - 1.0 / freqs[0]**2) / tsamp).astype(int)
        prof = np.zeros(nsamp, dtype=np.float32)
        CHUNK_DS = 500_000
        with open(path, "rb") as f:
            f.seek(hs)
            start = 0
            while start < nsamp:
                want = min(nsamp - start, CHUNK_DS) * 4
                rd = f.read((want * nchans) // 8)
                bits = np.unpackbits(np.frombuffer(rd, dtype=np.uint8), bitorder="little").astype(np.float32)
                nthis = (len(bits) // (nchans * 4))
                if nthis == 0:
                    break
                blk = bits[:nthis * 4 * nchans].reshape(nthis, 4, nchans).sum(axis=1)
                dd = np.empty_like(blk)
                for c in range(nchans):
                    dd[:, c] = np.roll(blk[:, c], -delays[c])
                prof[start:start + nthis] = dd.sum(axis=1)
                start += nthis
    else:
        prof, tsamp = pipeline.dedisperse_ts(path, dm)
    ts = TimeSeries.from_numpy_array(prof.astype(np.float32), tsamp)
    lo = max(p_cat_s * 0.98, tsamp * 80)
    hi = p_cat_s * 1.02
    if hi <= lo:
        return 0.0, 0.0
    _, pg = ffa_search(
        ts, period_min=lo, period_max=hi,
        fpmin=4, bins_min=64, bins_max=96, ducy_max=0.25, wtsp=1.3,
    )
    snrs = np.asarray(pg.snrs)
    i, j = np.unravel_index(np.argmax(snrs), snrs.shape)
    return float(pg.periods[i]), float(snrs[i, j])


def match_catalog_peaks(peaks_clean, cat, dm):
    """Return best catalog match across top 15 clean peaks & harmonics."""
    best = None  # (score, name, p_cat_ms, dm_cat, dist, p_det_s, snr, ratio)
    for p_det, snr in peaks_clean[:15]:
        if snr < 10.0:
            continue
        for name, p_cat_ms, dm_cat, dist in cat:
            if p_cat_ms <= 0:
                continue
            for r in HARMONICS:
                if r != 1.0 and (snr < 12.0 or dist > 0.45):
                    continue
                p_exp_ms = p_cat_ms * r
                if abs(p_det * 1000.0 - p_exp_ms) / p_exp_ms < 0.01:
                    dm_ok = (dm_cat < 0) or (abs(dm - dm_cat) <= max(200.0, 0.6 * dm_cat))
                    if not dm_ok:
                        continue
                    # Rank: exact fundamental + closer dist + higher SNR
                    score = (
                        1 if r == 1.0 else 0,
                        -dist,
                        snr,
                    )
                    if best is None or score > best[0]:
                        best = (score, name, p_cat_ms, dm_cat, dist, p_det, snr, r)
    return best


def _work_beam(arg):
    fn, dms, cat, meta_entry = arg
    path = cfg.resolve_fil_path(fn)
    if not os.path.exists(path):
        return (fn, dms[0], "MISSING_FIL", "", "", "", "", "", "", "")

    best_match = None
    top_clean_peaks = []
    top_rfi_peaks = []
    for dm in dms:
        try:
            peaks_all, peaks_clean = ffa_peaks(path, dm)
        except Exception as e:
            return (fn, dm, f"FFA_ERR:{str(e)[:25]}", "", "", "", "", "", "", "")
        for p, s in peaks_all:
            if is_rfi_period(p) and len(top_rfi_peaks) < 3:
                top_rfi_peaks.append(f"{p:.4f}s:{s:.1f}")
        for p, s in peaks_clean[:5]:
            top_clean_peaks.append((dm, p, s))
        m = match_catalog_peaks(peaks_clean, cat, dm)
        if m is not None and (best_match is None or m[0] > best_match[1]):
            best_match = (dm,) + m

    if best_match is not None:
        dm_u, _, name, p_cat_ms, dm_cat, dist, p_det, snr, harm = best_match
        note = "BLIND_FUND" if harm == 1.0 else f"BLIND_HARM_{harm:.2f}"
        return (fn, dm_u, round(p_det, 6), round(snr, 1), name, p_cat_ms, dm_cat, round(dist, 3), note, ";".join(top_rfi_peaks))

    # Targeted FFA fallback: nearby pulsars (dist <= 0.35 deg and DM plausible)
    cands_near = [
        (name, p_ms, dm_c, dist)
        for name, p_ms, dm_c, dist in cat
        if dist <= 0.35 and p_ms >= 20.0 and (dm_c < 0 or any(abs(d - dm_c) <= 150.0 for d in dms))
    ]
    cands_near.sort(key=lambda x: x[3])
    for name, p_ms, dm_c, dist in cands_near[:5]:
        dm_test = dm_c if dm_c > 0 else dms[0]
        try:
            p_det, snr = targeted_ffa(path, dm_test, p_ms / 1000.0)
        except Exception:
            continue
        if snr >= 10.0 and abs(p_det * 1000.0 - p_ms) / p_ms < 0.01:
            return (fn, dm_test, round(p_det, 6), round(snr, 1), name, p_ms, dm_c, round(dist, 3), "TARGETED_FFA", ";".join(top_rfi_peaks))

    # Unmatched: check strongest clean peak
    if top_clean_peaks:
        top_clean_peaks.sort(key=lambda x: -x[2])
        dm_u, p_det, snr = top_clean_peaks[0]
        if snr >= 12.0:
            # Check 3 non-adjacent beams of the same pointing at p_det
            pt = pipeline.pointing_of(fn)
            b = pipeline.beam_of(fn)
            excl = {b} | PARKES_ADJ.get(b, set())
            other_snrs = []
            checked = 0
            for ob in range(13, 0, -1):
                if ob in excl:
                    continue
                ofn = f"{pt}{beam_char(ob)}1"
                opath = cfg.resolve_fil_path(ofn)
                if os.path.exists(opath):
                    try:
                        _, osnr = targeted_ffa(opath, dm_u, p_det)
                        other_snrs.append(round(osnr, 1))
                        checked += 1
                    except Exception:
                        pass
                n_hit = sum(1 for x in other_snrs if x >= 6.0)
                if n_hit >= 2:
                    break
                if checked == 2 and n_hit == 0:
                    break
                if checked >= 3:
                    break
            if sum(1 for x in other_snrs if x >= 6.0) >= 2:
                status = f"UNMATCHED_COMMON_MODE_RFI({other_snrs})"
            else:
                status = f"UNMATCHED_PERIODIC_NEW?({other_snrs})"
        else:
            status = "UNMATCHED_WEAK_FFA"
        return (fn, dm_u, round(p_det, 6), round(snr, 1), "UNMATCHED", "", "", "", status, ";".join(top_rfi_peaks))

    return (fn, dms[0], "", "", "UNMATCHED", "", "", "", "UNMATCHED_NO_PEAK", ";".join(top_rfi_peaks))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--targets", default=f"{OUT_DIR}/stage4_targets.tsv")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--cgca-threads", type=int, default=3)
    args = ap.parse_args()

    meta = pipeline.load_meta(f"{BASE}/file_meta_all.txt")
    target_rows = list(csv.DictReader(open(args.targets), delimiter="\t"))
    by_beam = defaultdict(list)
    for r in target_rows:
        by_beam[r["file"]].append(r)

    # Also check KNOWN_CGCA_PERIOD beams whose best_dm differs > 200 from catalog DM?
    # First load or update CGCA cache for all target beams
    cache_path = f"{OUT_DIR}/cgca_cache.json"
    cache = json.load(open(cache_path)) if os.path.exists(cache_path) else {}

    need_cgca = [fn for fn in sorted(by_beam) if fn not in cache and fn in meta]
    print(f"[{time.strftime('%H:%M:%S')}] Target beams={len(by_beam)}, cached CGCA={len(cache)}, need CGCA={len(need_cgca)}", flush=True)

    if need_cgca:
        def _q(fn):
            return fn, cgca_cone_with_retry(meta[fn][1], meta[fn][2])
        with ThreadPool(args.cgca_threads) as pool:
            for i, (fn, res) in enumerate(pool.imap_unordered(_q, need_cgca, chunksize=1)):
                if res is not None:
                    cache[fn] = res
                if (i + 1) % 50 == 0 or (i + 1) == len(need_cgca):
                    with open(cache_path, "w") as cf:
                        json.dump(cache, cf)
                    print(f"[{time.strftime('%H:%M:%S')}] CGCA {i+1}/{len(need_cgca)}", flush=True)

    # Build FFA tasks: top 1-2 most frequent/highest-SNR best_dm per beam
    tasks = []
    for fn in sorted(by_beam):
        if fn not in meta:
            continue
        rows = by_beam[fn]
        # pick up to 2 representative DMs (bucketed by 20 pc/cc, weighted by count & s_best)
        dm_buckets = defaultdict(list)
        for r in rows:
            dm = float(r["best_dm"])
            dm_buckets[round(dm / 20.0) * 20.0].append((dm, float(r["s_best"])))
        top_dms = []
        for _, vals in sorted(dm_buckets.items(), key=lambda x: (-len(x[1]), -max(v[1] for v in x[1])))[:2]:
            # median DM in bucket
            top_dms.append(round(float(np.median([v[0] for v in vals])), 1))
        tasks.append((fn, top_dms, cache.get(fn, []), meta[fn]))

    print(f"[{time.strftime('%H:%M:%S')}] Running blind+targeted FFA on {len(tasks)} beams (workers={args.workers})", flush=True)
    t0 = time.time()
    id_rows = []
    with Pool(args.workers) as pool:
        for i, res in enumerate(pool.imap_unordered(_work_beam, tasks, chunksize=1)):
            id_rows.append(res)
            print(f"  [{i+1}/{len(tasks)}] {res[0]:13s} DM={res[1]} P={res[2]} SNR={res[3]} -> {res[4]} ({res[8]})", flush=True)

    id_rows.sort()
    id_path = f"{OUT_DIR}/identity_v2.tsv"
    with open(id_path, "w") as out:
        out.write("file\tdm\tperiod_s\tsnr\tmatched_psr\tpsr_period_ms\tpsr_dm\tdist_deg\tmethod\trfi_peaks\n")
        for r in id_rows:
            out.write("\t".join(str(x) for x in r) + "\n")

    id_map = {r[0]: r for r in id_rows}
    unid_rows = []
    for r in target_rows:
        ir = id_map.get(r["file"])
        if ir is None or ir[4] == "UNMATCHED":
            method = ir[8] if ir else "NO_META"
            p_det = ir[2] if ir else ""
            p_snr = ir[3] if ir else ""
            unid_rows.append((
                r["file"], r["mjd"], r["dm_cand"], r["best_dm"], r["width_ms"],
                r["snr_tx"], r["s_best"], r["pool"], r["orig_status"], r["filter_tag"],
                method, p_det, p_snr,
            ))

    unid_path = f"{OUT_DIR}/unidentified_candidates.tsv"
    with open(unid_path, "w") as out:
        out.write("file\tmjd\tdm_cand\tbest_dm\twidth_ms\tsnr_tx\ts_best\tpool\torig_status\tfilter_tag\tffa_status\tffa_p_s\tffa_snr\n")
        for r in unid_rows:
            out.write("\t".join(str(x) for x in r) + "\n")

    matched_cnt = sum(1 for r in id_rows if r[4] not in ("UNMATCHED", "MISSING_FIL") and not str(r[4]).startswith("FFA_ERR"))
    unid_beams = len({r[0] for r in unid_rows})
    print(f"\n[{time.strftime('%H:%M:%S')}] Done in {time.time()-t0:.0f}s")
    print(f"identity_v2.tsv: {len(id_rows)} beams, {matched_cnt} matched to catalog pulsar")
    print(f"unidentified_candidates.tsv: {len(unid_rows)} events across {unid_beams} beams")


if __name__ == "__main__":
    main()
