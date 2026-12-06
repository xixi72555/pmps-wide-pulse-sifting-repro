#!/usr/bin/env python3
"""Build rescued wide-pulse event pool from all_0929_events.tsv.

Fixes stage_analyze blind spots:
  - Keeps DM >= 15.0 (instead of dropping only <10 and killing <100 in stage_dm)
  - Keeps 2-3 adjacent-beam detections (keeping highest-S/N beam), discards >=4 or non-adjacent
  - Keeps single-beam manyDM (dm_hits >= 5) events
  - Skips events already matched in all_0929_matched_ptd2.tsv
  - Tags orig_status from all_0929b_summary.tsv for positive-control recall tracking
"""
import csv
import os
import sys
from collections import Counter, defaultdict

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if _SCRIPT_DIR not in sys.path:
    sys.path.insert(0, _SCRIPT_DIR)
import repro_config as cfg  # noqa: E402
import pipeline  # noqa: E402

BASE = cfg.get_base_dir()
OUT_DIR = cfg.get_out_dir()

PARKES_ADJ = {
    1: {2, 3, 4, 5, 6, 7},
    2: {1, 3, 7, 8, 9},
    3: {1, 2, 4, 9, 10},
    4: {1, 3, 5, 10, 11},
    5: {1, 4, 6, 11, 12},
    6: {1, 5, 7, 12, 13},
    7: {1, 2, 6, 8, 13},
    8: {2, 7},
    9: {2, 3},
    10: {3, 4},
    11: {4, 5},
    12: {5, 6},
    13: {6, 7},
}


def is_connected(beams):
    """Check if a set of beam numbers (1..13) forms a connected subgraph in PARKES_ADJ."""
    bset = set(beams)
    if len(bset) <= 1:
        return True
    start = next(iter(bset))
    visited = {start}
    stack = [start]
    while stack:
        cur = stack.pop()
        for nb in PARKES_ADJ.get(cur, ()):
            if nb in bset and nb not in visited:
                visited.add(nb)
                stack.append(nb)
    return len(visited) == len(bset)


def dm_bin(dm):
    if dm < 50:
        return "15-50"
    if dm < 100:
        return "50-100"
    if dm < 150:
        return "100-150"
    if dm < 300:
        return "150-300"
    if dm < 600:
        return "300-600"
    if dm < 1000:
        return "600-1000"
    if dm <= 1530:
        return "1000-1530"
    return ">1530"


def width_bin(w):
    if w < 100:
        return "50-100"
    if w < 200:
        return "100-200"
    if w < 300:
        return "200-300"
    return "300-500"


def main():
    os.makedirs(OUT_DIR, exist_ok=True)

    ptd_matched = set()
    with open(f"{BASE}/all_0929_matched_ptd2.tsv") as fh:
        for r in csv.DictReader(fh, delimiter="\t"):
            if r["matched_pulsar"] not in ("", "UNKNOWN"):
                ptd_matched.add((r["file"], r["mjd"]))

    orig_status_map = {}
    with open(f"{BASE}/all_0929b_summary.tsv") as fh:
        for r in csv.DictReader(fh, delimiter="\t"):
            orig_status_map[(r["file"], r["mjd"])] = r["status"]

    by_pt_time = defaultdict(list)
    total_events = 0
    kept_dm_ge_15 = 0
    with open(f"{BASE}/all_0929_events.tsv") as fh:
        for r in csv.DictReader(fh, delimiter="\t"):
            total_events += 1
            dm = float(r["dm"])
            if dm < 15.0:
                continue
            kept_dm_ge_15 += 1
            fn = r["file"]
            mjd_str = r["mjd"]
            mjd_f = float(mjd_str)
            pt = pipeline.pointing_of(fn)
            b = pipeline.beam_of(fn)
            by_pt_time[(pt, round(mjd_f, 5))].append({
                "file": fn,
                "mjd": mjd_str,
                "mjd_f": mjd_f,
                "dm": dm,
                "width_ms": float(r["width_ms"]),
                "snr": float(r["snr"]),
                "dm_hits": int(r["dm_hits"]),
                "beam": b,
                "png": r["png"],
            })

    pool_rows = []
    discarded_multibeam = 0
    skipped_ptd = 0

    for (pt, _), evs in by_pt_time.items():
        beams = sorted({e["beam"] for e in evs})
        n_beams = len(beams)
        if n_beams == 1:
            # Keep every single-beam event in this time bucket (normally 1, or rare >1 if distinct MJD)
            for ev in evs:
                if (ev["file"], ev["mjd"]) in ptd_matched:
                    skipped_ptd += 1
                    continue
                pool = "manyDM" if ev["dm_hits"] >= 5 else "survivor"
                ost = orig_status_map.get((ev["file"], ev["mjd"]), "NONE")
                pool_rows.append((
                    ev["file"], ev["mjd"], f"{ev['dm']:.1f}", f"{ev['width_ms']:.1f}",
                    f"{ev['snr']:.1f}", str(ev["dm_hits"]), str(ev["beam"]),
                    "1", pool, ost, ev["png"],
                ))
        elif n_beams in (2, 3) and is_connected(beams):
            best = max(evs, key=lambda x: x["snr"])
            if (best["file"], best["mjd"]) in ptd_matched:
                skipped_ptd += 1
                continue
            ost = orig_status_map.get((best["file"], best["mjd"]), "NONE")
            pool_rows.append((
                best["file"], best["mjd"], f"{best['dm']:.1f}", f"{best['width_ms']:.1f}",
                f"{best['snr']:.1f}", str(best["dm_hits"]), str(best["beam"]),
                str(n_beams), "adj_multibeam", ost, best["png"],
            ))
        else:
            discarded_multibeam += len(evs)

    pool_rows.sort(key=lambda x: (-float(x[4]), x[0], x[1]))
    out_path = f"{OUT_DIR}/pool_events.tsv"
    with open(out_path, "w") as out:
        out.write("file\tmjd\tdm\twidth_ms\tsnr\tdm_hits\tbeam\tn_beams\tpool\torig_status\tpng\n")
        for r in pool_rows:
            out.write("\t".join(r) + "\n")

    pool_cnt = Counter(r[8] for r in pool_rows)
    dm_cnt = Counter(dm_bin(float(r[2])) for r in pool_rows)
    w_cnt = Counter(width_bin(float(r[3])) for r in pool_rows)
    ost_cnt = Counter(r[9] for r in pool_rows)

    print(f"Total events in all_0929_events.tsv: {total_events}")
    print(f"Events with DM >= 15.0: {kept_dm_ge_15}")
    print(f"Discarded (>=4 beams or non-adjacent multibeam): {discarded_multibeam}")
    print(f"Skipped KNOWN_PTD: {skipped_ptd}")
    print(f"Pool events written to {out_path}: {len(pool_rows)}")
    print("By pool:", dict(pool_cnt))
    print("By orig_status:", dict(ost_cnt))
    print("By DM bin:")
    for k in ["15-50", "50-100", "100-150", "150-300", "300-600", "600-1000", "1000-1530", ">1530"]:
        print(f"  {k:10s}: {dm_cnt[k]}")
    print("By width_ms bin:")
    for k in ["50-100", "100-200", "200-300", "300-500"]:
        print(f"  {k:10s}: {w_cnt[k]}")


if __name__ == "__main__":
    main()
