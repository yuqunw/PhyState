#!/usr/bin/env python
"""The PhyState rows of the paper's Kubric tables (1,500 test scenes) from the runs' summary.json (aggregate.py) and
fid23.json (fid.py).
  Tokenizer    row perc (read-out of the real video), FID of recon
  World model  row gen_0 (first world-model sample); +- = sample standard deviation over the samples gen_0, gen_1, ...
    python kubric/eval/table.py --run results/kubric [results/kubric_seeds]
Several run directories are merged (e.g. one holding perc + gen_0, another gen_1 + gen_2).
"""
import argparse
import json
import os

import numpy as np

COLS = ("APD^s", "Dir.", "|a-g|", "+-1", "Rig23", "Merge", "FID23")
FMT = ("{:.1f}", "{:.1f}", "{:.2f}", "{:.1f}", "{:.1f}", "{:.2f}", "{:.1f}")


def load(dirs):
    """Rows of summary.json and fid23.json of every directory; a row found in several directories is taken from the
    first one listed."""
    rows, fid = {}, {}
    for d in dirs:
        for k, v in json.load(open(os.path.join(d, "summary.json")))["rows"].items():
            rows.setdefault(k, v)
        if os.path.exists(os.path.join(d, "fid23.json")):
            for k, v in json.load(open(os.path.join(d, "fid23.json")))["fid23"].items():
                fid.setdefault(k, v)
    return rows, fid


def values(rows, fid, row, rgb_row):
    E = rows[row]
    return [100 * E["apd"], E["dir"], E["acc"], 100 * E["within1"], 100 * E["rigid23"], 100 * E["merge"],
            fid.get(rgb_row, np.nan)]


def line(label, v, sd=None):
    cells = [FMT[j].format(x) + ("" if sd is None else f" +- {sd[j]:.2f}") for j, x in enumerate(v)]
    return f"{label:<26s}" + "".join(f"{c:>16s}" for c in cells)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", nargs="+", required=True, help="run directories")
    rows, fid = load(ap.parse_args().run)
    gens = sorted((r for r in rows if r.startswith("gen_")), key=lambda r: int(r[4:]))
    wm = np.array([values(rows, fid, g, g) for g in gens])
    print(f"{'':<26s}" + "".join(f"{c:>16s}" for c in COLS))
    if "perc" in rows:
        print(line("Tokenizer", values(rows, fid, "perc", "recon")))
    if gens:
        print(line(f"World model ({gens[0]})", wm[0], wm.std(0, ddof=1) if len(gens) > 1 else None))


if __name__ == "__main__":
    main()
