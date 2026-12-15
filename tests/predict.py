#!/usr/bin/env python3
"""Predicted vs measured time.
Bandwidth is measured with a simple kernel (copy on the CPU, vadd on the GPU).
Predicted time of an adder = bytes it moves / that bandwidth.
Run from ~/project/adder:  python3 tests/predict.py CPU_CSV GPU_CSV"""
import csv, statistics as st, sys
from collections import defaultdict


def best_times(path, bits):
    runs = defaultdict(list)
    with open(path) as f:
        for row in csv.DictReader(f):
            if int(row["log2bits"]) == bits and row["pattern"] == "random":
                runs[(row["method"], int(row["threads"]))].append(float(row["time_s"]))
    best = {}
    for (m, t), times in runs.items():
        med = st.median(times)
        if m not in best or med < best[m][0]:
            best[m] = (med, t)
    return best


def table(title, path, bits, refs, methods):
    n = 2 ** (bits - 6)
    best = best_times(path, bits)
    ref = next((r for r in refs if r[0] in best), None)
    if ref is None:
        print(f"\n{title}: no reference kernel found in {path}")
        return
    bw = ref[1] * n / best[ref[0]][0]
    print(f"\n{title}  ({path}, 2^{bits} bits)")
    print(f"bandwidth measured with {ref[0]}: {bw / 1e9:.0f} GB/s")
    print(f"{'method':12s} {'B/limb':>6s} {'threads':>7s} {'predicted ms':>12s} {'measured ms':>11s} {'ratio':>6s}")
    for m, b in methods:
        if m in best:
            meas, t = best[m]
            pred = b * n / bw
            print(f"{m:12s} {b:6d} {t:7d} {pred * 1e3:12.2f} {meas * 1e3:11.2f} {meas / pred:6.2f}")


cpu_csv = sys.argv[1] if len(sys.argv) > 1 else "results/phase2b_strong.csv"
gpu_csv = sys.argv[2] if len(sys.argv) > 2 else "results/final_gpu_add.csv"

table("CPU", cpu_csv, 34,
      [("copy", 24), ("vadd", 32)],
      [("vadd", 32), ("omp_ripple", 32), ("cla_serial", 48), ("cla_ks", 48), ("cla_bk", 48)])

table("GPU kernel", gpu_csv, 33,
      [("gpu_vadd", 24)],
      [("gpu_vadd", 24), ("gpu_ripple", 24), ("gpu_cla", 40), ("gpu_cla_kss", 40),
       ("gpu_cla_bk", 40), ("gpu_cub", 44)])

