#!/usr/bin/env python3
"""Summary per (bind, method, pattern, size, threads):
  n        number of trials
  median_s median time,  min_s minimum time
  rsd%     relative standard deviation = stdev / mean * 100  (error bar)
  B/limb   modeled memory traffic per 64-bit limb of the result
  GB/s     modeled traffic / median time

Traffic model (bytes per limb):
  CPU: every written array is also read first (write-allocate): +8 B per written array.
  GPU: no write-allocate.
  *_e2e: bytes over PCIe (k inputs in + 1 result out).
  k = number of operands (from pattern "<pat>_k<k>"), 2 for two-operand adders."""
import csv, sys, statistics as st
from collections import defaultdict

def model_bytes(method, pattern):
    k = int(pattern.split("_k")[1]) if "_k" in pattern else 2
    if method.endswith("_e2e"):
        return 8 * (k + 1)
    table = {
        "seq": 32, "gmp": 32, "mpi_scan": 32, "mpi_chain": 32, "omp_ripple": 32, "vadd": 32, "vadd_nt": 24, "copy": 24, "triad": 32,
        "cla_serial": 48, "cla_ks": 48, "cla_bk": 48,
        "gpu_vadd": 24, "gpu_ripple": 24, "gpu_cla": 40, "gpu_cla_kss": 40, "gpu_cla_bk": 40, "gpu_cub": 44,
    }
    if method in table:              return table[method]
    if method == "madd_seq":          return 8 * k + 16
    if method == "madd_repeated":     return 32 * (k - 1)
    if method == "madd_tree":         return 56 * (k - 2) + 32
    if method == "madd_tree_blk":     return 8 * k + 64
    if method == "madd_word":         return 8 * k + 64
    if method == "gpu_madd_repeated": return 24 * (k - 1)
    if method == "gpu_madd_word":     return 8 * k + 40
    return None

for path in sys.argv[1:]:
    groups = defaultdict(list)
    with open(path) as f:
        for row in csv.DictReader(f):
            key = (row.get("bind", "-"), row["method"], row["pattern"],
                   int(row["log2bits"]), int(row["threads"]))
            groups[key].append(float(row["time_s"]))
    print("== " + path)
    print("%-6s %-18s %-12s %4s %3s %2s %11s %11s %6s %6s %8s" %
          ("bind", "method", "pattern", "bits", "thr", "n", "median_s", "min_s",
           "rsd%", "B/limb", "GB/s"))
    for key in sorted(groups):
        bind, method, pattern, bits, thr = key
        ts = groups[key]
        med = st.median(ts)
        rsd = 100.0 * st.stdev(ts) / st.mean(ts) if len(ts) > 1 else 0.0
        b = model_bytes(method, pattern)
        limbs = 2 ** (bits - 6)
        gbs = "%8.2f" % (limbs * b / med / 1e9) if b else "       -"
        bstr = "%6d" % b if b else "     -"
        print("%-6s %-18s %-12s %4d %3d %2d %11.6f %11.6f %6.2f %s %s" %
              (bind, method, pattern, bits, thr, len(ts), med, min(ts), rsd, bstr, gbs))
