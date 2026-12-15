#!/usr/bin/env python3
"""Make only plots/mpi.png from results/step7_mpi3.csv (standalone, does not touch other plots).
Run from ~/project/adder:  python3 tests/plot_mpi.py"""
import csv, os, statistics as st
from collections import defaultdict
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

R, OUT = "results", "plots"
os.makedirs(OUT, exist_ok=True)
BYTES = {"seq": 32, "gmp": 32, "omp_ripple": 32, "vadd": 32, "vadd_nt": 24, "copy": 24,
         "cla_serial": 48, "cla_ks": 48, "cla_bk": 48, "gpu_vadd": 24, "gpu_ripple": 24,
         "gpu_cla": 40, "gpu_cla_kss": 40, "gpu_cla_bk": 40, "gpu_cub": 44}

def pick(*names):
    for n in names:
        p = os.path.join(R, n)
        if os.path.exists(p):
            return p
    return None

def load(*paths):
    g = defaultdict(list)
    for p in paths:
        if not p:
            continue
        with open(p) as f:
            for row in csv.DictReader(f):
                k = (row.get("bind", "-"), row["method"], row["pattern"],
                     int(row["log2bits"]), int(row["threads"]))
                g[k].append(float(row["time_s"]))
    return g

def med(g, method, bits, thr, pattern="random", bind="-"):
    v = g.get((bind, method, pattern, bits, thr))
    if not v:
        return None, None
    return st.median(v), (st.stdev(v) if len(v) > 1 else 0.0)

def best(g, method, bits, pattern="random"):
    c = [(st.median(v), k[4]) for k, v in g.items()
         if k[1] == method and k[2] == pattern and k[3] == bits]
    return min(c) if c else (None, None)

def threads_of(g, method, bits, pattern="random", bind="-"):
    return sorted({k[4] for k in g if k[0] == bind and k[1] == method and k[2] == pattern and k[3] == bits})


# 11. MPI across nodes (data of record: job 127910, results/step7_mpi3.csv). Two panels.
gX = load(pick("step7_mpi3.csv", "step7_mpi2.csv", "step7_mpi.csv"))
CONFINED_1NODE_2_32 = 0.0534   # one confined 15-core node alone, 2^32 bits (job 125451 per-node check)
MPI_M = [("mpi_chain", "chain, 1 thread/node"), ("mpi_chain_omp", "chain, 15 threads/node"),
         ("mpi_relay", "relay (add first)"), ("mpi_scan", "Exscan (add first)")]
fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
W = 0.2
for i, (b, pat) in enumerate(((30, "random_r4"), (34, "random_r4"), (34, "chain_r4"))):
    for j, (m, lab) in enumerate(MPI_M):
        t, _ = med(gX, m, b, 60, pat)
        if t: ax[0].bar(i + W * j, t * 1e3, width=W, color="C%d" % j, label=lab if i == 0 else None)
ax[0].set_xticks([0.3, 1.3, 2.3])
ax[0].set_xticklabels(["$2^{30}$ bits", "$2^{34}$ bits", "$2^{34}$ bits\nworst case"])
ax[0].set_yscale("log"); ax[0].set_ylabel("time (ms)")
ax[0].set_title("4 nodes x 15 threads: four MPI versions", fontsize=9)
for j, (m, lab) in enumerate(MPI_M[1:], start=1):
    ys = [CONFINED_1NODE_2_32, med(gX, m, 33, 30, "random_r2")[0], med(gX, m, 34, 60, "random_r4")[0]]
    ax[1].plot([1, 2, 4], [y * 1e3 if y else float("nan") for y in ys], marker="o", color="C%d" % j,
               ls="--" if m == "mpi_relay" else "-", label=lab)
ax[1].set_ylim(0, 180); ax[1].set_xticks([1, 2, 4]); ax[1].set_xlabel("nodes"); ax[1].set_ylabel("time (ms)")
ax[1].set_title("Weak scaling, $2^{32}$ bits per node (confined 15-core nodes)", fontsize=9)
for a in ax:
    a.grid(alpha=0.3); a.legend(fontsize=7)
fig.tight_layout(); fig.savefig(os.path.join(OUT, "mpi.png"), dpi=150); plt.close(fig); print("wrote mpi.png")
