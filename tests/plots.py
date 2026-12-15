#!/usr/bin/env python3
"""Make the report figures from results/*.csv into plots/*.png.
Uses results/final_*.csv when present, otherwise the earlier runs.
Points = median, error bars = standard deviation of the trials."""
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

def finish(name, xlabel, ylabel, title, logx=True, logy=True):
    if logx: plt.xscale("log", base=2)
    if logy: plt.yscale("log")
    plt.xlabel(xlabel); plt.ylabel(ylabel); plt.title(title, fontsize=10)
    plt.grid(alpha=0.3); plt.legend(fontsize=7); plt.tight_layout()
    plt.savefig(os.path.join(OUT, name), dpi=150); plt.close()
    print("wrote", name)

# 1. CPU strong scaling (time vs threads) at 2^30 and 2^34
gS = load(pick("final_strong.csv", "phase2b_strong.csv"))
for bits in (30, 34):
    plt.figure(figsize=(6, 4))
    for m in ("omp_ripple", "cla_serial", "cla_ks", "cla_bk", "vadd", "vadd_nt"):
        xs, ys, es = [], [], []
        for t in threads_of(gS, m, bits):
            a, s = med(gS, m, bits, t)
            xs.append(t); ys.append(a * 1e3); es.append(s * 1e3)
        if xs: plt.errorbar(xs, ys, yerr=es, marker="o", ms=3, capsize=2, label=m)
    for m, ls in (("seq", "--"), ("gmp", ":")):
        a, _ = med(gS, m, bits, 1)
        if a: plt.axhline(a * 1e3, ls=ls, color="k", lw=1, label=m + " (1 core)")
    finish("cpu_strong_%d.png" % bits, "threads", "time (ms)", "CPU strong scaling, $2^{%d}$ bits" % bits)

# 2. speedup and efficiency at 2^34 (vs own seq and vs GMP)
seq, _ = med(gS, "seq", 34, 1); gmp, _ = med(gS, "gmp", 34, 1)
if seq and gmp:
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.6))
    for m in ("omp_ripple", "cla_bk"):
        ts = threads_of(gS, m, 34)
        tm = [med(gS, m, 34, t)[0] for t in ts]
        ax[0].plot(ts, [seq / x for x in tm], "o-", ms=3, label=m + " vs seq")
        ax[0].plot(ts, [gmp / x for x in tm], "s--", ms=3, label=m + " vs GMP")
        ax[1].plot(ts, [100 * seq / x / t for x, t in zip(tm, ts)], "o-", ms=3, label=m)
    ax[0].plot([1, 128], [1, 128], "k:", lw=1, label="ideal")
    for a, yl in ((ax[0], "speedup"), (ax[1], "efficiency (%) vs seq")):
        a.set_xscale("log", base=2); a.set_xlabel("threads"); a.set_ylabel(yl); a.grid(alpha=0.3); a.legend(fontsize=7)
    ax[0].set_yscale("log", base=2)
    fig.suptitle("Speedup and efficiency, $2^{34}$ bits", fontsize=10); fig.tight_layout()
    fig.savefig(os.path.join(OUT, "cpu_speedup_34.png"), dpi=150); plt.close(fig); print("wrote cpu_speedup_34.png")

# 3. crossover: best time vs size
gC = load(pick("final_cross.csv", "step2_cross_cpu.csv"))
gG = load(pick("final_gpu_add.csv", "step2_cross_gpu.csv"))
sizes = list(range(16, 29, 2))
plt.figure(figsize=(6, 4))
for label, f in (("GMP (1 core)", lambda b: med(gC, "gmp", b, 1)[0]),
                 ("own seq (1 core)", lambda b: med(gC, "seq", b, 1)[0]),
                 ("omp_ripple (best threads)", lambda b: best(gC, "omp_ripple", b)[0]),
                 ("cla_serial (best threads)", lambda b: best(gC, "cla_serial", b)[0]),
                 ("GPU ripple kernel (MIG slice)", lambda b: med(gG, "gpu_ripple", b, 14)[0]),
                 ("GPU ripple end-to-end (MIG slice)", lambda b: med(gG, "gpu_ripple_e2e", b, 14)[0])):
    xs = [b for b in sizes if f(b)]
    if xs: plt.plot([2 ** b for b in xs], [f(b) * 1e6 for b in xs], "o-", ms=3, label=label)
finish("crossover.png", "operand size (bits)", "time (us)", "When does parallel addition beat GMP?")

# 4. modeled bandwidth of every method at the largest size, with ceilings
fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
cpu = [(m,) + best(gS, m, 34) for m in ("seq", "gmp", "omp_ripple", "cla_serial", "cla_bk", "vadd", "vadd_nt", "copy")]
cpu = [(m, BYTES[m] * 2 ** 28 / t / 1e9) for m, t, _ in cpu if t]
ax[0].bar([c[0] for c in cpu], [c[1] for c in cpu]); ax[0].axhline(409.6, color="r", ls="--", label="theoretical 409.6 GB/s")
ax[0].set_title("CPU node, $2^{34}$ bits (best thread count)", fontsize=9)
gpu = [(m,) + best(gG, m, 33) for m in ("gpu_vadd", "gpu_ripple", "gpu_cla", "gpu_cla_bk", "gpu_cub")]
gpu = [(m, BYTES[m] * 2 ** 27 / t / 1e9) for m, t, _ in gpu if t]
ax[1].bar([c[0] for c in gpu], [c[1] for c in gpu]); ax[1].axhline(242, color="r", ls="--", label="MIG slice peak ~242 GB/s")
ax[1].set_title("GPU (A100 MIG 1g.10gb), $2^{33}$ bits", fontsize=9)
for a in ax:
    a.set_ylim(0, 480 if a is ax[0] else 280); a.set_ylabel("modeled GB/s"); a.tick_params(axis="x", rotation=45, labelsize=7); a.legend(fontsize=7, loc="upper left"); a.grid(alpha=0.3, axis="y")
fig.tight_layout(); fig.savefig(os.path.join(OUT, "bandwidth.png"), dpi=150); plt.close(fig); print("wrote bandwidth.png")

# 5. multi-operand (carry save) on the CPU: time vs k
gM = load(pick("final_madd_k.csv", "step5_tree.csv"))
gMs = load(pick("final_madd_k.csv", "phase4_madd.csv"))
for bits in (26, 30, 32):
    plt.figure(figsize=(6, 4))
    for m in ("madd_repeated", "madd_tree", "madd_tree_blk", "madd_word"):
        ks = sorted({int(k[2].split("_k")[1]) for k in gM if k[1] == m and k[3] == bits and k[4] == 32 and k[2].startswith("random")})
        ys = [med(gM, m, bits, 32, "random_k%d" % k)[0] for k in ks]
        if ks: plt.plot(ks, [y * 1e3 for y in ys], "o-", ms=3, label=m + " (32 thr)")
    ks = sorted({int(k[2].split("_k")[1]) for k in gMs if k[1] == "madd_seq" and k[3] == bits and k[2].startswith("random")})
    if ks: plt.plot(ks, [med(gMs, "madd_seq", bits, 1, "random_k%d" % k)[0] * 1e3 for k in ks], "k--", lw=1, label="madd_seq (1 core)")
    finish("cpu_madd_%d.png" % bits, "number of operands k", "time (ms)", "CPU multi-operand addition, $2^{%d}$ bits per operand" % bits)

# 6. multi-operand on the GPU
gGM = load(pick("final_gpu_madd.csv", "phase4_gpu_madd.csv"))
plt.figure(figsize=(6, 4))
for bits in (26, 30):
    for m in ("gpu_madd_repeated", "gpu_madd_word"):
        ks = sorted({int(k[2].split("_k")[1]) for k in gGM if k[1] == m and k[3] == bits and k[2].startswith("random")})
        if ks: plt.plot(ks, [med(gGM, m, bits, 14, "random_k%d" % k)[0] * 1e3 for k in ks], "o-", ms=3, label="%s $2^{%d}$" % (m, bits))
finish("gpu_madd.png", "number of operands k", "kernel time (ms)", "GPU multi-operand addition (MIG slice)")

# 7. thread placement
gB = load(pick("final_bind.csv", "phase2b_bind.csv"))
plt.figure(figsize=(6, 4))
for bind in ("spread", "close"):
    for m in ("omp_ripple", "vadd"):
        ts = threads_of(gB, m, 32, bind=bind)
        if ts: plt.plot(ts, [BYTES[m] * 2 ** 26 / med(gB, m, 32, t, bind=bind)[0] / 1e9 for t in ts], "o-", ms=3, label="%s %s" % (m, bind))
finish("placement.png", "threads", "modeled GB/s", "Thread placement, $2^{32}$ bits", logy=False)

# 8. carry patterns
gP = load(pick("final_pattern.csv", "phase2b_pattern.csv")); gGP = load(pick("final_gpu_pattern.csv"))
fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
for a, g, ms, bits, thr, title in ((ax[0], gP, ("omp_ripple", "cla_serial", "cla_bk"), 34, 64, "CPU, $2^{34}$ bits, 64 threads"),
                                   (ax[1], gGP, ("gpu_ripple", "gpu_cla", "gpu_cub"), 30, 14, "GPU kernel, $2^{30}$ bits")):
    for i, p in enumerate(("random", "mixed", "chain")):
        vals = [med(g, m, bits, thr, p)[0] or 0 for m in ms]
        a.bar([j + 0.27 * i for j in range(len(ms))], [v * 1e3 for v in vals], width=0.27, label=p)
    a.set_xticks([j + 0.27 for j in range(len(ms))]); a.set_xticklabels(ms, fontsize=8)
    a.set_ylabel("time (ms)"); a.set_title(title, fontsize=9); a.legend(fontsize=7, loc="upper left"); a.grid(alpha=0.3, axis="y")
fig.tight_layout(); fig.savefig(os.path.join(OUT, "patterns.png"), dpi=150); plt.close(fig); print("wrote patterns.png")

# 9. warm vs cold cache at 2^30
gW = load(pick("final_warm31.csv", "final_warm.csv", "step3_warm.csv")); gK = load(pick("final_cold31.csv", "final_cold.csv", "step3_cold.csv"))
plt.figure(figsize=(6, 4))
for g, tag, ls in ((gW, "warm", "-"), (gK, "cold", "--")):
    for m in ("omp_ripple", "cla_serial", "vadd"):
        ts = threads_of(g, m, 30)
        if ts: plt.plot(ts, [med(g, m, 30, t)[0] * 1e3 for t in ts], "o" + ls, ms=3, label="%s %s" % (m, tag))
finish("warm_cold.png", "threads", "time (ms)", "Warm vs cold cache, $2^{30}$ bits")

# 10. GPU block scans (relative to warp-shuffle Kogge-Stone)
plt.figure(figsize=(6, 4))
bs = [b for b in range(16, 34) if med(gG, "gpu_cla", b, 14)[0]]
for m in ("gpu_cla_kss", "gpu_cla_bk", "gpu_cub", "gpu_ripple"):
    xs = [b for b in bs if med(gG, m, b, 14)[0]]
    if xs: plt.plot([2 ** b for b in xs], [med(gG, m, b, 14)[0] / med(gG, "gpu_cla", b, 14)[0] for b in xs], "o-", ms=3, label=m)
plt.axhline(1.0, color="k", lw=1, label="gpu_cla (shuffle Kogge-Stone)")
finish("gpu_scans.png", "operand size (bits)", "time relative to gpu_cla (lower = faster)", "GPU scan variants", logy=False)

# 11. MPI across nodes (data of record: job 125451). Two honest panels.
gX = load(pick("step7_mpi2.csv", "step7_mpi.csv"))
CONFINED_1NODE_2_32 = 0.0534   # one confined 15-core node alone, 2^32 bits (job 125451 per-node check)
fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
for i, b in enumerate((30, 34)):
    for j, m in enumerate(("mpi_scan", "mpi_chain")):
        t, _ = med(gX, m, b, 60, "random_r4")
        if t: ax[0].bar(i + 0.4 * j, t * 1e3, width=0.4, color="C%d" % j, label=m if i == 0 else None)
ax[0].set_xticks([0.2, 1.2]); ax[0].set_xticklabels(["$2^{30}$ bits", "$2^{34}$ bits"])
ax[0].set_yscale("log"); ax[0].set_ylabel("time (ms)")
ax[0].set_title("4 nodes x 15 threads: Exscan vs serial carry chain", fontsize=9)
ys = [CONFINED_1NODE_2_32, med(gX, "mpi_scan", 33, 30, "random_r2")[0], med(gX, "mpi_scan", 34, 60, "random_r4")[0]]
ax[1].plot([1, 2, 4], [y * 1e3 if y else float("nan") for y in ys], "o-", label="mpi_scan, $2^{32}$ bits per node")
ax[1].set_ylim(0, 70); ax[1].set_xticks([1, 2, 4]); ax[1].set_xlabel("nodes"); ax[1].set_ylabel("time (ms)")
ax[1].set_title("Weak scaling on confined 15-core nodes", fontsize=9)
for a in ax:
    a.grid(alpha=0.3); a.legend(fontsize=7)
fig.tight_layout(); fig.savefig(os.path.join(OUT, "mpi.png"), dpi=150); plt.close(fig); print("wrote mpi.png")
