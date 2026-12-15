#!/bin/bash
# FINAL CPU data of record: whole Milan node (128 cores), spread, 7 trials (21 for small sizes)
cd ~/project/adder
module purge
module load gcc/14.2.0
export OMP_DYNAMIC=false OMP_PLACES=cores OMP_PROC_BIND=spread
R=7
echo "host: $(hostname)  date: $(date)  cores given: $(nproc)"
lscpu | grep -E "Model name|^CPU\(s\)|Socket|NUMA node\(s\)|MHz"
grep Cpus_allowed_list /proc/self/status
echo "load at start: $(uptime)"
./bin/test_omp  || { echo "OMP TESTS FAILED - stopping"; exit 1; }
./bin/test_madd || { echo "MADD TESTS FAILED - stopping"; exit 1; }

HDR=$(./bin/bench_add -m seq -b 16 -r 1 -H | head -1)
THREADS="1 2 4 8 16 32 64 128"
METHODS="omp_ripple cla_serial cla_ks cla_bk"

# 1. strong scaling (two operands) + ceilings
OUT=results/final_strong.csv; echo "$HDR" > $OUT
for b in 24 30 34; do
  export OMP_NUM_THREADS=1
  for m in seq gmp; do ./bin/bench_add -m $m -b $b -r $R >> $OUT; done
  for t in $THREADS; do
    export OMP_NUM_THREADS=$t
    for v in add add_nt copy; do ./bin/bw_ceiling -b $b -v $v -r $R >> $OUT; done
    for m in $METHODS; do ./bin/bench_add -m $m -b $b -r $R >> $OUT || echo "FAILED $m $b $t"; done
  done
done

# 2. crossover sweep 2^16..2^28 (21 trials)
OUT=results/final_cross.csv; echo "$HDR" > $OUT
for b in 16 18 20 22 24 26 28; do
  export OMP_NUM_THREADS=1
  for m in seq gmp; do ./bin/bench_add -m $m -b $b -r 21 >> $OUT; done
  for t in 1 2 4 8 16 32 64 128; do
    export OMP_NUM_THREADS=$t
    for m in omp_ripple cla_serial; do ./bin/bench_add -m $m -b $b -r 21 >> $OUT || echo "FAILED $m $b $t"; done
  done
done

# 3. weak scaling (2^26 bits per thread)
OUT=results/final_weak.csv; echo "$HDR" > $OUT
for k in 0 1 2 3 4 5 6 7; do
  export OMP_NUM_THREADS=$((1 << k))
  ./bin/bw_ceiling -b $((26 + k)) -r $R >> $OUT
  for m in $METHODS; do ./bin/bench_add -m $m -b $((26 + k)) -r $R >> $OUT || echo "FAILED $m weak $k"; done
done

# 4. carry patterns (64 threads)
OUT=results/final_pattern.csv; echo "$HDR" > $OUT
export OMP_NUM_THREADS=64
for b in 30 34; do for p in random chain mixed; do
  for m in $METHODS; do ./bin/bench_add -m $m -b $b -r $R -p $p >> $OUT || echo "FAILED $m $p"; done
done; done

# 5. warm vs cold cache at 2^30
OUT=results/final_warm.csv;  echo "$HDR" > $OUT
OUTC=results/final_cold.csv; echo "$HDR" > $OUTC
for t in 1 8 16 32 64 128; do
  export OMP_NUM_THREADS=$t
  ./bin/bw_ceiling -b 30 -r $R >> $OUT
  ./bin/bw_ceiling -b 30 -r $R -C >> $OUTC
  for m in omp_ripple cla_serial; do
    ./bin/bench_add -m $m -b 30 -r $R >> $OUT
    ./bin/bench_add -m $m -b 30 -r $R -C >> $OUTC
  done
done

# 6. thread placement at 2^32
OUT=results/final_bind.csv; echo "bind,$HDR" > $OUT
for bind in spread close; do
  export OMP_PROC_BIND=$bind
  for t in 8 16 32 64 128; do
    export OMP_NUM_THREADS=$t
    ./bin/bw_ceiling -b 32 -r $R | sed "s/^/$bind,/" >> $OUT
    for m in omp_ripple cla_bk; do ./bin/bench_add -m $m -b 32 -r $R | sed "s/^/$bind,/" >> $OUT; done
  done
done
export OMP_PROC_BIND=spread

# 7. multi-operand (carry save): k sweep (32 threads) + sequential reference
MHDR=$(./bin/bench_madd -m madd_seq -b 16 -k 3 -r 1 -H | head -1)
OUT=results/final_madd_k.csv; echo "$MHDR" > $OUT
for b in 26 30 32; do
  case $b in
    26) KS="3 4 8 16 32 64 128 256" ;;
    30) KS="3 4 8 16 32 64" ;;
    32) KS="3 4 8 16" ;;
  esac
  for k in $KS; do
    OMP_NUM_THREADS=1 ./bin/bench_madd -m madd_seq -b $b -k $k -r $R >> $OUT || echo "FAILED seq $b $k"
    export OMP_NUM_THREADS=32
    for m in madd_repeated madd_tree madd_tree_blk madd_word; do
      ./bin/bench_madd -m $m -b $b -k $k -r $R >> $OUT || echo "FAILED $m $b $k"
    done
  done
done

# 8. multi-operand strong scaling (k = 16) and worst-case data
OUT=results/final_madd_strong.csv; echo "$MHDR" > $OUT
for b in 30 32; do
  for t in $THREADS; do
    export OMP_NUM_THREADS=$t
    for m in madd_repeated madd_tree_blk madd_word; do
      ./bin/bench_madd -m $m -b $b -k 16 -r $R >> $OUT || echo "FAILED $m $b $t"
    done
  done
done
OUT=results/final_madd_max.csv; echo "$MHDR" > $OUT
export OMP_NUM_THREADS=32
for m in madd_repeated madd_tree madd_tree_blk madd_word; do
  ./bin/bench_madd -m $m -b 30 -k 16 -r $R -p max >> $OUT || echo "FAILED $m max"
done

echo "load at end: $(uptime)"
echo "done"
python3 tests/summarize.py results/final_*.csv > results/final_summary.txt
wc -l results/final_summary.txt
