#!/bin/bash
# Warm vs cold cache at 2^30 again, with 31 trials (was 7) because the cold runs
# were noisy (rsd 27-44%). Same node type, same settings as final.sh step 5.
cd ~/project/adder
module purge
module load gcc/14.2.0
export OMP_DYNAMIC=false OMP_PLACES=cores OMP_PROC_BIND=spread
R=31
echo "host: $(hostname)  date: $(date)  cores given: $(nproc)"
echo "load at start: $(uptime)"
./bin/test_omp || { echo "OMP TESTS FAILED - stopping"; exit 1; }

HDR=$(./bin/bench_add -m seq -b 16 -r 1 -H | head -1)
OUT=results/final_warm31.csv;  echo "$HDR" > $OUT
OUTC=results/final_cold31.csv; echo "$HDR" > $OUTC
for t in 1 8 16 32 64 128; do
  export OMP_NUM_THREADS=$t
  ./bin/bw_ceiling -b 30 -r $R >> $OUT
  ./bin/bw_ceiling -b 30 -r $R -C >> $OUTC
  for m in omp_ripple cla_serial; do
    ./bin/bench_add -m $m -b 30 -r $R >> $OUT
    ./bin/bench_add -m $m -b 30 -r $R -C >> $OUTC
  done
done
echo "load at end: $(uptime)"
echo "done"
python3 tests/summarize.py results/final_warm31.csv results/final_cold31.csv
