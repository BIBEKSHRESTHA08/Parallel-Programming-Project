#!/bin/bash
# FINAL GPU data of record (classgpu, A100 MIG 1g.10gb slice)
cd ~/project/adder
module purge
module load cuda/12.6.0 gcc/13.2.0
export LD_LIBRARY_PATH=$(echo "$LD_LIBRARY_PATH" | tr ":" "\n" | grep -v stubs | paste -sd: -)
echo "host: $(hostname)  date: $(date)"
nvidia-smi -L | head -3
./bin/bench_gpu -T      || { echo "GPU TESTS FAILED - stopping"; exit 1; }
./bin/bench_gpu_madd -T || { echo "GPU MADD TESTS FAILED - stopping"; exit 1; }
H="method,pattern,log2bits,threads,trial,time_s,gbit_s,eff_GBps,verified"

OUT=results/final_gpu_add.csv; echo "$H" > $OUT
for b in 16 18 20 22 24 26 28 30 32 33; do
  for m in gpu_vadd gpu_ripple gpu_cla gpu_cla_kss gpu_cla_bk gpu_cub; do
    ./bin/bench_gpu -m $m -b $b -r 11 >> $OUT 2>/dev/null || echo "FAILED $m $b"
  done
done
OUT=results/final_gpu_pattern.csv; echo "$H" > $OUT
for p in random chain mixed; do
  for m in gpu_ripple gpu_cla gpu_cub; do
    ./bin/bench_gpu -m $m -b 30 -r 11 -p $p >> $OUT 2>/dev/null || echo "FAILED $m $p"
  done
done
OUT=results/final_gpu_madd.csv; echo "$H" > $OUT
for b in 26 30; do
  if [ $b -eq 26 ]; then KS="3 4 8 16 32 64 128 256"; else KS="3 4 8 16 32"; fi
  for k in $KS; do
    for m in gpu_madd_repeated gpu_madd_word; do
      ./bin/bench_gpu_madd -m $m -b $b -k $k -r 7 >> $OUT 2>/dev/null || echo "FAILED $m $b $k"
    done
  done
done
for m in gpu_madd_repeated gpu_madd_word; do
  ./bin/bench_gpu_madd -m $m -b 30 -k 16 -r 7 -p max >> $OUT 2>/dev/null || echo "FAILED $m max"
done
echo "done"
python3 tests/summarize.py results/final_gpu_*.csv > results/final_gpu_summary.txt
wc -l results/final_gpu_summary.txt
