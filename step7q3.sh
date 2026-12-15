#!/bin/bash
#PBS -N step7q3
#PBS -q class
#PBS -W group_list=classq
#PBS -l select=4:ncpus=15:mpiprocs=1:mem=16gb:cpuchip=Milan
#PBS -l place=scatter
#PBS -l walltime=01:00:00
#PBS -j oe
# Step 7C: fair MPI baselines (1 rank per node, 15 OpenMP threads each)
#   mpi_chain     : serial carry across nodes, 1 thread per node   (old baseline)
#   mpi_chain_omp : serial carry across nodes, 15 threads per node (no speculation)
#   mpi_relay     : speculative add, carry passed with Send/Recv   (O(P) messages)
#   mpi_scan      : speculative add, carry with MPI_Exscan         (O(log P))
cd ~/project/adder
module purge
module load openmpi/4.1.7-gcc12
export OMP_DYNAMIC=false OMP_PROC_BIND=spread OMP_PLACES=cores
echo "host: $(hostname)  date: $(date)"
NODES=$(sort -u $PBS_NODEFILE | wc -l)
CPN=${NCPUS:-15}
echo "nodes: $NODES   cores per node: $CPN"
MPI="mpirun --mca btl ^openib --oversubscribe --hostfile $PBS_NODEFILE --bind-to none -x OMP_NUM_THREADS -x OMP_PROC_BIND -x OMP_PLACES -x OMP_DYNAMIC"
export OMP_NUM_THREADS=$CPN
$MPI -np $NODES --map-by ppr:1:node sh -c 'echo "$(hostname) cores=$(nproc) $(grep Cpus_allowed_list /proc/self/status)"'
for N in 1 2 4; do
  [ $N -gt $NODES ] && break
  $MPI -np $N --map-by ppr:1:node ./bin/mpi_add -T || { echo "MPI TESTS FAILED (N=$N) - stopping"; exit 1; }
done

OUT=results/step7_mpi3.csv
echo "method,pattern,log2bits,threads,trial,time_s,gbit_s,eff_GBps,verified" > $OUT
METHODS="mpi_scan mpi_relay mpi_chain_omp mpi_chain"
# A. strong scaling, random input
for b in 30 34; do
  for N in 1 2 4; do
    [ $N -gt $NODES ] && break
    for m in $METHODS; do
      $MPI -np $N --map-by ppr:1:node ./bin/mpi_add -m $m -b $b -r 7 >> $OUT || echo "FAILED $m $b $N"
    done
  done
done
# B. worst-case input (carry runs through every limb), 4 nodes
for m in $METHODS; do
  $MPI -np $NODES --map-by ppr:1:node ./bin/mpi_add -m $m -b 34 -p chain -r 7 >> $OUT || echo "FAILED chain $m"
done
# C. weak scaling: 2^32 bits per node
for N in 1 2 4; do
  [ $N -gt $NODES ] && break
  case $N in 1) e=0 ;; 2) e=1 ;; 4) e=2 ;; esac
  for m in mpi_scan mpi_relay mpi_chain_omp; do
    $MPI -np $N --map-by ppr:1:node ./bin/mpi_add -m $m -b $((32 + e)) -r 7 >> $OUT || echo "FAILED weak $m $N"
  done
done
echo "done"
python3 tests/summarize.py $OUT
