#!/bin/bash
# Tests hydro_cuda.cu on a machine with an NVIDIA GPU, e.g. Google Colab.
# Put hydro_cuda.cu and hydro.c in this folder, then: bash test_on_gpu.sh
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader
nvcc --version | grep release
nproc | sed 's/$/ CPU threads/'
nvcc -O2 -o hydro_cuda hydro_cuda.cu || exit 1
echo "nvcc: compiled"
command -v mpicc >/dev/null || (apt-get -qq update && apt-get -qq install -y openmpi-bin libopenmpi-dev) >/dev/null 2>&1
mpicc -O2 -std=gnu11 -fopenmp -o hydro hydro.c -lm || exit 1
export OMPI_ALLOW_RUN_AS_ROOT=1 OMPI_ALLOW_RUN_AS_ROOT_CONFIRM=1
cpu() { mpirun --oversubscribe -np 1 ./hydro "$@" </dev/null | grep RESULT; }

echo "--- same answer as hydro.c?"
for t in "street 600" "dam 700" "river 400" "flat 400" "lake 400"; do
  set -- $t
  ./hydro_cuda 64 $2 $1 g.txt >/dev/null || exit 1
  cpu 64 $2 1 $1 c.txt >/dev/null
  paste -d' ' g.txt c.txt | awk -v s=$1 'NR>1{for(k=1;k<5;k++){d=$k-$(k+4); if(d<0)d=-d; if(d>m)m=d}; n++}
    END{printf "%-7s %d cells, largest difference %.6f  %s\n", s, n, m, (n==4096 && m<0.001) ? "PASS" : "CHECK"}'
done

echo "--- time for 100 steps of the dam scene (seconds, best of 3; CPU at N=1024 runs once)"
best() { for i in $(seq ${R:-3}); do "$@" | sed -n 's/.* time=\([^ ]*\) .*/\1/p'; done | sort -n | head -1; }
for n in 256 512 1024 2048; do
  g=$(best ./hydro_cuda $n 100 dam g.txt)
  if [ $n -le 1024 ]; then c=$(R=$([ $n = 1024 ] && echo 1 || echo 3) best cpu $n 100 1 dam c.txt); else c=-; fi
  echo "$n $g $c" | awk '{printf "N=%-5d GPU %.4f  1 CPU core %s  %s\n", $1, $2, $3, $3=="-" ? "" : sprintf("GPU is %.1f x faster", $3/$2)}'
done
echo FINISHED
