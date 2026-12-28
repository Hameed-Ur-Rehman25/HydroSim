# HydroSim. "./run.sh" builds and starts everything.
#
# If .tools/mpi exists (Open MPI + OpenMP from conda), it is used.
# Otherwise mpicc from the PATH is used with -fopenmp (Linux, GCC).

CFLAGS = -O2 -Wall -Wextra -std=gnu11
T = $(CURDIR)/.tools/mpi
ifneq ($(wildcard $(T)/bin/mpicc),)
  export PATH := $(T)/bin:$(PATH)
  export OMPI_CC = /usr/bin/clang
  MPICC = $(T)/bin/mpicc
  OMP = -Xpreprocessor -fopenmp -I$(T)/include
  LIBS = -L$(T)/lib -lomp -lm
else
  MPICC = mpicc
  OMP = -fopenmp
  LIBS = -lm
endif

hydro: src/hydro.c
	$(MPICC) $(CFLAGS) $(OMP) -o $@ $< $(LIBS)

check: hydro
	@./check.sh

bench: hydro
	@./bench.sh

# Simple 2D viewer in C (macOS GLUT)
viewer/viewer: viewer/viewer.c
	clang -O2 -Wall -Wno-deprecated-declarations -o $@ $< -framework GLUT -framework OpenGL

clean:
	rm -f hydro viewer/viewer *.tmp state.txt state.bin ground.bin bed.txt \
	      commands.txt *.log bench_state.txt bench_raw.txt

.PHONY: check bench clean
