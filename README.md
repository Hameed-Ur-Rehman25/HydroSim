# HydroSim

**A hybrid parallel flood simulator in C, using MPI, OpenMP and CUDA.**

HydroSim simulates water flowing through a street, a dam and a river, and shows
it live in 3D in the browser. It was built as a university project for Parallel
and Distributed Computing. It is for teaching, not for real flood prediction.

![Flooded street in the 3D view](screenshots/1-street-flood.jpg)

| Dam break | River |
|---|---|
| ![Water bursting through a dam gate](screenshots/3-dam-break.jpg) | ![A winding river seen from above](screenshots/4-river.jpg) |

## Highlights

- **Hybrid parallel solver:** MPI splits the grid between processes, and OpenMP splits each part between threads.
- **Load balancing:** slow processes give rows to faster ones while the program runs.
- **CUDA version:** up to 39.7 times faster on a Tesla T4 than on one CPU core of the same machine.
- **Live 3D view:** pour water, place blocks, open the dam gate, and change rain, inflow and viscosity.
- **Tested:** parallel runs give exactly the same result as sequential runs, and a dam break matches the exact solution.

## Quick start

You need a C compiler, an MPI library, OpenMP, Python 3 and a browser with WebGL2.

```sh
# Ubuntu
sudo apt install build-essential openmpi-bin libopenmpi-dev python3

git clone https://github.com/Hameed-Ur-Rehman25/HydroSim.git
cd HydroSim
./run.sh            # or: ./run.sh dam, ./run.sh river
```

Then open http://127.0.0.1:8765/web/. Press Ctrl-C to stop. You can change the
defaults: `N=256 RANKS=4 THREADS=1 PORT=8765 ./run.sh`.

**macOS:** Apple's compiler has no OpenMP of its own. The Makefile looks for Open
MPI and llvm-openmp in `.tools/mpi`, which you can create with conda:

```sh
conda create -p .tools/mpi -c conda-forge openmpi llvm-openmp
```

HydroSim was developed and tested on macOS (Intel). The CPU solver and the CUDA
version were also built and run on Google Colab (Linux). The full 3D view has
not been tested on Linux.

## Controls

| Input | Action |
|---|---|
| Drag | pour water |
| Right-drag or Shift-drag | turn the view |
| Wheel | zoom |
| Right-click / middle-click | place / remove a block |
| Panel | scene, colour view, pause, reset, gate, rain, inflow, viscosity, speed |

The solver log is at the bottom left of the page and in `solver.log`.

## How it works

The ground is a grid of 1 m cells. Each cell stores water depth, speed in two
directions and dye. One time step does this:

1. Every process finds its fastest wave, and `MPI_Allreduce` picks the largest to set a safe step size.
2. Neighbouring processes swap 2 ghost rows with `MPI_Irecv` and `MPI_Isend`.
3. OpenMP threads compute the flow through every cell face, then update the cells. Flows are stored first and applied after, so no two threads write the same cell.
4. Steps 2 and 3 run a second time for second-order accuracy.
5. Rain, inflow, drains and ground friction are added.

Every 20 steps the processes compare their computing time. If the slowest is more
than 1.1 times the average, rows move to faster processes with `MPI_Alltoallv`.

**Numerical method:** shallow water equations, finite volume, MUSCL
reconstruction, HLL flux, hydrostatic reconstruction for uneven ground, Heun time
stepping and Manning friction.

## Performance

Dam scene, 512 x 512 cells, 100 steps, fastest of 4 to 5 runs on a 4-core Intel Mac:

| Mode | Processes x threads | Time (s) | Speedup | Efficiency | MPI time |
|---|---|---|---|---|---|
| Sequential | 1 x 1 | 5.137 | 1.00 | 1.00 | 0% |
| OpenMP | 1 x 4 | 1.533 | 3.35 | 0.84 | 0% |
| MPI, no balancing | 4 x 1 | 1.988 | 2.58 | 0.65 | 45.6% |
| MPI, balanced | 4 x 1 | 1.681 | 3.06 | 0.76 | 24.2% |
| Hybrid, no balancing | 2 x 2 | 1.720 | 2.99 | 0.75 | 34.7% |
| Hybrid, balanced | 2 x 2 | 1.561 | 3.29 | 0.82 | 17.6% |

MPI time includes waiting for slower processes. Other programs were open, so small
differences are not meaningful. All results, including the evenly loaded `flat`
scene, are in [`bench_results.csv`](bench_results.csv).

**CUDA** on a Tesla T4, compared with one CPU core of the same Google Colab machine:

| Grid | GPU (s) | 1 CPU core (s) | Speedup |
|---|---|---|---|
| 256 x 256 | 0.074 | 2.11 | 28.7 |
| 512 x 512 | 0.251 | 8.93 | 35.5 |
| 1024 x 1024 | 0.986 | 39.16 | 39.7 |

See [`cuda/README.md`](cuda/README.md) to run it yourself.

## Tests and benchmark

```sh
make check          # correctness tests
make bench          # times all modes
```

`mpirun` must be on your PATH. `make check` tests that:

- sequential and parallel runs give identical files in four scenes, also while rows move between processes
- still water around an island stays still
- a flat dam break gives the exact depth of 1.4536 m and loses no water

To run the solver without the 3D view:

```sh
mpirun -np 4 ./hydro 512 100 1 dam state.txt     # grid, steps, threads, scene, output
```

Scenes are `street`, `dam`, `river`, `flat` and `lake`. Set `BALANCE=0` to turn load balancing off.

## Project structure

| Path | Contents |
|---|---|
| `src/hydro.c` | MPI + OpenMP solver |
| `cuda/` | CUDA version, GPU test and Google Colab notebook |
| `web/`, `serve.py` | 3D view (WebGL2, no libraries) and its local server |
| `compare/` | page that compares all versions |
| `viewer/viewer.c` | older 2D viewer for macOS (`make viewer/viewer`) |
| `check.sh`, `bench.sh` | tests and benchmark |

## Limits

- Water is averaged over its depth, so there are no splashes or curling waves.
- Ripples, foam, rain streaks and trees are only visual. They do not affect the water.
- Default rain (720 mm/h) is far heavier than real rain, so that it shows quickly.
- CPU speedup was measured on one 4-core computer. It was not tested on a cluster.

## Credits

Built with help from Claude, an AI coding assistant.
