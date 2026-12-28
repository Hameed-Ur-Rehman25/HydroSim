# HydroSim (C, MPI + OpenMP)

A 2D shallow-water simulator for street flooding, dams and rivers. The solver
is written in C and runs in parallel with MPI (the grid is split across
processes) and OpenMP (threads inside each process). A web page shows the
result in 3D. For teaching only, not for real flood prediction.

![Flooded street in the 3D view](screenshots/1-street-flood.jpg)

| Dam break | River |
|---|---|
| ![Dam](screenshots/3-dam-break.jpg) | ![River](screenshots/4-river.jpg) |

## Run

```sh
./run.sh            # or: ./run.sh dam, ./run.sh river
```

This builds the solver, starts it, and opens http://127.0.0.1:8765/web/.
Ctrl-C stops everything. Options: `N=256 RANKS=4 THREADS=1 PORT=8765 ./run.sh`.

| Input | Action |
|---|---|
| Drag | pour water |
| Right-drag or Shift-drag | turn the view |
| Wheel | zoom |
| Right-click / middle-click | place / remove a block |
| Panel | scene, view, pause, reset, gate, rain, inflow, viscosity, speed |

The solver log is at the bottom left of the page and in `solver.log`.

## Files

- `src/hydro.c`: the solver.
- `web/`: the 3D page (WebGL2, no libraries). `serve.py`: its local server.
- `check.sh`, `bench.sh`: tests and benchmark (`make check`, `make bench`).
- `viewer/viewer.c`: older, simple 2D viewer in C (`make viewer/viewer`).

Batch run: `mpirun -np P ./hydro N STEPS THREADS [street|dam|river|flat|lake] [state.txt]`.
Set `BALANCE=0` to turn load balancing off.

## Requirements

A C compiler, an MPI library with OpenMP support, Python 3 and a browser with
WebGL2. On Ubuntu: `sudo apt install build-essential openmpi-bin libopenmpi-dev`.
Built and tested on macOS (Intel) with Open MPI and llvm-openmp from conda-forge,
placed in `.tools/mpi` (not included here because of its size).

## Method

- Finite volume, second order: MUSCL reconstruction, HLL flux, Heun time stepping.
- Hydrostatic reconstruction for uneven ground, Manning friction.
- MPI: rows are split across ranks, with 2 ghost rows swapped by `MPI_Irecv` / `MPI_Isend`.
- OpenMP: loops over rows. Fluxes are computed first and applied after, so threads never write the same cell.

- Load balancing: every 20 steps the ranks compare their computing time. If the slowest is
  more than 1.1 x the average, rows move from slow ranks to fast ones (`MPI_Alltoallv`).

## Screenshots

See `screenshots/` for the speed view and full-size images.

## Checks (`make check`)

- Serial and parallel (4 ranks x 2 threads) results are identical, also while load balancing moves rows.
- Still water around an island stays still.
- A dam break on flat ground matches the exact depth (1.4536 m) and loses no water.

## Benchmark (`make bench`)

512 x 512, 100 steps, on a 4-core Intel Mac. The modes were run in turn, round
after round, and the fastest time of each is shown. Other programs were open,
so small differences between modes are not meaningful.

Dam scene (uneven work):

| mode | ranks x threads | time (s) | speedup | efficiency | comm (%) |
|---|---|---|---|---|---|
| sequential | 1 x 1 | 5.137 | 1.00 | 1.00 | 0.0 |
| OpenMP | 1 x 4 | 1.533 | 3.35 | 0.84 | 0.0 |
| MPI, balancing off | 4 x 1 | 1.988 | 2.58 | 0.65 | 45.6 |
| MPI, balancing on | 4 x 1 | 1.681 | 3.06 | 0.76 | 24.2 |
| hybrid, balancing off | 2 x 2 | 1.720 | 2.99 | 0.75 | 34.7 |
| hybrid, balancing on | 2 x 2 | 1.561 | 3.29 | 0.82 | 17.6 |

Flat scene (even work):

| mode | ranks x threads | time (s) | speedup | efficiency | comm (%) |
|---|---|---|---|---|---|
| sequential | 1 x 1 | 5.518 | 1.00 | 1.00 | 0.0 |
| OpenMP | 1 x 4 | 1.610 | 3.43 | 0.86 | 0.0 |
| MPI, balancing on | 4 x 1 | 1.645 | 3.35 | 0.84 | 5.2 |
| hybrid, balancing on | 2 x 2 | 1.647 | 3.35 | 0.84 | 2.2 |

Comm % includes waiting for slower ranks. In the dam scene the ranks with the
reservoir have more work than the ranks with the valley, so without balancing
the valley ranks wait.

## CUDA version

`cuda/` holds a separate version for one NVIDIA GPU. On a Tesla T4 it is 28.7 x
to 39.7 x faster than one CPU core of the same Google Colab machine, and it
matches the CPU solver to 6 decimal places. See `cuda/README.md`.

## Limits

- Depth-averaged water: no splashes or overturning waves.
- Ripples, foam, rain streaks and trees are drawn by the page. They do not affect the water.
- Default rain (720 mm/h) is far heavier than real rain, so that it shows quickly.
- Not included: Amdahl's law analysis, tests on a cluster.
