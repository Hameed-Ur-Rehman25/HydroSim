# HydroSim, CUDA version

`hydro_cuda.cu` runs the same method as `../src/hydro.c` on one NVIDIA GPU, with
one GPU thread per cell. It has no live web page.

    nvcc -O2 -o hydro_cuda hydro_cuda.cu
    ./hydro_cuda 512 100 dam

On Google Colab, choose a T4 GPU and upload `HydroSim_CUDA.ipynb`. To repeat the
full test, put `hydro_cuda.cu`, `test_on_gpu.sh` and `../src/hydro.c` in one
folder and run `bash test_on_gpu.sh`.

Result on a Tesla T4 (dam scene, 100 steps, best of 3), see `gpu-result-colab.jpg`:

| grid | GPU (s) | 1 CPU core of the same machine (s) | speedup |
|---|---|---|---|
| 256 x 256 | 0.0737 | 2.1123 | 28.7 |
| 512 x 512 | 0.2513 | 8.9310 | 35.5 |
| 1024 x 1024 | 0.9862 | 39.1643 | 39.7 |
| 2048 x 2048 | 3.9715 | not measured | |

All five scenes match `hydro.c` to 6 decimal places (64 x 64, 400 to 700 steps).
