/*
 * hydro_cuda.cu - CUDA version of HydroSim for one NVIDIA GPU.
 *
 * Build:  nvcc -O2 -o hydro_cuda hydro_cuda.cu
 * Run:    ./hydro_cuda N STEPS [street|dam|river|flat|lake] [state.txt]
 *
 * Same method and scenes as src/hydro.c, but every cell is handled by its
 * own GPU thread instead of MPI ranks and OpenMP threads. Batch runs only:
 * the live web page uses src/hydro.c.
 *
 * One time step:
 *   1. wave_speed   fastest wave in each cell; thrust::reduce finds the largest
 *   2. flux         water crossing each cell face   (done twice, Heun method)
 *   3. update       new values from the fluxes      (done twice)
 *   4. finish       average of the two stages, rain, inflow, drains, friction
 */
#include <cuda_runtime.h>
#include <thrust/device_ptr.h>
#include <thrust/functional.h>
#include <thrust/reduce.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define G 9.81
#define CFL 0.25
#define DT_MAX 0.1
#define DRY 1e-4        /* thinner water does not move */
#define THIN 1e-3       /* thinner water uses first order */
#define GHOST 2         /* extra rows above and below the grid */
#define K 4             /* values per cell: h, hu, hv, h * dye */
#define NF 5            /* values per face */
#define DRAIN_RATE 1.0
#define GATE_TIME 4.0
#define VISC 0.05
#define RAIN 0.0002
#define BLOCK 16        /* GPU threads work in blocks of 16 x 16 cells */

enum { STREET, DAM, RIVER, FLAT, LAKE, NSCENES };
static const char *scene_name[NSCENES] = {"street", "dam", "river", "flat", "lake"};
enum { GRASS, ASPHALT, CONCRETE, DIRT, GRATE };

/* Everything a kernel needs. The pointers are GPU memory. */
struct Grid {
    int N, open;                    /* open = 1: water may leave at the bottom */
    double manning;
    double *U, *U1, *U2;            /* state now, and the two Heun stages */
    double *bed, *top, *inflow;     /* ground, obstacle height, inflow rate */
    int *mat;                       /* ground material */
    double *Fx, *Fy, *speed;        /* face fluxes, wave speed per cell */
};

#define CELL(i, j) ((size_t)(i) * g.N + (j))
#define AT(i, j) (CELL(i, j) * K)

static int scene = STREET, gate_open = 0;

/* Stop with a message if a CUDA call fails. */
static void check(cudaError_t e, const char *what) {
    if (e == cudaSuccess) return;
    fprintf(stderr, "CUDA error in %s: %s\n", what, cudaGetErrorString(e));
    exit(1);
}

/* ---- scenes (CPU, same as hydro.c) ------------------------------------ */

typedef struct { double x0, y0, x1, y1, height; } Box;

static double box_height(const Box *b, int n, double x, double y) {
    for (int k = 0; k < n; k++)
        if (x >= b[k].x0 && x < b[k].x1 && y >= b[k].y0 && y < b[k].y1)
            return b[k].height;
    return 0.0;
}

/* Describe one cell. x and y run from 0 to 256 whatever N is. */
static void describe(double x, double y, int edge, double *b, double *t,
                     int *m, double *h, double *in) {
    static const Box houses[] = {
        {24, 12, 62, 48, 14},    {70, 10, 104, 44, 22},   {26, 60, 58, 106, 10},
        {68, 58, 104, 104, 17},  {154, 12, 196, 40, 26},  {204, 14, 236, 60, 12},
        {154, 52, 192, 106, 15}, {202, 74, 234, 106, 20}, {24, 156, 64, 196, 18},
        {72, 154, 104, 190, 12}, {28, 208, 100, 240, 15}, {154, 154, 184, 204, 21},
        {194, 156, 236, 186, 11},{196, 198, 234, 242, 16},{154, 216, 184, 242, 13}};
    static const Box farms[] = {
        {74, 146, 88, 158, 6}, {170, 160, 186, 172, 7}, {88, 196, 100, 208, 6},
        {162, 212, 176, 226, 7}, {104, 226, 114, 238, 5}};
    double bumps = 0.05 * sin(x * 0.21) * cos(y * 0.17) + 0.04 * sin(x * 0.09 + y * 0.13);
    *b = *t = *h = *in = 0.0;
    *m = GRASS;

    if (scene == STREET) {
        double dm = fabs(x - 128), dc = fabs(y - 130);      /* two crossing roads */
        double r = fmin(dm / 13, dc / 10);
        *b = 0.008 * (256 - y);
        if (r < 1) {                                        /* cambered road */
            *b += 0.12 * (1 - r * r);
            *m = ASPHALT;
            if (dm >= 11 && dm < 13 && dc > 18 && fmod(y, 32) < 2) *m = GRATE;
            if (edge && dm < 13) *in = 0.5;
        } else if (dm < 19 || dc < 16) {                    /* raised sidewalk */
            *b += 0.25;
            *m = CONCRETE;
        } else {
            *b += 0.32 + bumps;
        }
        *t = box_height(houses, sizeof houses / sizeof *houses, x, y);
    } else if (scene == DAM) {
        double s = (x - 128) / 128, d = fabs(x - 128 - 12 * sin((y - 90) / 25));
        *b = 0.03 * (256 - y) + 14 * s * s + bumps;
        if (y > 90 && d < 9) { *b -= 1.4 * (1 - d * d / 81); *m = DIRT; }
        if (y < 90) { *h = fmax(0.0, 12.0 - *b); if (*h > 0) *m = DIRT; }
        if (y >= 84 && y < 90) {                            /* wall and gate */
            *h = 0;
            *m = CONCRETE;
            if (fabs(x - 128) >= 9 || !gate_open) *t = 13.5 - *b;
            if (*t < 0) *t = 0;
        }
        if (y >= 92) *t = box_height(farms, sizeof farms / sizeof *farms, x, y);
    } else if (scene == RIVER) {
        static const double rock[][3] = {{150, 40, 4}, {158, 62, 3}, {139, 88, 4},
            {112, 104, 3}, {97, 128, 5}, {88, 150, 3}, {126, 182, 4}, {133, 171, 3}};
        double xc = 128 + 36 * sin(y * 2 * M_PI / 170), d = fabs(x - xc) / 18;
        double base = 0.004 * (256 - y);
        *b = base + ((d < 1) ? 2.4 * d * d : 2.4 + 0.5 * (d - 1) + bumps);
        *h = fmax(0.0, base + 1.5 - *b);
        if (d < 1.1) *m = DIRT;
        if (edge) *in = 1.0 * *h / 1.5;
        for (size_t k = 0; k < sizeof rock / sizeof *rock; k++) {
            double dx = x - rock[k][0], dy = y - rock[k][1], r = rock[k][2];
            double w = 2.6 * exp(-(dx * dx + dy * dy) / (r * r * 0.7));
            if (w > 0.05) { *b += w; *h = fmax(0.0, *h - w); }
        }
    } else if (scene == FLAT) {
        *h = (x < 128) ? 2.0 : 1.0;
    } else {                                                /* LAKE */
        double dx = x - 128, dy = y - 128;
        *b = 0.001 * x + 1.3 * exp(-(dx * dx + dy * dy) / 1500);
        *h = fmax(0.0, 1.0 - *b);
    }
    if (*t > 0) *h = 0;
}

/* ---- numerics (GPU, same formulas as hydro.c) -------------------------- */

__device__ static void copy5(double *to, const double *from) {
    for (int k = 0; k < 5; k++) to[k] = from[k];
}

__device__ static double minmod(double a, double b) {
    if (a * b <= 0) return 0;
    return fabs(a) < fabs(b) ? a : b;
}

__device__ static int blocked(const Grid &g, int i, int j) {
    return j < 0 || j >= g.N || g.top[CELL(i, j)] > 0;
}

/* p = depth, normal velocity, tangential velocity, surface height, dye */
__device__ static void primitives(const Grid &g, const double *S, int i, int j, int xdir, double *p) {
    const double *u = S + AT(i, j);
    double h = u[0], inv = (h > DRY) ? 1.0 / h : 0.0;
    p[0] = h;
    p[1] = (xdir ? u[1] : u[2]) * inv;
    p[2] = (xdir ? u[2] : u[1]) * inv;
    p[3] = h + g.bed[CELL(i, j)];
    p[4] = u[3] * inv;
}

/*
 * Flux through the face between cell (i,j) and the next cell in x or y.
 * F[0] water, F[1] normal momentum as felt by the first cell, F[2] the same
 * for the second cell (they differ where the ground has a step),
 * F[3] tangential momentum, F[4] dye.
 */
__device__ static void face_flux(const Grid &g, const double *S, int i, int j, int xdir, double *F) {
    int di = !xdir, dj = xdir;
    int bL = blocked(g, i, j), bR = blocked(g, i + di, j + dj);
    double a[5], b[5], L[5], R[5], zL, zR;     /* a, b: cell centres; L, R: at the face */
    for (int k = 0; k < NF; k++) F[k] = 0;
    if (bL && bR) return;

    if (!bL) primitives(g, S, i, j, xdir, a);
    if (!bR) primitives(g, S, i + di, j + dj, xdir, b);
    if (bL) { copy5(a, b); a[1] = -a[1]; }                /* wall: mirror image */
    if (bR) { copy5(b, a); b[1] = -b[1]; }
    if (a[0] <= 0 && b[0] <= 0) return;
    copy5(L, a);
    copy5(R, b);

    if (!bL && !bR && a[0] > THIN && b[0] > THIN) {       /* second order */
        double o[5];
        if (!blocked(g, i - di, j - dj)) {
            primitives(g, S, i - di, j - dj, xdir, o);
            if (o[0] > THIN)
                for (int k = 0; k < 5; k++) L[k] += 0.5 * minmod(a[k] - o[k], b[k] - a[k]);
        }
        if (!blocked(g, i + 2 * di, j + 2 * dj)) {
            primitives(g, S, i + 2 * di, j + 2 * dj, xdir, o);
            if (o[0] > THIN)
                for (int k = 0; k < 5; k++) R[k] -= 0.5 * minmod(b[k] - a[k], o[k] - b[k]);
        }
    }

    /* hydrostatic reconstruction: water depth above the higher ground */
    zL = L[3] - L[0];
    zR = R[3] - R[0];
    double z = fmax(zL, zR);
    double hL = fmax(0.0, L[3] - z), hR = fmax(0.0, R[3] - z);
    double uL = L[1], uR = R[1], mass = 0, mom = 0;

    if (hL > 0 || hR > 0) {
        double cL = sqrt(G * hL), cR = sqrt(G * hR);
        double sL = fmin(uL - cL, uR - cR), sR = fmax(uL + cL, uR + cR);
        if (hL <= 0) { sL = uR - 2 * cR; sR = uR + cR; }  /* front onto dry ground */
        if (hR <= 0) { sL = uL - cL; sR = uL + 2 * cL; }
        double qL = hL * uL, qR = hR * uR;
        double mL = qL * uL + 0.5 * G * hL * hL, mR = qR * uR + 0.5 * G * hR * hR;
        if (sL >= 0)      { mass = qL; mom = mL; }
        else if (sR <= 0) { mass = qR; mom = mR; }
        else {
            mass = (sR * qL - sL * qR + sL * sR * (hR - hL)) / (sR - sL);
            mom = (sR * mL - sL * mR + sL * sR * (qR - qL)) / (sR - sL);
        }
    }
    double shear = (bL || bR) ? 0 : VISC * fmin(hL, hR);
    mom -= shear * (b[1] - a[1]);
    F[0] = mass;
    /* pressure of the ground step, and the ground slope inside each cell */
    F[1] = mom + 0.5 * G * (L[0] * L[0] - hL * hL) + G * a[0] * (zL - (a[3] - a[0]));
    F[2] = mom + 0.5 * G * (R[0] * R[0] - hR * hR) + G * b[0] * (zR - (b[3] - b[0]));
    F[3] = mass * (mass >= 0 ? L[2] : R[2]) - shear * (b[2] - a[2]);
    F[4] = mass * (mass >= 0 ? L[4] : R[4]);
}

/* ---- kernels: each GPU thread handles one cell ------------------------ */

#define THREAD_I (int)(blockIdx.y * blockDim.y + threadIdx.y)
#define THREAD_J (int)(blockIdx.x * blockDim.x + threadIdx.x)

/* Copy the last row into the ghost rows, so water can leave the map. */
__global__ void outflow(Grid g, double *S) {
    int e = THREAD_I, j = THREAD_J;
    if (e >= GHOST || j >= g.N) return;
    double *o = S + AT(g.N + GHOST + e, j), *l = S + AT(g.N + GHOST - 1, j);
    for (int k = 0; k < K; k++) o[k] = l[k];
    if (o[2] < 0) o[2] = 0;                 /* water may leave, not enter */
}

__global__ void flux(Grid g, const double *S) {
    int i = THREAD_I, j = THREAD_J;
    if (i > g.N || j > g.N) return;
    if (i < g.N) face_flux(g, S, i + GHOST, j - 1, 1, g.Fx + ((size_t)i * (g.N + 1) + j) * NF);
    if (j < g.N) face_flux(g, S, i + GHOST - 1, j, 0, g.Fy + ((size_t)i * g.N + j) * NF);
}

/* Each thread writes only its own cell, so there are no race conditions. */
__global__ void update(Grid g, const double *in, double *out, double dt) {
    int i = THREAD_I, j = THREAD_J;
    if (i >= g.N || j >= g.N) return;
    const double *u = in + AT(i + GHOST, j);
    double *o = out + AT(i + GHOST, j);
    const double *w = g.Fx + ((size_t)i * (g.N + 1) + j) * NF, *e = w + NF;
    const double *n = g.Fy + ((size_t)i * g.N + j) * NF, *s = n + (size_t)g.N * NF;
    if (g.top[CELL(i + GHOST, j)] > 0) { for (int k = 0; k < K; k++) o[k] = 0; return; }
    o[0] = fmax(0.0, u[0] - dt * (e[0] - w[0] + s[0] - n[0]));
    o[1] = u[1] - dt * (e[1] - w[2] + s[3] - n[3]);
    o[2] = u[2] - dt * (s[1] - n[2] + e[3] - w[3]);
    o[3] = u[3] - dt * (e[4] - w[4] + s[4] - n[4]);
    if (o[0] < DRY) o[1] = o[2] = 0;
}

/* Average of the two stages, then rain, inflow, drains and friction. */
__global__ void finish(Grid g, double dt, double wet, double surge) {
    int i = THREAD_I + GHOST, j = THREAD_J;
    if (i >= g.N + GHOST || j >= g.N) return;
    size_t c = CELL(i, j);
    double *u = g.U + AT(i, j);
    const double *u2 = g.U2 + AT(i, j);
    for (int k = 0; k < K; k++) u[k] = 0.5 * (u[k] + u2[k]);
    if (!g.open || g.top[c] > 0) return;

    double in = g.inflow[c] * surge * dt;
    u[0] += wet * dt + in;
    u[2] += in * 1.5;                       /* inflow arrives at 1.5 m/s */
    u[3] += in;
    if (g.mat[c] == GRATE && u[0] > 0) {
        double keep = fmax(0.0, u[0] - DRAIN_RATE * dt) / u[0];
        for (int k = 0; k < K; k++) u[k] *= keep;
    }
    if (u[0] > DRY) {                       /* Manning friction, implicit */
        double v = sqrt(u[1] * u[1] + u[2] * u[2]) / u[0];
        double f = 1 + dt * G * g.manning * g.manning * v / pow(u[0], 4.0 / 3);
        u[1] /= f;
        u[2] /= f;
    } else u[1] = u[2] = 0;
}

__global__ void wave_speed(Grid g) {
    int i = THREAD_I, j = THREAD_J;
    if (i >= g.N || j >= g.N) return;
    const double *u = g.U + AT(i + GHOST, j);
    g.speed[(size_t)i * g.N + j] =
        (u[0] > DRY) ? fmax(fabs(u[1]), fabs(u[2])) / u[0] + sqrt(G * u[0]) : 0.0;
}

/* ---- CPU side: starts the kernels ------------------------------------- */

static dim3 block(BLOCK, BLOCK);

/* Number of blocks that cover w x h cells. */
static dim3 blocks(int w, int h) { return dim3((w + BLOCK - 1) / BLOCK, (h + BLOCK - 1) / BLOCK); }

static void stage(Grid g, double *in, double *out, double dt) {
    if (g.open) outflow<<<blocks(g.N, GHOST), block>>>(g, in);
    flux<<<blocks(g.N + 1, g.N + 1), block>>>(g, in);
    update<<<blocks(g.N, g.N), block>>>(g, in, out, dt);
}

static double advance(Grid g, double time) {
    wave_speed<<<blocks(g.N, g.N), block>>>(g);
    thrust::device_ptr<double> s = thrust::device_pointer_cast(g.speed);
    double fastest = thrust::reduce(s, s + (size_t)g.N * g.N, 0.0, thrust::maximum<double>());
    double dt = (fastest > CFL / DT_MAX) ? CFL / fastest : DT_MAX;

    stage(g, g.U, g.U1, dt);
    stage(g, g.U1, g.U2, dt);

    double wet = RAIN * (1 + 0.7 * sin(time * 0.35) * sin(time * 0.13));
    double surge = 1.0;
    if (scene == STREET) surge *= 0.65 + 0.5 * sin(time * 0.5) * sin(time * 0.17);
    finish<<<blocks(g.N, g.N), block>>>(g, dt, wet, surge);
    check(cudaGetLastError(), "kernel launch");
    return dt;
}

/* CPU copies of the starting data. */
struct Host { double *U, *bed, *top, *inflow; int *mat; };

static void *host_array(size_t bytes) {
    void *p = calloc(1, bytes);
    if (!p) { fprintf(stderr, "out of memory\n"); exit(1); }
    return p;
}

static void *gpu_array(const void *from, size_t bytes) {
    void *p;
    check(cudaMalloc(&p, bytes), "cudaMalloc");
    if (from) check(cudaMemcpy(p, from, bytes, cudaMemcpyHostToDevice), "copy to GPU");
    else check(cudaMemset(p, 0, bytes), "cudaMemset");
    return p;
}

static void fill_scene(Grid g, Host a) {
    int N = g.N;
    for (int i = GHOST; i < N + GHOST; i++)
        for (int j = 0; j < N; j++) {
            size_t c = CELL(i, j);
            double h, *u = a.U + AT(i, j);
            describe((j + 0.5) * 256 / N, (i - GHOST + 0.5) * 256 / N, i - GHOST < 2,
                     &a.bed[c], &a.top[c], &a.mat[c], &h, &a.inflow[c]);
            u[0] = h;
            u[2] = (scene == RIVER) ? h * 1.5 : 0.0;
            u[3] = (scene == FLAT && j >= N / 2) ? 0.0 : h;
        }
    for (int e = 0; e < GHOST; e++)         /* walls, or open at the bottom */
        for (int j = 0; j < N; j++) {
            size_t out = CELL(N + GHOST + e, j), last = CELL(N + GHOST - 1, j);
            a.top[CELL(e, j)] = 1.0;
            a.bed[out] = a.bed[last];
            a.top[out] = g.open ? a.top[last] : 1.0;
        }
}

/* Copy the water back from the GPU; returns the total amount. */
static double fetch(Grid g, Host a) {
    double sum = 0;
    check(cudaMemcpy(a.U, g.U, (size_t)(g.N + 2 * GHOST) * g.N * K * sizeof(double),
                     cudaMemcpyDeviceToHost), "copy from GPU");
    for (int i = GHOST; i < g.N + GHOST; i++)
        for (int j = 0; j < g.N; j++) sum += a.U[AT(i, j)];
    return sum;
}

/* Same text format as hydro.c: depth (-1 = solid), u, v, dye. */
static void write_state(const char *name, Grid g, Host a) {
    FILE *f = fopen(name, "w");
    if (!f) { perror(name); exit(1); }
    fprintf(f, "%d %d\n", g.N, g.N);
    for (int i = GHOST; i < g.N + GHOST; i++)
        for (int j = 0; j < g.N; j++) {
            const double *u = a.U + AT(i, j);
            double inv = u[0] > DRY ? 1 / u[0] : 0;
            fprintf(f, "%.6f %.6f %.6f %.6f\n", a.top[CELL(i, j)] > 0 ? -1.0f : (float)u[0],
                    (float)(u[1] * inv), (float)(u[2] * inv), (float)fmin(1.0, fmax(0.0, u[3] * inv)));
        }
    fclose(f);
}

int main(int argc, char **argv) {
    Grid g = {};
    Host a;
    g.N = argc > 1 ? atoi(argv[1]) : 0;
    int steps = argc > 2 ? atoi(argv[2]) : 0;
    const char *name = argc > 3 ? argv[3] : "street", *out = argc > 4 ? argv[4] : "state_cuda.txt";
    for (scene = 0; scene < NSCENES && strcmp(name, scene_name[scene]); scene++) {}
    if (g.N < 16 || steps < 1 || scene == NSCENES) {
        fprintf(stderr, "usage: %s N STEPS [street|dam|river|flat|lake] [state.txt]\n", argv[0]);
        return 1;
    }
    g.open = scene == STREET || scene == DAM || scene == RIVER;
    g.manning = (scene == STREET) ? 0.016 : (scene == DAM || scene == RIVER) ? 0.03 : 0.0;

    cudaDeviceProp gpu;
    check(cudaGetDeviceProperties(&gpu, 0), "finding a GPU");

    size_t cells = (size_t)(g.N + 2 * GHOST) * g.N, D = sizeof(double);
    a.U = (double *)host_array(cells * K * D);
    a.bed = (double *)host_array(cells * D);
    a.top = (double *)host_array(cells * D);
    a.inflow = (double *)host_array(cells * D);
    a.mat = (int *)host_array(cells * sizeof(int));
    fill_scene(g, a);

    g.U = (double *)gpu_array(a.U, cells * K * D);
    g.U1 = (double *)gpu_array(NULL, cells * K * D);
    g.U2 = (double *)gpu_array(NULL, cells * K * D);
    g.bed = (double *)gpu_array(a.bed, cells * D);
    g.top = (double *)gpu_array(a.top, cells * D);
    g.inflow = (double *)gpu_array(a.inflow, cells * D);
    g.mat = (int *)gpu_array(a.mat, cells * sizeof(int));
    g.Fx = (double *)gpu_array(NULL, (size_t)g.N * (g.N + 1) * NF * D);
    g.Fy = (double *)gpu_array(NULL, (size_t)(g.N + 1) * g.N * NF * D);
    g.speed = (double *)gpu_array(NULL, (size_t)g.N * g.N * D);

    double water0 = fetch(g, a), time = 0;
    cudaEvent_t t0, t1;
    check(cudaEventCreate(&t0), "timer");
    check(cudaEventCreate(&t1), "timer");
    check(cudaEventRecord(t0), "timer");
    for (int k = 0; k < steps; k++) {
        time += advance(g, time);
        if (scene == DAM && !gate_open && time >= GATE_TIME) {
            /* the gate opens: only the obstacle heights change */
            gate_open = 1;
            for (int i = GHOST; i < g.N + GHOST; i++)
                for (int j = 0; j < g.N; j++) {
                    double b, h, in;
                    int m;
                    describe((j + 0.5) * 256 / g.N, (i - GHOST + 0.5) * 256 / g.N, 0,
                             &b, &a.top[CELL(i, j)], &m, &h, &in);
                }
            check(cudaMemcpy(g.top, a.top, cells * D, cudaMemcpyHostToDevice), "copy to GPU");
        }
    }
    check(cudaEventRecord(t1), "timer");
    check(cudaEventSynchronize(t1), "running the kernels");
    float ms;
    check(cudaEventElapsedTime(&ms, t0, t1), "timer");

    double water1 = fetch(g, a);
    write_state(out, g, a);
    printf("RESULT cuda gpu=\"%s\" scenario=%s N=%d steps=%d sim_time=%.4f time=%.4f "
           "mass0=%.6f mass1=%.6f\n", gpu.name, name, g.N, steps, time, ms / 1000, water0, water1);

    cudaFree(g.U); cudaFree(g.U1); cudaFree(g.U2); cudaFree(g.bed); cudaFree(g.top);
    cudaFree(g.inflow); cudaFree(g.mat); cudaFree(g.Fx); cudaFree(g.Fy); cudaFree(g.speed);
    free(a.U); free(a.bed); free(a.top); free(a.inflow); free(a.mat);
    return 0;
}
