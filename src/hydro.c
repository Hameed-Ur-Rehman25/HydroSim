/*
 * hydro.c - 2D shallow water simulator (C, MPI + OpenMP).
 *
 * Usage:
 *   mpirun -np P ./hydro N STEPS THREADS [SCENE] [state.txt]
 *
 *   N        grid is N x N cells of 1 m
 *   STEPS    number of steps; 0 = live mode (runs until "quit", reads
 *            commands.txt, writes state.bin / ground.bin / solver.log)
 *   THREADS  OpenMP threads per MPI rank
 *   SCENE    street  storm flood running down a street with drains
 *            dam     reservoir behind a dam; the gate opens after 4 s
 *            river   meandering river with boulders
 *            flat    textbook dam break on flat ground (accuracy test)
 *            lake    still water around an island (must stay still)
 *
 * Method: finite volume. MUSCL (minmod) reconstruction, HLL flux,
 * hydrostatic reconstruction (Audusse 2004) for uneven ground, Heun time
 * stepping. Second order in smooth water, first order at wet/dry edges.
 *
 * Parallel: each rank owns a block of rows plus 2 ghost rows on each side.
 * Load balancing: ranks time their own work, and slow ranks give rows away.
 * Set BALANCE=0 in the environment to turn this off.
 * OpenMP splits the loops over rows. Fluxes are stored per face first and
 * applied to the cells afterwards, so no two threads write the same cell.
 */
#include <math.h>
#include <mpi.h>
#include <omp.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#define G 9.81
#define CFL 0.25        /* time step safety factor (2D, second order) */
#define DT_MAX 0.1
#define DRY 1e-4        /* thinner water does not move */
#define THIN 1e-3       /* thinner water uses first order */
#define GHOST 2         /* ghost rows on each side */
#define K 4             /* values per cell: h, hu, hv, q = h * dye */
#define NF 5            /* values per face, see face_flux() */
#define DRAIN_RATE 1.0  /* m of depth per second swallowed by a drain cell */
#define GATE_TIME 4.0   /* the dam gate opens at this time */
#define CMD_MAX 4096
#define BALANCE_EVERY 20 /* steps between load balance checks */
#define FRAME_S 0.06    /* live mode: seconds between state.bin files */

enum { STREET, DAM, RIVER, FLAT, LAKE, NSCENES };
static const char *scene_name[NSCENES] = {"street", "dam", "river", "flat", "lake"};
enum { GRASS, ASPHALT, CONCRETE, DIRT, GRATE };

static int N, rows, row0, rank, size;
static double *U, *U1, *U2;      /* state now, and the two Heun stages */
static double *bed, *top;        /* ground height; obstacle height (0 = none) */
static double *inflow;           /* inflow rate per cell, m/s */
static int *mat;                 /* ground material */
static double *Fx, *Fy;          /* face fluxes */
static double comm_time = 0.0;
static int *start;               /* rank r owns rows start[r] .. start[r+1]-1 */
static double work_time = 0.0;   /* own computing time since the last balance check */
static int moves = 0;            /* how often rows were moved */
static double balance = 1.1;     /* move rows if slowest / average exceeds this; 0 = never */

static int scene = STREET, gate_open = 0, paused = 0, generation = 0;
static double visc = 0.05, rain = 0.0002, inflow_scale = 1.0, speed = 2.0;
static double manning = 0.0, sim_time = 0.0;
static FILE *log_fp = NULL;

#define CELL(i, j) ((size_t)(i) * N + (j))
#define AT(i, j) (CELL(i, j) * K)

static void log_line(const char *fmt, ...) {
    if (!log_fp) return;
    va_list ap;
    va_start(ap, fmt);
    vfprintf(log_fp, fmt, ap);
    va_end(ap);
    fflush(log_fp);
}

/* ---- scenes ---------------------------------------------------------- */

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

static int is_open(void) { return scene == STREET || scene == DAM || scene == RIVER; }

/* Swap n values per cell with the neighbour ranks (2 rows each way). */
static void swap_rows(double *a, int n) {
    int up = rank > 0 ? rank - 1 : MPI_PROC_NULL;
    int down = rank < size - 1 ? rank + 1 : MPI_PROC_NULL;
    int count = GHOST * N * n;
    size_t row = (size_t)N * n;
    double t0 = MPI_Wtime();
    MPI_Request rq[4];
    MPI_Irecv(a, count, MPI_DOUBLE, up, 0, MPI_COMM_WORLD, &rq[0]);
    MPI_Irecv(a + (rows + GHOST) * row, count, MPI_DOUBLE, down, 1, MPI_COMM_WORLD, &rq[1]);
    MPI_Isend(a + GHOST * row, count, MPI_DOUBLE, up, 1, MPI_COMM_WORLD, &rq[2]);
    MPI_Isend(a + rows * row, count, MPI_DOUBLE, down, 0, MPI_COMM_WORLD, &rq[3]);
    MPI_Waitall(4, rq, MPI_STATUSES_IGNORE);
    comm_time += MPI_Wtime() - t0;
}

/* Ghost rows for ground and obstacles. Outside the grid: solid wall at the
 * top; at the bottom a wall, or a copy of the last row if water may leave. */
static void share_ground(void) {
    swap_rows(bed, 1);
    swap_rows(top, 1);
    for (int g = 0; g < GHOST; g++)
        for (int j = 0; j < N; j++) {
            if (rank == 0) top[CELL(g, j)] = 1.0;
            if (rank == size - 1) {
                size_t out = CELL(rows + GHOST + g, j), last = CELL(rows + GHOST - 1, j);
                bed[out] = bed[last];
                top[out] = is_open() ? top[last] : 1.0;
            }
        }
}

/* Ghost rows for the water. */
static void share_water(double *S) {
    swap_rows(S, K);
    if (rank == size - 1 && is_open())
        for (int g = 0; g < GHOST; g++)
            for (int j = 0; j < N; j++) {
                double *o = S + AT(rows + GHOST + g, j), *l = S + AT(rows + GHOST - 1, j);
                for (int k = 0; k < K; k++) o[k] = l[k];
                if (o[2] < 0) o[2] = 0;          /* water may leave, not enter */
            }
}

static void init_scene(int s) {
    scene = s;
    gate_open = 0;
    sim_time = 0.0;
    manning = (s == STREET) ? 0.016 : (s == DAM || s == RIVER) ? 0.03 : 0.0;
    for (int i = GHOST; i < rows + GHOST; i++)
        for (int j = 0; j < N; j++) {
            int gi = row0 + i - GHOST;
            double h, *u = U + AT(i, j);
            size_t c = CELL(i, j);
            describe((j + 0.5) * 256 / N, (gi + 0.5) * 256 / N, gi < 2,
                     &bed[c], &top[c], &mat[c], &h, &inflow[c]);
            u[0] = h;
            u[1] = 0;
            u[2] = (scene == RIVER) ? h * 1.5 : 0.0;
            u[3] = (scene == FLAT && j >= N / 2) ? 0.0 : h;
        }
    share_ground();
    generation++;
}

/* Open or close the dam gate without touching the rest of the water. */
static void set_gate(int open) {
    if (scene != DAM || open == gate_open) return;
    gate_open = open;
    for (int i = GHOST; i < rows + GHOST; i++)
        for (int j = 0; j < N; j++) {
            double x = (j + 0.5) * 256 / N, y = (row0 + i - GHOST + 0.5) * 256 / N;
            double b, h, in;
            int m;
            if (y < 84 || y >= 90) continue;
            describe(x, y, 0, &b, &top[CELL(i, j)], &m, &h, &in);
            if (top[CELL(i, j)] > 0) memset(U + AT(i, j), 0, K * sizeof(double));
        }
    share_ground();
    generation++;
    if (rank == 0) log_line("gate %s at t=%.1f s\n", open ? "OPENED" : "closed", sim_time);
}

/* ---- numerics -------------------------------------------------------- */

static double minmod(double a, double b) {
    if (a * b <= 0) return 0;
    return fabs(a) < fabs(b) ? a : b;
}

static int blocked(int i, int j) {
    return j < 0 || j >= N || top[CELL(i, j)] > 0;
}

/* p = depth, normal velocity, tangential velocity, surface height, dye */
static void primitives(const double *S, int i, int j, int xdir, double *p) {
    const double *u = S + AT(i, j);
    double h = u[0], inv = (h > DRY) ? 1.0 / h : 0.0;
    p[0] = h;
    p[1] = (xdir ? u[1] : u[2]) * inv;
    p[2] = (xdir ? u[2] : u[1]) * inv;
    p[3] = h + bed[CELL(i, j)];
    p[4] = u[3] * inv;
}

/*
 * Flux through the face between cell (i,j) and the next cell in x or y.
 * F[0] water, F[1] normal momentum as felt by the first cell, F[2] the same
 * for the second cell (they differ where the ground has a step),
 * F[3] tangential momentum, F[4] dye.
 */
static void face_flux(const double *S, int i, int j, int xdir, double *F) {
    int di = !xdir, dj = xdir;
    int bL = blocked(i, j), bR = blocked(i + di, j + dj);
    double a[5], b[5], L[5], R[5], zL, zR;     /* a, b: cell centres; L, R: at the face */
    for (int k = 0; k < NF; k++) F[k] = 0;
    if (bL && bR) return;

    if (!bL) primitives(S, i, j, xdir, a);
    if (!bR) primitives(S, i + di, j + dj, xdir, b);
    if (bL) { memcpy(a, b, sizeof a); a[1] = -a[1]; }     /* wall: mirror image */
    if (bR) { memcpy(b, a, sizeof b); b[1] = -b[1]; }
    if (a[0] <= 0 && b[0] <= 0) return;
    memcpy(L, a, sizeof L);
    memcpy(R, b, sizeof R);

    if (!bL && !bR && a[0] > THIN && b[0] > THIN) {       /* second order */
        double o[5];
        if (!blocked(i - di, j - dj)) {
            primitives(S, i - di, j - dj, xdir, o);
            if (o[0] > THIN)
                for (int k = 0; k < 5; k++) L[k] += 0.5 * minmod(a[k] - o[k], b[k] - a[k]);
        }
        if (!blocked(i + 2 * di, j + 2 * dj)) {
            primitives(S, i + 2 * di, j + 2 * dj, xdir, o);
            if (o[0] > THIN)
                for (int k = 0; k < 5; k++) R[k] -= 0.5 * minmod(b[k] - a[k], o[k] - b[k]);
        }
    }

    /* hydrostatic reconstruction: water depth above the higher ground */
    zL = L[3] - L[0];
    zR = R[3] - R[0];
    double z = fmax(zL, zR);
    double hL = fmax(0, L[3] - z), hR = fmax(0, R[3] - z);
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
    double shear = (bL || bR) ? 0 : visc * fmin(hL, hR);
    mom -= shear * (b[1] - a[1]);
    F[0] = mass;
    /* pressure of the ground step, and the ground slope inside each cell */
    F[1] = mom + 0.5 * G * (L[0] * L[0] - hL * hL) + G * a[0] * (zL - (a[3] - a[0]));
    F[2] = mom + 0.5 * G * (R[0] * R[0] - hR * hR) + G * b[0] * (zR - (b[3] - b[0]));
    F[3] = mass * (mass >= 0 ? L[2] : R[2]) - shear * (b[2] - a[2]);
    F[4] = mass * (mass >= 0 ? L[4] : R[4]);
}

/* One Euler stage: out = in + dt * (change of in). */
static void stage(double *in, double *out, double dt) {
    share_water(in);
#pragma omp parallel
    {
#pragma omp for schedule(dynamic, 8)
        for (int i = 0; i <= rows; i++)
            for (int j = 0; j <= N; j++) {
                if (i < rows) face_flux(in, i + GHOST, j - 1, 1, Fx + ((size_t)i * (N + 1) + j) * NF);
                if (j < N) face_flux(in, i + GHOST - 1, j, 0, Fy + ((size_t)i * N + j) * NF);
            }
#pragma omp for schedule(dynamic, 8)
        for (int i = 0; i < rows; i++)
            for (int j = 0; j < N; j++) {
                const double *u = in + AT(i + GHOST, j);
                double *o = out + AT(i + GHOST, j);
                const double *w = Fx + ((size_t)i * (N + 1) + j) * NF, *e = w + NF;
                const double *n = Fy + ((size_t)i * N + j) * NF, *s = n + (size_t)N * NF;
                if (top[CELL(i + GHOST, j)] > 0) { memset(o, 0, K * sizeof *o); continue; }
                o[0] = fmax(0, u[0] - dt * (e[0] - w[0] + s[0] - n[0]));
                o[1] = u[1] - dt * (e[1] - w[2] + s[3] - n[3]);
                o[2] = u[2] - dt * (s[1] - n[2] + e[3] - w[3]);
                o[3] = u[3] - dt * (e[4] - w[4] + s[4] - n[4]);
                if (o[0] < DRY) o[1] = o[2] = 0;
            }
    }
}

/* Rain, inflow, drains and friction. */
static void sources(double dt) {
    if (!is_open()) return;
    /* rain comes in squalls and the flood in surges, as in a real storm */
    double wet = rain * (1 + 0.7 * sin(sim_time * 0.35) * sin(sim_time * 0.13));
    double surge = inflow_scale;
    if (scene == STREET) surge *= 0.65 + 0.5 * sin(sim_time * 0.5) * sin(sim_time * 0.17);
#pragma omp parallel for
    for (int i = GHOST; i < rows + GHOST; i++)
        for (int j = 0; j < N; j++) {
            size_t c = CELL(i, j);
            double *u = U + AT(i, j);
            if (top[c] > 0) continue;
            double in = inflow[c] * surge * dt;
            u[0] += wet * dt + in;
            u[2] += in * 1.5;                       /* inflow arrives at 1.5 m/s */
            u[3] += in;
            if (mat[c] == GRATE && u[0] > 0) {
                double keep = fmax(0, u[0] - DRAIN_RATE * dt) / u[0];
                for (int k = 0; k < K; k++) u[k] *= keep;
            }
            if (u[0] > DRY) {                       /* Manning friction, implicit */
                double v = sqrt(u[1] * u[1] + u[2] * u[2]) / u[0];
                double f = 1 + dt * G * manning * manning * v / pow(u[0], 4.0 / 3);
                u[1] /= f;
                u[2] /= f;
            } else u[1] = u[2] = 0;
        }
}

/* Largest of |velocity| + wave speed; also returns the largest velocity. */
static double max_speed(double *vmax) {
    double m = 0, vm = 0;
#pragma omp parallel for reduction(max : m, vm)
    for (int i = GHOST; i < rows + GHOST; i++)
        for (int j = 0; j < N; j++) {
            const double *u = U + AT(i, j);
            if (u[0] <= DRY) continue;
            double v = fmax(fabs(u[1]), fabs(u[2])) / u[0];
            vm = fmax(vm, v);
            m = fmax(m, v + sqrt(G * u[0]));
        }
    double loc[2] = {m, vm}, all[2], t0 = MPI_Wtime();
    MPI_Allreduce(loc, all, 2, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
    comm_time += MPI_Wtime() - t0;
    *vmax = all[1];
    return all[0];
}

/* ---- load balancing -------------------------------------------------- */

static void *new_array(void *old, size_t bytes) {
    free(old);
    void *p = calloc(1, bytes);
    if (!p) { fprintf(stderr, "rank %d: out of memory\n", rank); MPI_Abort(MPI_COMM_WORLD, 1); }
    return p;
}

/* Arrays that hold no data between steps. */
static void alloc_scratch(void) {
    size_t cells = (size_t)(rows + 2 * GHOST) * N;
    U1 = new_array(U1, cells * K * sizeof *U1);
    U2 = new_array(U2, cells * K * sizeof *U2);
    Fx = new_array(Fx, (size_t)rows * (N + 1) * NF * sizeof *Fx);
    Fy = new_array(Fy, (size_t)(rows + 1) * N * NF * sizeof *Fy);
}

/* Send every row of an array to its new owner; returns the new array. */
static void *move_rows(void *old, size_t cell_bytes, const int *to) {
    size_t row = cell_bytes * N;
    int n[4][size];                     /* send count, offset; receive count, offset */
    for (int r = 0; r < size; r++) {
        int a = start[rank] > to[r] ? start[rank] : to[r];
        int b = start[rank + 1] < to[r + 1] ? start[rank + 1] : to[r + 1];
        n[0][r] = b > a ? b - a : 0;
        n[1][r] = b > a ? a - start[rank] : 0;
        a = to[rank] > start[r] ? to[rank] : start[r];
        b = to[rank + 1] < start[r + 1] ? to[rank + 1] : start[r + 1];
        n[2][r] = b > a ? b - a : 0;
        n[3][r] = b > a ? a - to[rank] : 0;
    }
    char *new = new_array(NULL, (size_t)(to[rank + 1] - to[rank] + 2 * GHOST) * row);
    MPI_Datatype t;
    MPI_Type_contiguous((int)row, MPI_BYTE, &t);
    MPI_Type_commit(&t);
    MPI_Alltoallv((char *)old + GHOST * row, n[0], n[1], t, new + GHOST * row, n[2], n[3], t, MPI_COMM_WORLD);
    MPI_Type_free(&t);
    free(old);
    return new;
}

/* Every rank shares how long it computed. If the slowest is well above the
 * average, choose new row blocks of equal cost and move the rows. */
static void rebalance(void) {
    double cost[size], total = 0, slowest = 0, sum = 0, t0 = MPI_Wtime();
    MPI_Allgather(&work_time, 1, MPI_DOUBLE, cost, 1, MPI_DOUBLE, MPI_COMM_WORLD);
    work_time = 0;
    for (int r = 0; r < size; r++) { total += cost[r]; slowest = fmax(slowest, cost[r]); }
    if (total > 0 && slowest * size > balance * total) {
        int to[size + 1], k = 0;        /* k = old rank that holds the next cut */
        to[0] = 0;
        to[size] = N;
        for (int r = 1; r < size; r++) {
            double want = total * r / size;
            while (k < size - 1 && sum + cost[k] < want) sum += cost[k++];
            double part = cost[k] > 0 ? (want - sum) / cost[k] : 0;
            int cut = start[k] + (int)lround(part * (start[k + 1] - start[k]));
            int lo = to[r - 1] + GHOST, hi = N - (size - r) * GHOST;
            to[r] = cut < lo ? lo : cut > hi ? hi : cut;
        }
        U = move_rows(U, K * sizeof *U, to);
        bed = move_rows(bed, sizeof *bed, to);
        top = move_rows(top, sizeof *top, to);
        inflow = move_rows(inflow, sizeof *inflow, to);
        mat = move_rows(mat, sizeof *mat, to);
        if (memcmp(start, to, sizeof to)) moves++;
        memcpy(start, to, sizeof to);
        row0 = start[rank];
        rows = start[rank + 1] - row0;
        alloc_scratch();
        share_ground();
        if (rank == 0) {
            log_line("balance: slowest rank was %.2f x average, rows now", slowest * size / total);
            for (int r = 0; r < size; r++) log_line(" %d", start[r + 1] - start[r]);
            log_line("\n");
        }
    }
    comm_time += MPI_Wtime() - t0;
}

static double advance(double *vmax) {
    static long steps = 0;
    double t0 = MPI_Wtime(), comm0 = comm_time;
    double s = max_speed(vmax);
    double dt = (s > CFL / DT_MAX) ? CFL / s : DT_MAX;
    stage(U, U1, dt);
    stage(U1, U2, dt);
#pragma omp parallel for
    for (int i = GHOST; i < rows + GHOST; i++)
        for (size_t k = AT(i, 0); k < AT(i + 1, 0); k++) U[k] = 0.5 * (U[k] + U2[k]);
    sources(dt);
    sim_time += dt;
    if (scene == DAM && sim_time - dt < GATE_TIME && sim_time >= GATE_TIME) set_gate(1);
    work_time += MPI_Wtime() - t0 - (comm_time - comm0);
    if (size > 1 && balance > 0 && ++steps % BALANCE_EVERY == 0) rebalance();
    return dt;
}

static double total_water(void) {
    double m = 0, all;
#pragma omp parallel for reduction(+ : m)
    for (int i = GHOST; i < rows + GHOST; i++)
        for (int j = 0; j < N; j++) m += U[AT(i, j)];
    MPI_Allreduce(&m, &all, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
    return all;
}

/* ---- output ---------------------------------------------------------- */

/* Files are written under a temporary name and then renamed, so a reader
 * never sees half a file. */
static FILE *open_tmp(const char *name, char *tmp, size_t n) {
    snprintf(tmp, n, "%s.tmp", name);
    FILE *f = fopen(tmp, "wb");
    if (!f) { perror(tmp); MPI_Abort(MPI_COMM_WORLD, 1); }
    return f;
}

/* Gather n floats per cell and write them after a 4-float header. With
 * text = 1, write "N N" and one line per cell instead. */
static void write_grid(const char *name, int n, void (*get)(int, int, float *), int text) {
    float *loc = new_array(NULL, (size_t)rows * N * n * sizeof *loc);
    float *all = rank == 0 ? new_array(NULL, (size_t)N * N * n * sizeof *all) : NULL;
    int count[size];
    MPI_Datatype row;
    for (int r = 0; r < size; r++) count[r] = start[r + 1] - start[r];
    MPI_Type_contiguous(N * n, MPI_FLOAT, &row);
    MPI_Type_commit(&row);
#pragma omp parallel for
    for (int i = 0; i < rows; i++)
        for (int j = 0; j < N; j++) get(i + GHOST, j, loc + CELL(i, j) * n);
    MPI_Gatherv(loc, rows, row, all, count, start, row, 0, MPI_COMM_WORLD);
    MPI_Type_free(&row);
    if (rank == 0) {
        char tmp[512];
        FILE *f = open_tmp(name, tmp, sizeof tmp);
        if (text) {
            fprintf(f, "%d %d\n", N, N);
            for (size_t c = 0; c < (size_t)N * N; c++)
                for (int k = 0; k < n; k++)
                    fprintf(f, "%.6f%c", all[c * n + k], k == n - 1 ? '\n' : ' ');
        } else {
            float head[4] = {(float)N, (float)sim_time, (float)generation, (float)scene};
            fwrite(head, sizeof(float), 4, f);
            fwrite(all, sizeof(float), (size_t)N * N * n, f);
        }
        fclose(f);
        rename(tmp, name);
    }
    free(loc);
    free(all);
}

static void get_state(int i, int j, float *o) {     /* depth, u, v, dye; -1 = solid */
    const double *u = U + AT(i, j);
    double inv = u[0] > DRY ? 1 / u[0] : 0;
    o[0] = top[CELL(i, j)] > 0 ? -1.0f : (float)u[0];
    o[1] = (float)(u[1] * inv);
    o[2] = (float)(u[2] * inv);
    o[3] = (float)fmin(1, fmax(0, u[3] * inv));
}

static void get_ground(int i, int j, float *o) {    /* height, obstacle, material */
    size_t c = CELL(i, j);
    o[0] = (float)bed[c];
    o[1] = (float)top[c];
    o[2] = (float)mat[c];
}

/* ---- live commands --------------------------------------------------- */

static void set_block(int x, int y, double height) {
    for (int i = GHOST; i < rows + GHOST; i++)
        for (int j = 0; j < N; j++) {
            if (abs(row0 + i - GHOST - y) > 2 || abs(j - x) > 2) continue;
            top[CELL(i, j)] = height;
            if (height > 0) memset(U + AT(i, j), 0, K * sizeof(double));
        }
    share_ground();
    generation++;
}

/* Smooth mound of water, so it spreads as a ring wave. */
static void add_water(int x, int y, double amount) {
    for (int i = GHOST; i < rows + GHOST; i++)
        for (int j = 0; j < N; j++) {
            double dx = j - x, dy = row0 + i - GHOST - y, d2 = dx * dx + dy * dy;
            if (d2 > 36 || top[CELL(i, j)] > 0) continue;
            double add = amount * exp(-d2 / 8);
            U[AT(i, j)] += add;
            U[AT(i, j) + 3] += add;
        }
}

static double clamp(double v, double lo, double hi) { return fmin(fmax(v, lo), hi); }

static int apply_command(const char *line) {        /* returns 1 on "quit" */
    char w[32] = "", arg[32] = "";
    int x, y;
    double v = 0;
    sscanf(line, "%31s %31s", w, arg);
    int num = sscanf(arg, "%lf", &v) == 1 && isfinite(v);
    if (rank == 0 && strcmp(w, "add")) log_line("command: %s\n", line);

    if (!strcmp(w, "add") && sscanf(line, "%*s %d %d %lf", &x, &y, &v) == 3 && isfinite(v))
        add_water(x, y, clamp(v, 0, 5));
    else if (!strcmp(w, "block") && sscanf(line, "%*s %d %d", &x, &y) == 2) set_block(x, y, 5);
    else if (!strcmp(w, "unblock") && sscanf(line, "%*s %d %d", &x, &y) == 2) set_block(x, y, 0);
    else if (!strcmp(w, "visc") && num) visc = clamp(v, 0, 0.5);
    else if (!strcmp(w, "rain") && num) rain = clamp(v, 0, 0.002);
    else if (!strcmp(w, "inflow") && num) inflow_scale = clamp(v, 0, 3);
    else if (!strcmp(w, "speed") && num) speed = clamp(v, 0.25, 10);
    else if (!strcmp(w, "gate")) set_gate(!gate_open);
    else if (!strcmp(w, "pause")) paused = 1;
    else if (!strcmp(w, "resume")) paused = 0;
    else if (!strcmp(w, "reset")) init_scene(scene);
    else if (!strcmp(w, "scene")) {
        for (int s = 0; s < NSCENES; s++)
            if (!strcmp(arg, scene_name[s])) init_scene(s);
    } else if (!strcmp(w, "quit")) return 1;
    return 0;
}

/* Rank 0: read new complete lines from commands.txt. Returns their length. */
static int read_commands(char *buf, long *offset) {
    FILE *f = fopen("commands.txt", "r");
    if (!f) return 0;
    fseek(f, *offset, SEEK_SET);
    size_t n = fread(buf, 1, CMD_MAX - 1, f);
    fclose(f);
    while (n > 0 && buf[n - 1] != '\n') n--;
    buf[n] = '\0';
    *offset += (long)n;
    return (int)n;
}

static void run_live(const char *out) {
    static char buf[CMD_MAX];
    long offset = 0, steps = 0;
    int shown = 0;                                  /* generation of ground.bin */
    double start = MPI_Wtime(), last_frame = 0, last_log = 0, last_text = 0;
    double ahead = 0, last = start, dt = 0, vmax = 0;

    if (rank == 0) {
        FILE *f = fopen("commands.txt", "w");       /* start with no old commands */
        if (f) fclose(f);
        log_fp = fopen("solver.log", "w");
        log_line("start: scene=%s grid=%dx%d ranks=%d threads=%d\n", scene_name[scene], N, N,
                 size, omp_get_max_threads());
    }
    for (;;) {
        /* rank 0 decides, everyone follows: {command length, frame?, log?, text?} */
        int msg[4] = {0, 0, 0, 0};
        if (rank == 0) {
            double now = MPI_Wtime();
            ahead -= (now - last) * speed;          /* keep pace with the clock */
            if (ahead < -0.5 || paused) ahead = 0;
            last = now;
            if (ahead > 0) usleep((useconds_t)(fmin(ahead / speed, 0.05) * 1e6));
            msg[0] = read_commands(buf, &offset);
            if (now - last_frame > FRAME_S) { msg[1] = 1; last_frame = now; }
            if (now - last_log > 1 && !paused) { msg[2] = 1; last_log = now; }
            if (now - last_text > 1) { msg[3] = 1; last_text = now; }
        }
        MPI_Bcast(msg, 4, MPI_INT, 0, MPI_COMM_WORLD);
        if (msg[0]) {
            MPI_Bcast(buf, msg[0] + 1, MPI_CHAR, 0, MPI_COMM_WORLD);
            for (char *save, *l = strtok_r(buf, "\n", &save); l; l = strtok_r(NULL, "\n", &save))
                if (apply_command(l)) return;
        }
        if (shown != generation) { write_grid("ground.bin", 3, get_ground, 0); shown = generation; }
        if (msg[1]) write_grid("state.bin", 4, get_state, 0);
        if (msg[3]) write_grid(out, 4, get_state, 1);
        if (msg[2]) {
            double water = total_water();
            if (rank == 0)
                log_line("t=%7.1f s  step %6ld  dt %.3f  vmax %5.2f m/s  water %8.0f m3  mpi %4.1f%%\n",
                         sim_time, steps, dt, vmax, water, 100 * comm_time / (MPI_Wtime() - start));
        }
        if (paused) { usleep(30000); continue; }
        dt = advance(&vmax);
        ahead += dt;
        steps++;
    }
}

int main(int argc, char **argv) {
    int provided;                       /* only the main thread calls MPI */
    MPI_Init_thread(&argc, &argv, MPI_THREAD_FUNNELED, &provided);
    if (provided < MPI_THREAD_FUNNELED) {
        fprintf(stderr, "this MPI library does not support threads\n");
        MPI_Abort(MPI_COMM_WORLD, 1);
    }
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    const char *name = argc > 4 ? argv[4] : "street", *out = argc > 5 ? argv[5] : "state.txt";
    int s = 0;
    while (s < NSCENES && strcmp(name, scene_name[s])) s++;
    N = argc > 1 ? atoi(argv[1]) : 0;
    long steps = argc > 2 ? atol(argv[2]) : -1;
    int threads = argc > 3 ? atoi(argv[3]) : 0;
    if (N < 16 || N / size < GHOST || steps < 0 || threads < 1 || s == NSCENES) {
        if (rank == 0)
            fprintf(stderr, "usage: mpirun -np P %s N STEPS THREADS [street|dam|river|flat|lake] "
                            "[state.txt]\nN must be >= 16, with at least 2 rows per rank\n", argv[0]);
        MPI_Finalize();
        return 1;
    }
    omp_set_num_threads(threads);
    if (getenv("BALANCE")) balance = atof(getenv("BALANCE"));
    start = new_array(NULL, (size + 1) * sizeof *start);
    for (int r = 0; r <= size; r++) start[r] = (int)((long)N * r / size);
    row0 = start[rank];
    rows = start[rank + 1] - row0;

    size_t cells = (size_t)(rows + 2 * GHOST) * N;
    U = new_array(NULL, cells * K * sizeof *U);
    bed = new_array(NULL, cells * sizeof *bed);
    top = new_array(NULL, cells * sizeof *top);
    inflow = new_array(NULL, cells * sizeof *inflow);
    mat = new_array(NULL, cells * sizeof *mat);
    alloc_scratch();

    init_scene(s);
    if (steps == 0) {
        run_live(out);
        if (rank == 0) log_line("stopped at t=%.1f s\n", sim_time);
    } else {
        double water0 = total_water(), vmax;
        comm_time = 0;
        double t0 = MPI_Wtime();
        for (long k = 0; k < steps; k++) advance(&vmax);
        double elapsed = MPI_Wtime() - t0, comm;
        MPI_Reduce(&comm_time, &comm, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
        double water1 = total_water();
        write_grid(out, 4, get_state, 1);
        if (rank == 0) {
            printf("rows per rank:");
            for (int r = 0; r < size; r++) printf(" %d", start[r + 1] - start[r]);
            printf(" (moved %d times)\nRESULT scenario=%s ranks=%d threads=%d N=%d steps=%ld sim_time=%.4f "
                   "time=%.4f comm=%.4f mass0=%.6f mass1=%.6f\n",
                   moves, name, size, threads, N, steps, sim_time, elapsed, comm, water0, water1);
        }
    }
    MPI_Finalize();
    return 0;
}
