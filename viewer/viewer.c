/*
 * viewer.c - live view of the HydroSim solver (C, GLUT + OpenGL).
 *
 * Usage:  ./viewer [state.txt] [commands.txt] [--snapshot file.bmp MODE]
 *   Start the solver first in live mode:  mpirun -np 4 ./hydro 256 0 2 street
 *
 * Mouse
 *   left button (hold and drag)   add water
 *   right button                  place a building (3x3 block)
 *   middle button                 remove a building
 *
 * Keys
 *   0 water (default, shaded)   1 depth   2 speed   3 pressure   4 density
 *   a          velocity arrows on/off
 *   space      pause / resume the solver
 *   r          reset the scenario
 *   z / Z      viscosity down / up
 *   , / .      rain down / up (street)
 *   - / =      injection strength down / up
 *   x          stop the solver (quit)
 *   q or Esc   close this window (solver keeps running)
 *
 * The picture is smoothed (bilinear) to window size, and the water surface
 * is shaded from its slope. The window redraws 20 times a second; the state
 * file is reloaded every 0.3 s.
 */

#include <GLUT/glut.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define RELOAD_MS 300
#define ANIM_MS 50
#define ZOOM 3
#define G 9.81f
#define ARROW_STEP 8
#define SURF_K 6.0f      /* how strongly the surface slope bends the light */

enum { WATER, DEPTH, SPEED, PRESSURE, DENSITY };

static const char *state_file = "state.txt";
static const char *cmd_file = "commands.txt";

static int N = 0;                 /* grid is N x N */
static float *H, *U, *V, *C;      /* depth, x velocity, y velocity, density */
static float hmax, vmax;          /* ranges over water cells */
static int mode = WATER;
static int arrows = 0;
static int paused = 0;
static double visc = 0.01, rain = 0.01, inject = 0.5;
static int mouse_down = 0;
static const char *snap_file = NULL;   /* set by --snapshot: save one frame and exit */

static void send_cmd(const char *text) {
    FILE *f = fopen(cmd_file, "a");
    if (!f) return;
    fprintf(f, "%s\n", text);
    fclose(f);
}

/* Read the state file. Keeps the old picture if the file is missing or bad. */
static int load_state(void) {
    FILE *f = fopen(state_file, "r");
    if (!f) return 0;

    int n1, n2;
    if (fscanf(f, "%d %d", &n1, &n2) != 2 || n1 != n2 || n1 <= 0) {
        fclose(f);
        return 0;
    }
    if (n1 != N) {
        free(H); free(U); free(V); free(C);
        size_t cells = (size_t)n1 * n1;
        H = malloc(cells * sizeof(float));
        U = malloc(cells * sizeof(float));
        V = malloc(cells * sizeof(float));
        C = malloc(cells * sizeof(float));
        N = n1;
    }
    for (int k = 0; k < N * N; k++) {
        if (fscanf(f, "%f %f %f %f", &H[k], &U[k], &V[k], &C[k]) != 4) {
            fclose(f);
            return 0;   /* still being written: try again later */
        }
    }
    fclose(f);

    hmax = 1e-6f;
    vmax = 1e-6f;
    for (int k = 0; k < N * N; k++) {
        if (H[k] < 0.0f) continue;   /* obstacle */
        if (H[k] > hmax) hmax = H[k];
        float s = sqrtf(U[k] * U[k] + V[k] * V[k]);
        if (s > vmax) vmax = s;
    }
    return 1;
}

/* ---- sampling: bilinear over the grid, cell coordinates in [0, N-1] ---- */

static float clampf(float v, float lo, float hi) {
    return v < lo ? lo : (v > hi ? hi : v);
}

static float bilerp(const float *f, float x, float y) {
    x = clampf(x, 0.0f, (float)(N - 1));
    y = clampf(y, 0.0f, (float)(N - 1));
    int j0 = (int)x, i0 = (int)y;
    int j1 = (j0 + 1 < N) ? j0 + 1 : j0;
    int i1 = (i0 + 1 < N) ? i0 + 1 : i0;
    float fx = x - j0, fy = y - i0;
    float top = f[i0 * N + j0] * (1 - fx) + f[i0 * N + j1] * fx;
    float bot = f[i1 * N + j0] * (1 - fx) + f[i1 * N + j1] * fx;
    return top * (1 - fy) + bot * fy;
}

/* Depth as used for water: never negative (obstacles are -1). */
static float depth_at(float x, float y) {
    float d = bilerp(H, x, y);
    return d > 0.0f ? d : 0.0f;
}

static int is_solid(float x, float y) {
    int j = (int)clampf(x + 0.5f, 0, (float)(N - 1));
    int i = (int)clampf(y + 0.5f, 0, (float)(N - 1));
    return H[i * N + j] < 0.0f;
}

/* ---- colours ---- */

static void mix(const float lo[3], const float hi[3], float t,
                float *r, float *g, float *b) {
    t = clampf(t, 0.0f, 1.0f);
    *r = lo[0] + t * (hi[0] - lo[0]);
    *g = lo[1] + t * (hi[1] - lo[1]);
    *b = lo[2] + t * (hi[2] - lo[2]);
}

/* Shaded water: light from the upper left, surface bent by the depth slope,
 * tiny animated ripples, lighter where the water is fast (foam). */
static void shade_water(float x, float y, float t, float *r, float *g, float *b) {
    float d = depth_at(x, y);
    float dhdx = (depth_at(x + 1, y) - depth_at(x - 1, y)) * 0.5f;
    float dhdy = (depth_at(x, y + 1) - depth_at(x, y - 1)) * 0.5f;
    float u = bilerp(U, x, y), v = bilerp(V, x, y);
    float speed = sqrtf(u * u + v * v);

    /* small, slow ripples; only where the water moves */
    float rip = 0.01f * clampf(speed, 0.0f, 1.0f);
    float nx = -dhdx * SURF_K + rip * sinf(0.25f * x + 0.002f * t) * cosf(0.15f * y);
    float ny = -dhdy * SURF_K + rip * cosf(0.20f * y - 0.0015f * t);
    float nl = sqrtf(nx * nx + ny * ny + 1.0f);
    nx /= nl; ny /= nl;
    float nz = 1.0f / nl;

    /* light from upper left, viewer straight above */
    float L[3] = {-0.4f, 0.5f, 0.8f};
    float ll = sqrtf(L[0] * L[0] + L[1] * L[1] + L[2] * L[2]);
    L[0] /= ll; L[1] /= ll; L[2] /= ll;
    float diff = clampf(nx * L[0] + ny * L[1] + nz * L[2], 0.0f, 1.0f);
    /* Blinn-Phong highlight, halfway vector between light and viewer (0,0,1) */
    float hx = L[0], hy = L[1], hz = L[2] + 1.0f;
    float hl = sqrtf(hx * hx + hy * hy + hz * hz);
    float spec = powf(clampf((nx * hx + ny * hy + nz * hz) / hl, 0.0f, 1.0f), 40.0f);

    /* shallow water is light and clear, deep water is dark blue */
    static const float shallow[3] = {0.40f, 0.75f, 0.82f};
    static const float deep[3] = {0.05f, 0.20f, 0.40f};
    float base[3];
    mix(shallow, deep, 1.0f - expf(-d * 0.8f), &base[0], &base[1], &base[2]);

    float fr = 0.25f + 0.75f * diff;
    /* faint sky reflection: the surface tilted up reflects a brighter sky */
    float sky = 0.08f * ny;
    float foam = clampf((speed - 0.9f) * 1.2f, 0.0f, 1.0f)
               * (0.6f + 0.4f * sinf(1.3f * x + 0.7f * y + 0.003f * t));
    float foam_col[3] = {0.95f, 0.97f, 1.0f};

    float rr = base[0] * fr + spec * 0.5f + sky;
    float gg = base[1] * fr + spec * 0.5f + sky;
    float bb = base[2] * fr + spec * 0.5f + sky;
    *r = rr + (foam_col[0] - rr) * foam * 0.7f;
    *g = gg + (foam_col[1] - gg) * foam * 0.7f;
    *b = bb + (foam_col[2] - bb) * foam * 0.7f;
}

static void pixel_colour(float x, float y, float t, float *r, float *g, float *b) {
    static const float grey[3] = {0.42f, 0.42f, 0.45f};
    static const float depth_lo[3] = {0.85f, 0.95f, 1.00f}, depth_hi[3] = {0.05f, 0.20f, 0.60f};
    static const float speed_lo[3] = {0.10f, 0.10f, 0.30f}, speed_hi[3] = {1.00f, 0.90f, 0.20f};
    static const float press_lo[3] = {0.90f, 0.90f, 0.95f}, press_hi[3] = {0.50f, 0.10f, 0.50f};
    static const float dens_lo[3] = {0.95f, 0.95f, 0.90f}, dens_hi[3] = {0.60f, 0.30f, 0.00f};

    if (is_solid(x, y)) { mix(grey, grey, 0, r, g, b); return; }

    switch (mode) {
    case DEPTH:
        mix(depth_lo, depth_hi, depth_at(x, y) / hmax, r, g, b);
        break;
    case SPEED: {
        float u = bilerp(U, x, y), v = bilerp(V, x, y);
        mix(speed_lo, speed_hi, sqrtf(u * u + v * v) / vmax, r, g, b);
        break;
    }
    case PRESSURE:
        mix(press_lo, press_hi, G * depth_at(x, y) / (G * hmax), r, g, b);
        break;
    case DENSITY:
        mix(dens_lo, dens_hi, bilerp(C, x, y), r, g, b);
        break;
    default:
        shade_water(x, y, t, r, g, b);
        break;
    }
}

/* Fill rgb (w x h, bottom row first, as OpenGL expects) for the whole window. */
static void render_frame(float *rgb, int w, int h, float t) {
    for (int py = 0; py < h; py++)
        for (int px = 0; px < w; px++) {
            /* window pixel centre -> grid cell coordinates */
            float x = (px + 0.5f) * N / w - 0.5f;
            float y = (py + 0.5f) * N / h - 0.5f;   /* py = 0 is the top row */
            float *o = &rgb[((h - 1 - py) * w + px) * 3];
            pixel_colour(x, y, t, &o[0], &o[1], &o[2]);
        }
}

static void draw_arrows(void) {
    if (vmax < 1e-3f) return;   /* nothing moving: no arrows */
    float scale = (2.0f / N) * ARROW_STEP * 0.9f / vmax;
    glColor3f(1.0f, 1.0f, 1.0f);
    glBegin(GL_LINES);
    for (int i = ARROW_STEP / 2; i < N; i += ARROW_STEP)
        for (int j = ARROW_STEP / 2; j < N; j += ARROW_STEP) {
            int k = i * N + j;
            if (H[k] <= 0.0f) continue;
            float x0 = -1.0f + 2.0f * (j + 0.5f) / N;
            float y0 = 1.0f - 2.0f * (i + 0.5f) / N;
            glVertex2f(x0, y0);
            /* row index grows downwards on screen, so y velocity is flipped */
            glVertex2f(x0 + U[k] * scale, y0 - V[k] * scale);
        }
    glEnd();
}

/* Write an RGB buffer (bottom row first) as a BMP file. */
static void write_bmp(const char *path, int w, int h, const unsigned char *rgb) {
    int row = (w * 3 + 3) & ~3;          /* BMP rows are padded to 4 bytes */
    int size = row * h;
    unsigned char hdr[54] = {0};
    hdr[0] = 'B'; hdr[1] = 'M';
    *(int *)&hdr[2] = 54 + size;
    *(int *)&hdr[10] = 54;
    *(int *)&hdr[14] = 40;
    *(int *)&hdr[18] = w;
    *(int *)&hdr[22] = h;
    hdr[26] = 1;
    hdr[28] = 24;
    *(int *)&hdr[34] = size;
    FILE *f = fopen(path, "wb");
    if (!f) return;
    fwrite(hdr, 1, 54, f);
    unsigned char pad[3] = {0, 0, 0};
    for (int y = 0; y < h; y++) {
        for (int x = 0; x < w; x++) {
            const unsigned char *p = &rgb[(y * w + x) * 3];
            unsigned char bgr[3] = {p[2], p[1], p[0]};
            fwrite(bgr, 1, 3, f);
        }
        fwrite(pad, 1, row - w * 3, f);
    }
    fclose(f);
}

static void update_title(void) {
    static const char *names[] = {"water", "depth", "speed", "pressure", "density"};
    char title[256];
    snprintf(title, sizeof title,
             "HydroSim - %s%s | visc %.3f rain %.3f inject %.1f%s",
             names[mode], arrows ? " + arrows" : "", visc, rain, inject,
             paused ? " | PAUSED" : "");
    glutSetWindowTitle(title);
}

static void display(void) {
    glClearColor(0.1f, 0.1f, 0.1f, 1.0f);
    glClear(GL_COLOR_BUFFER_BIT);

    if (N > 0) {
        int w = glutGet(GLUT_WINDOW_WIDTH), h = glutGet(GLUT_WINDOW_HEIGHT);
        float t = (float)glutGet(GLUT_ELAPSED_TIME);
        float *rgb = malloc((size_t)w * h * 3 * sizeof(float));
        render_frame(rgb, w, h, t);

        glRasterPos2f(-1.0f, -1.0f);
        glPixelZoom(1.0f, 1.0f);
        glDrawPixels(w, h, GL_RGB, GL_FLOAT, rgb);
        free(rgb);

        if (arrows) draw_arrows();
    }

    if (snap_file) {
        int w = glutGet(GLUT_WINDOW_WIDTH), h = glutGet(GLUT_WINDOW_HEIGHT);
        unsigned char *px = malloc((size_t)w * h * 3);
        glFinish();
        glReadPixels(0, 0, w, h, GL_RGB, GL_UNSIGNED_BYTE, px);
        write_bmp(snap_file, w, h, px);
        free(px);
        exit(0);
    }
    glutSwapBuffers();
}

static void reshape(int w, int h) {
    glViewport(0, 0, w, h);
    glMatrixMode(GL_PROJECTION);
    glLoadIdentity();
    glOrtho(-1, 1, -1, 1, -1, 1);
    glMatrixMode(GL_MODELVIEW);
    glLoadIdentity();
}

static void timer_reload(int value) {
    (void)value;
    if (load_state()) glutPostRedisplay();
    glutTimerFunc(RELOAD_MS, timer_reload, 0);
}

static void timer_anim(int value) {
    (void)value;
    glutPostRedisplay();          /* ripples and foam keep moving */
    glutTimerFunc(ANIM_MS, timer_anim, 0);
}

/* Convert a window position to a grid cell (column x, row y). */
static void to_cell(int wx, int wy, int *x, int *y) {
    int zoom = glutGet(GLUT_WINDOW_WIDTH) / (N > 0 ? N : 1);
    if (zoom < 1) zoom = 1;
    *x = wx / zoom;
    *y = wy / zoom;
}

static void mouse(int button, int state, int wx, int wy) {
    int x, y;
    to_cell(wx, wy, &x, &y);
    char text[64];

    if (button == GLUT_LEFT_BUTTON) {
        mouse_down = (state == GLUT_DOWN);
        if (mouse_down) {
            snprintf(text, sizeof text, "add %d %d %.3f", x, y, inject);
            send_cmd(text);
        }
    } else if (state == GLUT_DOWN && button == GLUT_RIGHT_BUTTON) {
        snprintf(text, sizeof text, "block %d %d", x, y);
        send_cmd(text);
    } else if (state == GLUT_DOWN && button == GLUT_MIDDLE_BUTTON) {
        snprintf(text, sizeof text, "unblock %d %d", x, y);
        send_cmd(text);
    }
    update_title();
}

static void motion(int wx, int wy) {
    if (!mouse_down) return;
    int x, y;
    to_cell(wx, wy, &x, &y);
    char text[64];
    snprintf(text, sizeof text, "add %d %d %.3f", x, y, inject);
    send_cmd(text);
}

static void keyboard(unsigned char key, int x, int y) {
    (void)x;
    (void)y;
    char text[64];
    switch (key) {
    case 'q': case 27: exit(0);
    case 'x': send_cmd("quit"); break;
    case '0': mode = WATER; break;
    case '1': mode = DEPTH; break;
    case '2': mode = SPEED; break;
    case '3': mode = PRESSURE; break;
    case '4': mode = DENSITY; break;
    case 'a': arrows = !arrows; break;
    case ' ':
        paused = !paused;
        send_cmd(paused ? "pause" : "resume");
        break;
    case 'r': send_cmd("reset"); break;
    case 'z': visc -= 0.01; if (visc < 0.0) visc = 0.0;
        snprintf(text, sizeof text, "visc %.3f", visc); send_cmd(text); break;
    case 'Z': visc += 0.01; if (visc > 0.5) visc = 0.5;
        snprintf(text, sizeof text, "visc %.3f", visc); send_cmd(text); break;
    case ',': rain -= 0.005; if (rain < 0.0) rain = 0.0;
        snprintf(text, sizeof text, "rain %.4f", rain); send_cmd(text); break;
    case '.': rain += 0.005; if (rain > 0.05) rain = 0.05;
        snprintf(text, sizeof text, "rain %.4f", rain); send_cmd(text); break;
    case '-': inject -= 0.1; if (inject < 0.1) inject = 0.1; break;
    case '=': inject += 0.1; if (inject > 5.0) inject = 5.0; break;
    default: return;
    }
    update_title();
    glutPostRedisplay();
}

int main(int argc, char **argv) {
    /* viewer [state.txt] [commands.txt] [--snapshot file.bmp MODE] */
    if (argc > 1) state_file = argv[1];
    if (argc > 2) cmd_file = argv[2];
    if (argc > 4 && strcmp(argv[3], "--snapshot") == 0) {
        snap_file = argv[4];
        if (argc > 5) mode = atoi(argv[5]);   /* 0 water, 1 depth, 2 speed, ... */
    }

    glutInit(&argc, argv);
    glutInitDisplayMode(GLUT_DOUBLE | GLUT_RGB);

    if (!load_state()) {
        fprintf(stderr, "cannot read %s (start ./hydro in live mode first)\n", state_file);
        return 1;
    }
    glutInitWindowSize(N * ZOOM, N * ZOOM);
    glutCreateWindow("HydroSim");
    update_title();

    glutDisplayFunc(display);
    glutReshapeFunc(reshape);
    glutKeyboardFunc(keyboard);
    glutMouseFunc(mouse);
    glutMotionFunc(motion);
    glutTimerFunc(RELOAD_MS, timer_reload, 0);
    glutTimerFunc(ANIM_MS, timer_anim, 0);
    glutMainLoop();
    return 0;
}
