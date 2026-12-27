/* SPDX-License-Identifier: MIT
 * Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
 * Copyright (c) 2026 ATOM Project Contributors */
#include <string.h>
#include <math.h>
/* One launch of the decode attention: us from its first group's start to its last one's end. Groups in launch order, rows fastest, then partitions, then the 8 heads; group i goes to
 * engine i % 16 of die i % 4. A die starts them in that order: each takes a place on its engine's emptiest unit, and the die waits while the engine has none of its 5 x `places` free.
 * A unit with n working groups ends one every every[n-1][k] us, of which its i-th oldest gets share[n-1][i]. A group with no tokens returns: it holds a place `held` us and its die `pace` us. */
enum { ENGINES = 16, DIES = 4, UNITS = 5, MOST = 3, KNOTS = 5 };
static const double knot[KNOTS] = {1, 65, 129, 193, 256};
typedef struct { int n, returning; double tokens[MOST], left[MOST], until[MOST]; } Unit;
static Unit unit[ENGINES][UNITS];
static double at[ENGINES], end;

static double life(const double *every, const double *share, const Unit *u, int i) { /* of the i-th oldest from start to end, were the unit to stay as it is */
    int j = 0;
    while (j < KNOTS - 2 && u->tokens[i] > knot[j + 1]) j++;
    const double *e = every + (u->n - 1) * KNOTS + j;
    return (e[0] + (e[1] - e[0]) * (u->tokens[i] - knot[j]) / (knot[j + 1] - knot[j])) / share[(u->n - 1) * MOST + i];
}

static void run(int e, double to, const double *every, const double *share) {
    for (Unit *u = unit[e]; u < unit[e] + UNITS; u++) {
        for (double t = at[e]; u->n;) {
            int first = 0, kept = 0;
            double dt = INFINITY, lives[MOST];
            for (int i = 0; i < u->n; i++) if (u->left[i] * (lives[i] = life(every, share, u, i)) < dt) dt = u->left[first = i] * lives[i];
            int ends = t + dt <= to;
            if (!ends) dt = to - t;
            t += dt;
            for (int i = 0; i < u->n; i++) {
                double left = u->left[i] - dt / lives[i];
                if (ends && i == first) continue;
                u->tokens[kept] = u->tokens[i], u->left[kept++] = left;
            }
            u->n = kept;
            if (!ends) break;
            end = fmax(end, t);
        }
        int kept = 0;
        for (int i = 0; i < u->returning; i++) if (u->until[i] > to) u->until[kept++] = u->until[i];
        u->returning = kept;
    }
    at[e] = to;
}

double launch(const int *context, int rows, int partitions, int places, double pace, double held, const double *every, const double *share) {
    double die[DIES] = {0};
    memset(unit, 0, sizeof unit), memset(at, 0, sizeof at), end = 0;
    for (int i = 0; i < rows * partitions * 8; i++) {
        int tokens = context[i % rows] - 256 * (i / rows % partitions), e = i % ENGINES;
        double now = fmax(die[e % DIES], at[e]);
        for (Unit *u;;) {
            run(e, now, every, share);
            u = unit[e];
            for (int b = 1; b < UNITS; b++) if (unit[e][b].n + unit[e][b].returning < u->n + u->returning) u = unit[e] + b;
            if (u->n + u->returning < places) {
                if (tokens > 0) u->tokens[u->n] = tokens < 256 ? tokens : 256, u->left[u->n++] = 1;
                else end = fmax(end, u->until[u->returning++] = now + held);
                break;
            }
            double next = INFINITY;
            for (u = unit[e]; u < unit[e] + UNITS; u++) {
                for (int g = 0; g < u->n; g++) next = fmin(next, now + u->left[g] * life(every, share, u, g));
                for (int g = 0; g < u->returning; g++) next = fmin(next, u->until[g]);
            }
            now = next + 1e-9;
        }
        die[e % DIES] = now + pace;
    }
    for (int e = 0; e < ENGINES; e++) run(e, 1e12, every, share);
    return end;
}
