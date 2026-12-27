/* SPDX-License-Identifier: MIT
 * Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
 * Copyright (c) 2026 ATOM Project Contributors */
#include <string.h>
#include <math.h>
/* One launch of the decode attention: us from its first group's start to its last one's end. Groups in launch order, rows fastest, then partitions, then the 8 heads; group i goes to
 * engine i % 16 of die i % 4. A die starts those in that order: each takes a place on its engine's emptiest unit, and the die waits while the engine has none of its 5 x `places` free.
 * A unit loads its groups' keys one group after another, oldest first, a group in load[k] us; a loaded group ends rest[n-1][k] us later with n groups on the unit, whatever the others do.
 * A group with no tokens returns: it holds a place `held` us and its die `pace` us.
 * The first `first` partitions of the 8 heads start in every `gap`-th place, every other group returns after them: first = partitions and gap = 1 is the kernel's own order. */
enum { ENGINES = 16, DIES = 4, UNITS = 5, MOST = 3, KNOTS = 5 };
static const double knot[KNOTS] = {1, 65, 129, 193, 256};
typedef struct { double tokens, load, rest; } Group; /* the shares of its load and of the rest still to do */
typedef struct { int n, returning; Group on[MOST]; double until[MOST]; } Unit;
static Unit unit[ENGINES][UNITS];
static double at[ENGINES], end;

static double *part(Group *g) { return g->load > 0 ? &g->load : &g->rest; }

static int next(Unit *u, const double *load, const double *rest, double *takes) { /* the group whose part is done first; us each group's part takes whole, as the unit stands */
    int first = 0, loading = 0;
    for (int i = 0; i < u->n; i++) {
        int waits = u->on[i].load > 0 && loading++, j = 0;
        const double *us = u->on[i].load > 0 ? load : rest + (u->n - 1) * KNOTS;
        while (j < KNOTS - 2 && u->on[i].tokens > knot[j + 1]) j++;
        takes[i] = waits ? INFINITY : us[j] + (us[j + 1] - us[j]) * (u->on[i].tokens - knot[j]) / (knot[j + 1] - knot[j]);
        if (*part(u->on + i) * takes[i] < *part(u->on + first) * takes[first]) first = i;
    }
    return first;
}

static void run(int e, double to, const double *load, const double *rest) {
    for (Unit *u = unit[e]; u < unit[e] + UNITS; u++) {
        for (double t = at[e], takes[MOST]; u->n;) {
            int i = next(u, load, rest, takes), loaded = u->on[i].load <= 0;
            double dt = fmin(*part(u->on + i) * takes[i], to - t);
            int done = dt < to - t;
            t += dt;
            for (int g = 0; g < u->n; g++) *part(u->on + g) -= dt / takes[g];
            if (!done) break;
            if (!loaded) u->on[i].load = 0;
            else end = fmax(end, t), memmove(u->on + i, u->on + i + 1, (--u->n - i) * sizeof(Group));
        }
        int kept = 0;
        for (int i = 0; i < u->returning; i++) if (u->until[i] > to) u->until[kept++] = u->until[i];
        u->returning = kept;
    }
    at[e] = to;
}

double launch(const int *context, int rows, int partitions, int places, double pace, double held, const double *load, const double *rest, int first, int gap) {
    double die[DIES] = {0}, takes[MOST];
    memset(unit, 0, sizeof unit), memset(at, 0, sizeof at), end = 0;
    for (int i = 0; i < rows * partitions * 8; i++) {
        int l = i / rows % gap ? 8 * first : i / rows / gap, tokens = l < 8 * first ? context[i % rows] - 256 * (l % first) : 0, e = i % ENGINES;
        double now = fmax(die[e % DIES], at[e]);
        for (Unit *u;;) {
            run(e, now, load, rest);
            u = unit[e];
            for (int b = 1; b < UNITS; b++) if (unit[e][b].n + unit[e][b].returning < u->n + u->returning) u = unit[e] + b;
            if (u->n + u->returning < places) {
                if (tokens > 0) u->on[u->n++] = (Group){tokens < 256 ? tokens : 256, 1, 1};
                else end = fmax(end, u->until[u->returning++] = now + held);
                break;
            }
            double soon = INFINITY;
            for (u = unit[e]; u < unit[e] + UNITS; u++) {
                if (u->n) { int g = next(u, load, rest, takes); soon = fmin(soon, now + *part(u->on + g) * takes[g]); }
                for (int g = 0; g < u->returning; g++) soon = fmin(soon, u->until[g]);
            }
            now = soon + 1e-9;
        }
        die[e % DIES] = now + pace;
    }
    for (int e = 0; e < ENGINES; e++) run(e, 1e12, load, rest);
    return end;
}
