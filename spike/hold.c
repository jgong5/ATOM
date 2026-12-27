/* SPDX-License-Identifier: MIT
 * Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
 * Copyright (c) 2026 ATOM Project Contributors */
#include <string.h>
#include <math.h>
/* One launch of the decode attention: us from its first group's start to its last one's end. Groups in launch order, rows fastest, then partitions, then the 8 heads; group i goes to
 * engine i % 16 of die i % 4. A die starts those in that order: each takes a place on the next of its engine's units, in turn, that has one, and the die waits while none of its 5 x `places` is free.
 * A unit loads its groups' keys one group after another, oldest first, a group in load[k] x slow[n] us while n units of the card load; a loaded group ends rest[g-1][k] us later with g groups on the unit.
 * A group with no tokens returns: it holds a place `held` us and its die `pace` us.
 * The first `first` partitions of the 8 heads start in every `gap`-th place, every other group returns after them: first = partitions and gap = 1 is the kernel's own order.
 * Partition p of row r starts in the place of row r - shift x p. */
enum { ENGINES = 16, DIES = 4, UNITS = 5, MOST = 3, KNOTS = 5 };
static const double knot[KNOTS] = {1, 65, 129, 193, 256};
typedef struct { double tokens, load, rest; } Group; /* us of its load still to do with no other unit loading; the share of its rest still to do */
typedef struct { int n, returning; Group on[MOST]; double until[MOST], t, w, rested, loaded; } Unit; /* its groups as they stood at t and w; when its next rest ends, at which w its next load does */
static Unit unit[ENGINES * UNITS];
static double now, work; /* us; us of load a unit that loads all along has done */

static double between(const double *us, double tokens) {
    int j = 0;
    while (j < KNOTS - 2 && tokens > knot[j + 1]) j++;
    return us[j] + (us[j + 1] - us[j]) * (tokens - knot[j]) / (knot[j + 1] - knot[j]);
}

static int loads(const Unit *u) { for (int i = 0; i < u->n; i++) if (u->on[i].load > 0) return i + 1; return 0; } /* 1 + the place of the group whose keys it loads, 0 if none */

static void settle(Unit *u, const double *rest) { /* its groups brought to now */
    int loading = 0;
    for (int i = 0; i < u->n; i++) {
        Group *g = u->on + i;
        if (g->load <= 0) g->rest -= (now - u->t) / between(rest + (u->n - 1) * KNOTS, g->tokens);
        else if (!loading++) g->load -= work - u->w;
    }
    u->t = now, u->w = work;
}

static int next(Unit *u, const double *rest) { /* the loaded group that ends first */
    int first = -1;
    u->rested = u->loaded = INFINITY;
    for (int i = 0; i < u->n; i++) {
        Group *g = u->on + i;
        double ends = now + g->rest * between(rest + (u->n - 1) * KNOTS, g->tokens);
        if (g->load > 0) u->loaded = fmin(u->loaded, work + (u->loaded < INFINITY ? INFINITY : g->load));
        else if (ends < u->rested) u->rested = ends, first = i;
    }
    return first;
}

double launch(const int *context, int rows, int partitions, int places, double pace, double held, const double *load, const double *rest, const double *slow, int first, int gap, int shift) {
    int last[ENGINES], at[DIES], waits[DIES] = {0}, loading = 0, stale = 1, on = 0;
    double die[DIES] = {0}, end = 0, soon = INFINITY;
    for (int e = 0; e < ENGINES; e++) last[e] = 4;
    for (int d = 0; d < DIES; d++) at[d] = d;
    memset(unit, 0, sizeof unit), now = work = 0;
    for (int b = 0; b < ENGINES * UNITS; b++) unit[b].rested = unit[b].loaded = INFINITY;
    for (;;) {
        int d = 0;
        for (int k = 1; k < DIES; k++) if (die[k] < die[d]) d = k;
        if (stale) {
            soon = INFINITY, stale = 0;
            for (int b = 0; b < ENGINES * UNITS; b++) {
                double t = fmin(unit[b].rested, now + (unit[b].loaded - work) * slow[loading]);
                if (t < soon) soon = t, on = b;
            }
        }
        double t = fmin(soon, die[d]);
        if (t == INFINITY) return end;
        if (t > now) work += (t - now) / slow[loading], now = t;
        if (soon <= die[d]) {
            Unit *u = unit + on;
            int was = loads(u), rests = u->rested <= now, e = on / UNITS;
            settle(u, rest);
            if (rests) {
                int i = next(u, rest);
                memmove(u->on + i, u->on + i + 1, (--u->n - i) * sizeof(Group)), end = fmax(end, now);
                if (waits[e % DIES] && at[e % DIES] % ENGINES == e) die[e % DIES] = now;
            } else u->on[was - 1].load = 0;
            next(u, rest), loading += !!loads(u) - !!was, stale = 1;
            continue;
        }
        int i = at[d], e = i % ENGINES, l = i / rows, p = l % gap ? 8 * first : l / gap, free = -1;
        if (i >= rows * partitions * 8) { die[d] = INFINITY; continue; }
        waits[d] = 1, die[d] = INFINITY;
        for (int b = 1; b <= UNITS && free < 0; b++) {
            Unit *u = unit + e * UNITS + (last[e] + b) % UNITS;
            int kept = 0;
            for (int g = 0; g < u->returning; g++) if (u->until[g] > now) die[d] = fmin(die[d], u->until[kept++] = u->until[g]);
            u->returning = kept;
            if (u->n + kept < places) free = (last[e] + b) % UNITS;
        }
        if (free < 0) continue;
        Unit *u = unit + e * UNITS + (last[e] = free);
        int tokens = p < 8 * first ? context[(i % rows + shift * (p % first)) % rows] - 256 * (p % first) : 0;
        if (tokens > 0) {
            int was = loads(u);
            tokens = tokens < 256 ? tokens : 256;
            settle(u, rest), u->on[u->n++] = (Group){tokens, between(load, tokens), 1};
            next(u, rest), loading += !!loads(u) - !!was, stale = 1;
        } else end = fmax(end, u->until[u->returning++] = now + held);
        waits[d] = 0, die[d] = now + pace, at[d] += DIES;
    }
}
