// SPDX-License-Identifier: MIT
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
// Copyright (c) 2026 ATOM Project Contributors

// Places the work groups of one launch on an MI308X card, and returns the
// seconds from its first group's start to its last one's end.
//
// Group i goes to engine i mod 16, on die i mod 4. A die starts its groups in
// order, each on its engine's next compute unit in turn with a free place; with
// none free the die waits. A unit runs the loads of its groups one after
// another, the oldest first, and a group that has loaded rests to its end. Or a
// group returns at once, and holds its die and its place for a while.
//
// Every load on the card runs at one speed, set by how many units load. So the
// walk keeps two clocks: `now`, and `work`, the load a unit that loads all along
// has done. A load's end is fixed on `work`, any other end on `now`, and a
// change of speed moves neither.

#include <math.h>

// PLACES is the most groups a unit holds. A tree has LEAVES leaves, HOLDS a die.
enum { DIES = 4, ENGINES = 4, UNITS = 5, PLACES = 3, HOLDS = 32, LEAVES = DIES * HOLDS };

// Ends this close count as one: exact ties would go by rounding.
static const double TOGETHER = 1e-15;

typedef struct {
    const double *rest;  // seconds, by the groups on its unit
    double load, ends;
} Group;

typedef struct {
    int groups, resting;  // the first `resting` groups rest, the next one loads
    Group group[PLACES];  // the oldest first
    int held;  // places that returned groups hold, until these times
    double until[PLACES];
} Unit;

typedef struct {
    int next;  // the launch's group it starts next
    double free;  // when it may
    int waits;  // that group's engine is full
    int last[ENGINES];  // the unit each engine used last
    int calm;  // the groups on end that returned from the first unit tried
} Die;

typedef struct {
    const int *kind;
    int kinds, groups, places;
    double die_s, place_s, fastest;
    const double *load, *rest, *speed, *slow;
    int cycle, settled;
    double now, work, end;
    int loading;  // units
    Unit unit[LEAVES];
    Die die[DIES];
    double rests[2 * LEAVES], loads[2 * LEAVES];  // each unit's next ends, as trees
} Walk;

static double least(double a, double b) { return a < b ? a : b; }

// Node i of a tree holds the least of nodes 2i and 2i + 1, so node 1 the least of all.
static void set_end(double *tree, int unit, double end) {
    int i = unit + LEAVES;
    for (tree[i] = end; i > 1; i /= 2) {
        end = least(tree[i], tree[i ^ 1]);
        if (tree[i / 2] == end) return;
        tree[i / 2] = end;
    }
}

static int first_unit(const double *tree) {
    int i = 1;
    while (i < LEAVES) i = 2 * i + (tree[2 * i] != tree[i]);
    return i - LEAVES;
}

// The whole rest of a group with `older` groups ahead of it among `groups` on its unit.
static double rest_s(const Walk *w, const Group *g, int groups, int older) {
    return g->rest[groups - 1] / w->speed[(groups - 1) * PLACES + older];
}

// What is left of a rest goes on at the speed of the group's new company.
static void rescale(const Walk *w, Group *g, int groups, int older, int now_groups, int now_older) {
    double left = (g->ends - w->now) / rest_s(w, g, groups, older);
    g->ends = w->now + left * rest_s(w, g, now_groups, now_older);
}

static void set_next_rest(Walk *w, int unit) {
    const Unit *u = &w->unit[unit];
    double end = INFINITY;
    for (int i = 0; i < u->resting; i++) end = least(end, u->group[i].ends);
    set_end(w->rests, unit, end);
}

static void start_rest(Walk *w, int unit) {
    Unit *u = &w->unit[unit];
    Group *g = &u->group[u->resting];
    g->ends = w->now + rest_s(w, g, u->groups, u->resting);
    u->resting++;
    set_next_rest(w, unit);
}

static void end_load(Walk *w, int unit) {
    Unit *u = &w->unit[unit];
    start_rest(w, unit);
    if (u->resting < u->groups) {
        set_end(w->loads, unit, w->work + u->group[u->resting].load);
    } else {
        set_end(w->loads, unit, INFINITY);
        w->loading--;
    }
}

static void add_group(Walk *w, int unit, int kind) {
    Unit *u = &w->unit[unit];
    for (int i = 0; i < u->resting; i++) rescale(w, &u->group[i], u->groups, i, u->groups + 1, i);
    Group *g = &u->group[u->groups++];
    *g = (Group){w->rest + kind * PLACES, w->load[kind], 0};
    if (g->load == 0) {
        start_rest(w, unit);
        return;
    }
    set_next_rest(w, unit);
    if (u->resting == u->groups - 1) {
        set_end(w->loads, unit, w->work + g->load);
        w->loading++;
    }
}

static void end_rest(Walk *w, int unit) {
    Unit *u = &w->unit[unit];
    int out = 0;
    for (int i = 1; i < u->resting; i++) {
        if (u->group[i].ends < u->group[out].ends) out = i;
    }
    for (int i = 0; i < u->groups; i++) {
        if (i == out) continue;
        int to = i - (i > out);
        if (i < u->resting) rescale(w, &u->group[i], u->groups, i, u->groups - 1, to);
        u->group[to] = u->group[i];
    }
    u->groups--;
    u->resting--;
    set_next_rest(w, unit);
    w->end = fmax(w->end, w->now);
    Die *d = &w->die[unit / HOLDS];
    if (d->waits && d->next / DIES % ENGINES == unit % HOLDS / UNITS) d->free = w->now + TOGETHER;
}

static void give_back(Unit *u, double at) {
    while (u->held && u->until[0] <= at + TOGETHER) {
        for (int i = 1; i < u->held; i++) u->until[i - 1] = u->until[i];
        u->held--;
    }
}

// The next unit in turn with a free place at `at`, for the die's next group. With
// none it is -1, and the die tries again once a returned group's place is free.
static int free_unit(Walk *w, int die, double at) {
    Die *d = &w->die[die];
    int engine = d->next / DIES % ENGINES, *last = &d->last[engine];
    d->free = INFINITY;
    for (int tried = 1; tried <= UNITS; tried++) {
        int turn = (*last + tried) % UNITS, unit = die * HOLDS + engine * UNITS + turn;
        Unit *u = &w->unit[unit];
        give_back(u, at);
        if (u->groups + u->held < w->places) {
            *last = turn;
            return unit;
        }
        d->calm = -1;
        if (u->held) d->free = least(d->free, u->until[0] + TOGETHER);
    }
    return -1;
}

static int next_kind(const Walk *w, const Die *d) { return w->kind[d->next % w->kinds]; }

// Where returning groups took the first unit tried for as long as a place is held,
// the rest of their run does too: whole cycles over the die's units pass at once,
// and the groups left lay down the places the run still holds at its end.
static void skip_run(Walk *w, Die *d) {
    int run = 0;
    for (int i = d->next; i < w->groups && w->kind[i % w->kinds] < 0; i += DIES) run++;
    run = run > w->settled ? (run - w->settled) / w->cycle * w->cycle : 0;
    d->next += run * DIES;
    d->free += run * w->die_s;
    d->calm = 0;
}

// Starts the die's next groups, up to one that does work. Those that return touch
// this die alone, so they start on end until an event of its own may come.
static void start_groups(Walk *w, int die) {
    Die *d = &w->die[die];
    double load_left = w->loads[DIES + die] - w->work;
    double event = least(w->rests[DIES + die], w->now + load_left * w->fastest);
    do {
        double at = d->free;
        if (d->next >= w->groups) {
            d->free = INFINITY;
            return;
        }
        int unit = free_unit(w, die, at), kind = next_kind(w, d);
        d->waits = unit < 0;
        if (d->waits) continue;
        d->next += DIES;
        d->free = at + w->die_s;
        if (kind >= 0) {
            d->calm = 0;
            w->work += (at - w->now) / w->slow[w->loading];
            w->now = at;
            add_group(w, unit, kind);
            return;
        }
        Unit *u = &w->unit[unit];
        u->until[u->held++] = at + w->place_s;
        w->end = fmax(w->end, at + w->place_s);
        if (++d->calm >= w->settled) skip_run(w, d);
    } while (d->free < event && next_kind(w, d) < 0);
}

// The launch is `repeat` times the groups `kind`: a row of `load` and `rest` each,
// or -1 for one that returns, holding its die `die_s` and its place `place_s`.
// `load` has no 0, or nothing else. `rest` is by the groups on the unit, of at most
// `places`; `speed` by those, then by the group's age among them, the oldest first;
// and `slow`, how many times as long a load takes, by the units loading.
double walk(const int *kind, int kinds, int repeat, int places, double die_s, double place_s,
            const double *load, const double *rest, const double *speed, const double *slow) {
    Walk w = {.kind = kind, .kinds = kinds, .groups = kinds * repeat, .places = places,
              .die_s = die_s, .place_s = place_s, .fastest = slow[1],
              .load = load, .rest = rest, .speed = speed, .slow = slow};
    w.cycle = ENGINES * UNITS;
    w.settled = w.cycle + (int)fmin(ceil(place_s / die_s), 1e9);  // never, at a `die_s` of 0
    for (int n = 2; n <= DIES * ENGINES * UNITS; n++) w.fastest = least(w.fastest, slow[n]);
    for (int i = 0; i < 2 * LEAVES; i++) w.rests[i] = w.loads[i] = INFINITY;
    for (int d = 0; d < DIES; d++) {
        w.die[d].next = d;
        for (int e = 0; e < ENGINES; e++) w.die[d].last[e] = UNITS - 1;
    }
    for (;;) {
        int die = 0;
        for (int d = 1; d < DIES; d++) if (w.die[d].free < w.die[die].free) die = d;
        double load_end = w.now + (w.loads[1] - w.work) * slow[w.loading];
        double event = least(load_end, w.rests[1]);
        if (w.die[die].free < event) {
            start_groups(&w, die);
        } else if (event == INFINITY) {
            return w.end;
        } else if (load_end < w.rests[1]) {
            w.now = load_end;
            w.work = w.loads[1];
            end_load(&w, first_unit(w.loads));
        } else {
            w.work += (event - w.now) / slow[w.loading];
            w.now = event;
            end_rest(&w, first_unit(w.rests));
        }
    }
}
