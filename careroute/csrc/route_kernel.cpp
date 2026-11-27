// CareRoute hot-path kernel: route timing/cost and best-insertion search.
// Compiled to a shared library and called from Python via ctypes.
//
// Node indexing: visits 0..V-1, carer homes V..V+C-1. `travel` is a row-major
// (V+C)x(V+C) matrix of minutes. Semantics mirror careroute/kernel.py exactly
// (tests assert equality on random routes).
#include <cmath>
#include <limits>

namespace {
const double INF = std::numeric_limits<double>::infinity();

struct Ctx {
    int V, C, N;
    const double* travel;
    const double* earliest;
    const double* latest;
    const double* duration;
    const double* shift_start;
    const double* shift_end;
    double w_travel, w_late, w_over, w_wait;
    int hard_tw, hard_shift;
};

Ctx g;

// Evaluate route `seq` (length n) for carer k, optionally with visit `ins`
// inserted at position `pos` (ins < 0: no insertion). Fills stats[5] =
// {travel, late, over, wait, work} when stats != nullptr.
inline double eval(int k, const int* seq, int n, int ins, int pos, double* stats) {
    const int total = n + (ins >= 0 ? 1 : 0);
    if (total == 0) {
        if (stats) { for (int i = 0; i < 5; ++i) stats[i] = 0.0; }
        return 0.0;
    }
    const int home = g.V + k;
    int prev = home;
    double t = g.shift_start[k], depart = t;
    double travel = 0, late = 0, wait = 0;
    for (int i = 0, s = 0; i < total; ++i) {
        int v;
        if (ins >= 0 && i == pos) v = ins; else v = seq[s++];
        const double tt = g.travel[prev * g.N + v];
        travel += tt;
        t += tt;
        if (t < g.earliest[v]) {
            if (i == 0) {  // leave home later rather than wait at the door
                depart += g.earliest[v] - t;
            } else {
                wait += g.earliest[v] - t;
            }
            t = g.earliest[v];
        }
        if (t > g.latest[v]) {
            if (g.hard_tw) return INF;
            late += t - g.latest[v];
        }
        t += g.duration[v];
        prev = v;
    }
    const double back = g.travel[prev * g.N + home];
    travel += back;
    t += back;
    double over = t - g.shift_end[k];
    if (over > 0) {
        if (g.hard_shift) return INF;
    } else {
        over = 0;
    }
    if (stats) {
        stats[0] = travel; stats[1] = late; stats[2] = over; stats[3] = wait; stats[4] = t - depart;
    }
    return g.w_travel * travel + g.w_late * late + g.w_over * over + g.w_wait * wait;
}
}  // namespace

extern "C" {

void cr_setup(int V, int C, const double* travel, const double* earliest, const double* latest,
              const double* duration, const double* shift_start, const double* shift_end,
              double w_travel, double w_late, double w_over, double w_wait, int hard_tw,
              int hard_shift) {
    g.V = V; g.C = C; g.N = V + C;
    g.travel = travel; g.earliest = earliest; g.latest = latest; g.duration = duration;
    g.shift_start = shift_start; g.shift_end = shift_end;
    g.w_travel = w_travel; g.w_late = w_late; g.w_over = w_over; g.w_wait = w_wait;
    g.hard_tw = hard_tw; g.hard_shift = hard_shift;
}

double cr_route_cost(int k, const int* seq, int n, double* stats) {
    return eval(k, seq, n, -1, 0, stats);
}

// Cheapest position to insert visit v into carer k's route. Returns the new
// route cost (inf if no feasible position) and writes the position to *best_pos.
double cr_best_insert(int k, const int* seq, int n, int v, int* best_pos) {
    double best = INF;
    int bp = -1;
    for (int pos = 0; pos <= n; ++pos) {
        const double c = eval(k, seq, n, v, pos, nullptr);
        if (c < best) { best = c; bp = pos; }
    }
    *best_pos = bp;
    return best;
}
}
