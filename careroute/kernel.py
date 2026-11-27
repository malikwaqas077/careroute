"""Route evaluation kernel with a C++ fast path and a pure-Python reference.

Both back-ends implement identical semantics; tests check they agree.
"""
from __future__ import annotations

import ctypes
import math
import os
import subprocess

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, "csrc", "route_kernel.cpp")
LIB = os.path.join(HERE, "csrc", "_route_kernel.so")
INF = math.inf


def build_cpp(force=False):
    """Compile the kernel with g++ -O3 if the .so is missing or stale."""
    if not force and os.path.exists(LIB) and os.path.getmtime(LIB) >= os.path.getmtime(SRC):
        return LIB
    cmd = ["g++", "-O3", "-march=native", "-std=c++17", "-shared", "-fPIC", SRC, "-o", LIB]
    subprocess.run(cmd, check=True, capture_output=True)
    return LIB


class _Base:
    def __init__(self, inst, comp):
        self.V, self.C = inst.V, inst.C
        self.travel = np.ascontiguousarray(inst.travel, dtype=np.float64)
        self.earliest = np.ascontiguousarray(comp.earliest, dtype=np.float64)
        self.latest = np.ascontiguousarray(comp.latest, dtype=np.float64)
        self.duration = np.array([v.duration for v in inst.visits], dtype=np.float64)
        self.shift_start = np.array([c.shift_start for c in inst.carers], dtype=np.float64)
        self.shift_end = np.ascontiguousarray(comp.shift_end, dtype=np.float64)
        self.kp = comp.kernel


class PyKernel(_Base):
    name = "python"

    def __init__(self, inst, comp):
        super().__init__(inst, comp)
        # plain lists are much faster than numpy scalars in a Python loop
        self._T = self.travel.tolist()
        self._e, self._l, self._d = self.earliest.tolist(), self.latest.tolist(), self.duration.tolist()
        self._ss, self._se = self.shift_start.tolist(), self.shift_end.tolist()

    def _eval(self, k, seq, stats=False):
        if not seq:
            return (0.0, (0.0, 0.0, 0.0, 0.0, 0.0)) if stats else 0.0
        kp, T, E, L, D = self.kp, self._T, self._e, self._l, self._d
        home = self.V + k
        prev, t = home, self._ss[k]
        depart = t
        travel = late = wait = 0.0
        for i, v in enumerate(seq):
            tt = T[prev][v]
            travel += tt
            t += tt
            if t < E[v]:
                if i == 0:
                    depart += E[v] - t
                else:
                    wait += E[v] - t
                t = E[v]
            if t > L[v]:
                if kp.hard_tw:
                    return (INF, None) if stats else INF
                late += t - L[v]
            t += D[v]
            prev = v
        back = T[prev][home]
        travel += back
        t += back
        over = t - self._se[k]
        if over > 0:
            if kp.hard_shift:
                return (INF, None) if stats else INF
        else:
            over = 0.0
        cost = kp.w_travel * travel + kp.w_late * late + kp.w_over * over + kp.w_wait * wait
        if stats:
            return cost, (travel, late, over, wait, t - depart)
        return cost

    def route_cost(self, k, seq):
        return self._eval(k, seq)

    def route_stats(self, k, seq):
        return self._eval(k, seq, stats=True)

    def best_insert(self, k, seq, v):
        best, bp = INF, -1
        for pos in range(len(seq) + 1):
            c = self._eval(k, seq[:pos] + [v] + seq[pos:])
            if c < best:
                best, bp = c, pos
        return best, bp


class CppKernel(_Base):
    name = "cpp"

    def __init__(self, inst, comp):
        super().__init__(inst, comp)
        lib = ctypes.CDLL(build_cpp())
        dp = ctypes.POINTER(ctypes.c_double)
        ip = ctypes.POINTER(ctypes.c_int)
        lib.cr_setup.argtypes = [ctypes.c_int, ctypes.c_int] + [dp] * 6 + [ctypes.c_double] * 4 + [ctypes.c_int] * 2
        lib.cr_route_cost.argtypes = [ctypes.c_int, ip, ctypes.c_int, dp]
        lib.cr_route_cost.restype = ctypes.c_double
        lib.cr_best_insert.argtypes = [ctypes.c_int, ip, ctypes.c_int, ctypes.c_int, ip]
        lib.cr_best_insert.restype = ctypes.c_double
        self.lib = lib
        self._ptr = lambda a: a.ctypes.data_as(dp)
        self._setup()
        self._pos = ctypes.c_int(0)
        self._stats = (ctypes.c_double * 5)()

    def _setup(self):
        # The library keeps raw pointers into our arrays; self keeps them alive.
        kp = self.kp
        self.lib.cr_setup(self.V, self.C, self._ptr(self.travel), self._ptr(self.earliest),
                          self._ptr(self.latest), self._ptr(self.duration), self._ptr(self.shift_start),
                          self._ptr(self.shift_end), kp.w_travel, kp.w_late, kp.w_over, kp.w_wait,
                          int(kp.hard_tw), int(kp.hard_shift))

    @staticmethod
    def _arr(seq):
        return (ctypes.c_int * max(len(seq), 1))(*seq)

    def route_cost(self, k, seq):
        return self.lib.cr_route_cost(k, self._arr(seq), len(seq), None)

    def route_stats(self, k, seq):
        c = self.lib.cr_route_cost(k, self._arr(seq), len(seq), self._stats)
        if c == INF:
            return INF, None
        return c, tuple(self._stats)

    def best_insert(self, k, seq, v):
        c = self.lib.cr_best_insert(k, self._arr(seq), len(seq), v, ctypes.byref(self._pos))
        return c, self._pos.value


def make_kernel(inst, comp, backend="cpp"):
    if backend == "cpp":
        try:
            return CppKernel(inst, comp)
        except (OSError, subprocess.CalledProcessError, FileNotFoundError) as e:  # no compiler
            print(f"[careroute] C++ kernel unavailable ({e}); using Python kernel")
    return PyKernel(inst, comp)
