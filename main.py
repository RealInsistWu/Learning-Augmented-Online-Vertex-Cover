#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Experiments for learning-augmented online vertex cover.

Protocol implemented here:
  * ER bipartite/general graphs with p in {0.1, 0.2, 0.5}; fresh graph and weights per trial.
  * Oregon-1 real graphs; fresh random U/V partition and weights per graph/trial.
  * Average competitive ratio = mean(online cost / offline optimum cost).
  * Curves are compared at fixed lambda values; no consistency matching is used.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import logging
import math
import time
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Mapping, Optional, Sequence, Set, Tuple, Union

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import matplotlib.patheffects as path_effects
import networkx as nx
import numpy as np
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.lines import Line2D
from matplotlib.offsetbox import (
    AnchoredOffsetbox,
    DrawingArea,
    HPacker,
    OffsetBox,
    TextArea,
    VPacker,
)
from matplotlib.text import Text
from matplotlib.transforms import Bbox
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import coo_matrix

plt.rcParams.update({
    "font.family": "Helvetica",
    "font.weight": "normal",
    "mathtext.fontset": "cm",
    "text.usetex": False,
    "axes.linewidth": 1.6,
    "grid.linewidth": 1.6,
    "svg.fonttype": "path",
})


class _LowFontTimestampFilter(logging.Filter):
    """Silence a harmless fontTools warning from legacy font metadata."""

    def filter(self, record: logging.LogRecord) -> bool:
        return "timestamp seems very low" not in record.getMessage()


logging.getLogger("fontTools.ttLib.tables._h_e_a_d").addFilter(
    _LowFontTimestampFilter()
)

Vertex = int
Edge = Tuple[int, int]

# Replacement-rate values used to evaluate the curves: 0.0, 0.1, ..., 1.0.
DEFAULT_REPLACEMENT_RATES = np.arange(0, 1, 0.1).tolist()
DEFAULT_REPLACEMENT_RATES.append(1)
# Major tick labels displayed on the horizontal axis.
REPLACEMENT_RATE_TICKS = [round(0.2 * i, 1) for i in range(6)]

# Lambda values used for the fixed-parameter comparison.
DEFAULT_LAMBDAS = [0.25, 0.5, 0.75]

OREGON_BASE_URL = "https://snap.stanford.edu/data"
OREGON_FILES = [
    "oregon1_010331.txt.gz", "oregon1_010407.txt.gz", "oregon1_010414.txt.gz",
    "oregon1_010421.txt.gz", "oregon1_010428.txt.gz", "oregon1_010505.txt.gz",
    "oregon1_010512.txt.gz", "oregon1_010519.txt.gz", "oregon1_010526.txt.gz",
]

@dataclass(frozen=True)
class Instance:
    n: int
    U: Tuple[Vertex, ...]
    V: Tuple[Vertex, ...]
    order: Tuple[Vertex, ...]
    edges: Tuple[Edge, ...]
    adj: Mapping[Vertex, Tuple[Vertex, ...]]
    w: np.ndarray


def floats(text: str) -> List[float]:
    return [float(x) for x in text.split(",") if x.strip()]


def seed(base: int, *parts: object) -> int:
    h = hashlib.sha256("|".join(map(str, (base, *parts))).encode()).digest()
    return int.from_bytes(h[:8], "little") % (2**32)


def rng(base: int, *parts: object) -> np.random.Generator:
    return np.random.default_rng(seed(base, *parts))


def edge(u: int, v: int) -> Edge:
    if u == v:
        raise ValueError("self-loop is not supported")
    return (u, v) if u < v else (v, u)


def weights(n: int, r: np.random.Generator, lo: float, hi: float) -> np.ndarray:
    if not (0 <= lo < hi):
        raise ValueError("require 0 <= weight_low < weight_high")
    return np.maximum(r.uniform(lo, hi, n), np.finfo(float).eps)


def cover_cost(w: np.ndarray, selected: np.ndarray) -> float:
    """Sum selected vertex weights without invoking the BLAS matmul path."""
    w = np.asarray(w, dtype=np.float64)
    selected = np.asarray(selected)
    if w.ndim != 1 or selected.shape != w.shape:
        raise ValueError("weights and selection vector must have the same 1-D shape")
    if not np.all(np.isfinite(w)):
        raise ValueError("vertex weights must be finite")
    return float(np.sum(w[selected.astype(bool, copy=False)], dtype=np.float64))


def reveal_adjacency(U: Sequence[int], order: Sequence[int], edges_: Sequence[Edge]) -> Dict[int, Tuple[int, ...]]:
    Uset, pos = set(U), {v: i for i, v in enumerate(order)}
    adj: Dict[int, List[int]] = {v: [] for v in order}
    for a, b in edges_:
        a_on, b_on = a in pos, b in pos
        a_off, b_off = a in Uset, b in Uset
        if a_off and b_on:
            adj[b].append(a)
        elif b_off and a_on:
            adj[a].append(b)
        elif a_on and b_on:
            later, earlier = (b, a) if pos[a] < pos[b] else (a, b)
            adj[later].append(earlier)
    return {v: tuple(ns) for v, ns in adj.items()}


def er_instance(kind: str, n_each: int, p: float, r: np.random.Generator, lo: float, hi: float, shuffle: bool) -> Instance:
    U, V = tuple(range(n_each)), tuple(range(n_each, 2 * n_each))
    order = tuple(r.permutation(V)) if shuffle else V
    es: List[Edge] = []

    uv = r.random((n_each, n_each)) < p
    us, vs = np.nonzero(uv)
    es.extend((int(u), int(n_each + v)) for u, v in zip(us, vs))

    if kind == "general":
        vv = np.triu(r.random((n_each, n_each)) < p, 1)
        i, j = np.nonzero(vv)
        es.extend((int(n_each + a), int(n_each + b)) for a, b in zip(i, j))
    elif kind != "bipartite":
        raise ValueError("kind must be bipartite or general")

    return Instance(2 * n_each, U, V, order, tuple(es), reveal_adjacency(U, order, es), weights(2 * n_each, r, lo, hi))


def download_oregon(data_dir: Path, do_download: bool) -> List[Path]:
    data_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for name in OREGON_FILES:
        path = data_dir / name
        if not path.exists():
            if not do_download:
                raise FileNotFoundError(f"{path} not found; remove --no-download or place the file there")
            url = f"{OREGON_BASE_URL}/{name}"
            print(f"download {url}", flush=True)
            urllib.request.urlretrieve(url, path)
        paths.append(path)
    return paths


def read_snap(path: Path) -> Tuple[int, Tuple[Edge, ...]]:
    raw: Set[Edge] = set()
    nodes: Set[int] = set()
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt") as f:
        for line in f:
            if not line.strip() or line.startswith("#"):
                continue
            a, b = map(int, line.split()[:2])
            if a != b:
                raw.add(edge(a, b)); nodes.update((a, b))
    mp = {old: i for i, old in enumerate(sorted(nodes))}
    return len(mp), tuple(edge(mp[a], mp[b]) for a, b in raw)


def real_instance(n_raw: int, raw_edges: Sequence[Edge], kind: str, r: np.random.Generator, lo: float, hi: float, shuffle: bool) -> Instance:
    perm = r.permutation(n_raw)
    nU = n_raw // 2
    Uraw, Vraw = set(map(int, perm[:nU])), set(map(int, perm[nU:]))
    mp = {old: i for i, old in enumerate(sorted(Uraw))}
    mp.update({old: nU + i for i, old in enumerate(sorted(Vraw))})

    es: Set[Edge] = set()
    for a, b in raw_edges:
        if a in Uraw and b in Uraw:
            continue
        if kind == "bipartite" and not ((a in Uraw and b in Vraw) or (a in Vraw and b in Uraw)):
            continue
        es.add(edge(mp[a], mp[b]))

    U, V = tuple(range(nU)), tuple(range(nU, n_raw))
    order = tuple(r.permutation(V)) if shuffle else V
    return Instance(n_raw, U, V, order, tuple(es), reveal_adjacency(U, order, tuple(es)), weights(n_raw, r, lo, hi))

def opt_bipartite(inst: Instance) -> Tuple[float, np.ndarray]:
    if not inst.edges:
        return 0.0, np.zeros(inst.n, dtype=np.int8)
    Uset, Vset = set(inst.U), set(inst.V)
    # Binary floating-point capacities can leave tiny residual arcs and make
    # NetworkX's minimum-cut partition disagree with the maximum-flow value.
    # Every finite float is an exact binary rational: a common denominator
    # gives integer capacities without rounding or changing the optimum.
    ratios = [float(weight).as_integer_ratio() for weight in inst.w]
    denominator = max(den for _, den in ratios)
    capacities = [num * (denominator // den) for num, den in ratios]
    cap_inf = sum(capacities) + 1
    G = nx.DiGraph()
    s, t = "s", "t"
    for u in inst.U:
        G.add_edge(s, u, capacity=capacities[u])
    for v in inst.V:
        G.add_edge(v, t, capacity=capacities[v])
    for a, b in inst.edges:
        if a in Uset and b in Vset:
            G.add_edge(a, b, capacity=cap_inf)
        elif b in Uset and a in Vset:
            G.add_edge(b, a, capacity=cap_inf)
        else:
            raise ValueError("bipartite optimum received a non-U-V edge")

    cut_value, (S, _) = nx.minimum_cut(G, s, t, capacity="capacity", flow_func=nx.algorithms.flow.preflow_push)
    S = set(S)
    x = np.zeros(inst.n, dtype=np.int8)
    for u in inst.U:
        x[u] = int(u not in S)
    for v in inst.V:
        x[v] = int(v in S)
    if sum(capacities[z] for z in range(inst.n) if x[z]) != cut_value:
        raise RuntimeError("Minimum-cut partition does not certify its objective")
    if any(x[u] + x[v] < 1 for u, v in inst.edges):
        raise RuntimeError("Minimum-cut returned an infeasible cover")
    return cover_cost(inst.w, x), x


def opt_general(inst: Instance) -> Tuple[float, np.ndarray]:
    if not inst.edges:
        return 0.0, np.zeros(inst.n, dtype=np.int8)
    m = len(inst.edges)
    row = np.repeat(np.arange(m), 2)
    col = np.fromiter((z for e_ in inst.edges for z in e_), dtype=int, count=2 * m)
    A = coo_matrix((np.ones(2 * m), (row, col)), shape=(m, inst.n)).tocsr()
    res = milp(
        c=inst.w.astype(float),
        integrality=np.ones(inst.n),
        bounds=Bounds(np.zeros(inst.n), np.ones(inst.n)),
        constraints=LinearConstraint(A, lb=np.ones(m), ub=np.full(m, np.inf)),
        options={"mip_rel_gap": 0.0},
    )
    if not res.success or res.x is None:
        raise RuntimeError(f"MILP failed: {res.message}")
    if res.mip_gap is None or res.mip_gap > 1e-10:
        raise RuntimeError(
            f"MILP optimum not certified: {res.message}; "
            f"relative gap={res.mip_gap}"
        )
    x = (np.asarray(res.x) >= 0.5).astype(np.int8)
    if any(x[u] + x[v] < 1 for u, v in inst.edges):
        raise RuntimeError("MILP returned an infeasible cover")
    return cover_cost(inst.w, x), x


def make_advice(opt_x: np.ndarray, order: Sequence[int], replacement_rate: float, r: np.random.Generator) -> Dict[int, int]:
    return {v: int(opt_x[v] < 0.5) if r.random() < replacement_rate else int(opt_x[v] >= 0.5) for v in order}


def advice_induced_cover(inst: Instance, advice: Mapping[int, int]) -> np.ndarray:
    """Return the vertex set obtained by blindly following the vertex-arrival advice.

    In the vertex-arrival model, advice[v] = 1 means selecting the arriving vertex v;
    advice[v] = 0 means selecting all currently revealed neighbors of v.  The union of
    these choices is a feasible vertex cover for the revealed graph and is used as the
    predicted set family A in the set-cover PDLA baseline.
    """
    predicted = np.zeros(inst.n, dtype=bool)
    for v in inst.order:
        if advice[v] == 1:
            predicted[v] = True
        else:
            for u in inst.adj[v]:
                predicted[u] = True
    return predicted

def feasible_level(ns: Sequence[int], y0: np.ndarray, w: np.ndarray, wv: float, c: float) -> float:
    if not ns:
        return 1.0
    a = np.fromiter(ns, dtype=int)
    ww = w[a]

    def lhs_minus_rhs(y: float) -> float:
        increments = np.maximum(y - y0[a], 0.0)
        return float(
            np.sum(ww * increments, dtype=np.float64) - wv * (y + c)
        )

    if lhs_minus_rhs(1.0) <= 1e-12:
        return 1.0
    # Between consecutive existing water levels the constraint is linear.
    # Solve on that interval instead of repeating 60 full vector evaluations.
    levels = y0[a]
    order = np.argsort(levels, kind="stable")
    ordered_levels, ordered_weights = levels[order], ww[order]
    slopes = np.cumsum(ordered_weights) - wv
    moments = np.cumsum(ordered_weights * ordered_levels)
    right = np.append(ordered_levels[1:], 1.0)
    candidates = np.full(len(a), np.inf)
    positive = slopes > 0
    candidates[positive] = (moments[positive] + wv*c + 1e-12) / slopes[positive]
    valid = np.flatnonzero(positive & (candidates >= ordered_levels) & (candidates <= right))
    if len(valid):
        level = float(candidates[valid[0]])
        # Round downward at a floating-point boundary, retaining the same
        # feasibility tolerance as the bisection implementation below.
        for _ in range(4):
            if lhs_minus_rhs(level) <= 1e-12:
                return level
            level = float(np.nextafter(level, 0.0))
    # Ill-conditioned cancellation is rare; keep the original bounded search.
    lo, hi = 0.0, 1.0
    for _ in range(60):
        mid = (lo + hi) / 2
        if lhs_minus_rhs(mid) <= 1e-12:
            lo = mid
        else:
            hi = mid
    return lo

def bipartite_la(inst: Instance, advice: Mapping[int, int], lam: float, r: np.random.Generator) -> float:
    den = 1 - math.exp(-lam)
    alpha, beta = 1 / den - 1, lam / den - 1
    y0 = np.zeros(inst.n)
    chosen = np.zeros(inst.n, dtype=bool)
    t = float(r.random())
    Uset = set(inst.U)
    for v in inst.order:
        ns = tuple(u for u in inst.adj[v] if u in Uset)
        y = feasible_level(ns, y0, inst.w, float(inst.w[v]), alpha if advice[v] == 0 else beta)
        if ns:
            a = np.fromiter(ns, dtype=int)
            y0[a] = np.maximum(y0[a], y)
        if y <= t:
            chosen[v] = True
        elif ns:
            chosen[a] = True
    return cover_cost(inst.w, chosen)


def greedy_allocation(inst: Instance, r: np.random.Generator) -> float:
    c = 1 / (math.e - 1)
    y0 = np.zeros(inst.n)
    chosen = np.zeros(inst.n, dtype=bool)
    t = float(r.random())
    Uset = set(inst.U)
    for v in inst.order:
        ns = tuple(u for u in inst.adj[v] if u in Uset)
        y = feasible_level(ns, y0, inst.w, float(inst.w[v]), c)
        if ns:
            a = np.fromiter(ns, dtype=int)
            y0[a] = np.maximum(y0[a], y)
        if y <= t:
            chosen[v] = True
        elif ns:
            chosen[a] = True
    return cover_cost(inst.w, chosen)


def general_la(inst: Instance, advice: Mapping[int, int], lam: float) -> float:
    chosen = np.zeros(inst.n, dtype=bool)
    load = np.zeros(inst.n)
    tau = np.full(inst.n, np.inf)
    tau[list(inst.U)] = inst.w[list(inst.U)] / lam
    eps = 1e-12
    for v in inst.order:
        load[v] = 0.0
        tau[v] = inst.w[v] if advice[v] == 1 else inst.w[v] / lam
        for u in inst.adj[v]:
            if advice[v] == 0:
                tau[u] = inst.w[u]
                if not chosen[u] and load[u] >= tau[u] - eps:
                    chosen[u] = True
            if not chosen[u] and not chosen[v]:
                d = max(0.0, min(tau[u] - load[u], tau[v] - load[v]))
                load[u] += d; load[v] += d
                if load[u] >= tau[u] - eps:
                    chosen[u] = True
                if load[v] >= tau[v] - eps:
                    chosen[v] = True
    return cover_cost(inst.w, chosen)


def primal_dual(inst: Instance) -> float:
    chosen = np.zeros(inst.n, dtype=bool)
    load = np.zeros(inst.n)
    tau = np.full(inst.n, np.inf)
    tau[list(inst.U)] = inst.w[list(inst.U)]
    eps = 1e-12

    for v in inst.order:
        load[v] = 0.0
        tau[v] = inst.w[v]

        for u in inst.adj[v]:
            if not chosen[u] and not chosen[v]:
                d = max(0.0, min(tau[u] - load[u], tau[v] - load[v]))
                load[u] += d
                load[v] += d

                if load[u] >= tau[u] - eps:
                    chosen[u] = True
                if load[v] >= tau[v] - eps:
                    chosen[v] = True

    return cover_cost(inst.w, chosen)

def blind_following(inst: Instance, advice: Mapping[int, int]) -> float:
    """Blind-Following baseline for online vertex cover.

    Starting from C = empty, process each arriving online vertex v and then each
    newly revealed edge (u, v).  If the edge is still uncovered and a_v = 0,
    choose u; otherwise choose v.  Decisions are irrevocable, and every revealed
    edge is covered immediately after it is processed.
    """
    chosen = np.zeros(inst.n, dtype=bool)
    for v in inst.order:
        av = int(advice[v])
        for u in inst.adj[v]:
            # if not chosen[u] and not chosen[v]:
            if av == 0:
                chosen[u] = True
            else:
                chosen[v] = True
    return cover_cost(inst.w, chosen)

def set_cover_pdla(inst: Instance, advice: Mapping[int, int], lam: float, r: np.random.Generator) -> float:
    """Set-cover PDLA baseline specialized to online vertex cover.

    Algorithm 2 of Bamas-Maggiori-Svensson is a fractional online set-cover
    algorithm.  Here the elements are revealed edges and the sets are vertices.
    When a vertex v arrives, its revealed incident edges (u, v) are processed one
    by one in a random order, as requested.  The predicted set cover A is the
    advice-induced vertex cover produced by the same vertex-arrival advice bits.

    The fractional PDLA update is rounded online using the Alon et al. style
    monotone set-cover rounding: pre-sample O(log |U|) independent thresholds for
    every set/vertex, and irrevocably select a vertex as soon as its increasing
    fractional value crosses one threshold.  In this vertex-cover specialization
    the set-cover universe U is the set of revealed edges.  If the randomized
    rounding leaves the current edge uncovered, a local repair step selects the
    cheaper endpoint so that the maintained solution is always a feasible vertex
    cover in every simulation run.
    """
    if not inst.edges:
        return 0.0

    predicted = advice_induced_cover(inst, advice)
    x = np.zeros(inst.n, dtype=float)
    chosen = np.zeros(inst.n, dtype=bool)
    eps = 1e-12

    # Alon et al.'s online rounding incurs an O(log n) multiplicative overhead,
    # where n is the set-cover universe size.  For vertex cover, elements are
    # edges, so use |E|; the constant 4 mirrors the "4 log n" augmentation bound
    # in the unweighted exposition and gives a low uncovered-edge probability.
    universe_size = max(2, len(inst.edges))
    rounding_trials = max(1, int(math.ceil(4.0 * math.log(universe_size))))
    thresholds = r.random((rounding_trials, inst.n)).min(axis=0)

    def online_round(candidates: Sequence[int]) -> None:
        """Irrevocably select any candidate whose fractional value crossed a threshold."""
        for z in candidates:
            if not chosen[z] and thresholds[z] <= x[z] + eps:
                chosen[z] = True

    for v in inst.order:
        ns = list(inst.adj[v])
        if len(ns) > 1:
            r.shuffle(ns)

        for u in ns:
            pred_u = bool(predicted[u])
            pred_v = bool(predicted[v])
            pred_count = int(pred_u) + int(pred_v)
            if pred_count == 0:
                # This should not occur because the advice-induced cover is feasible.
                # Keep the baseline well-defined if a custom advice generator is used.
                pred_u = pred_v = True
                pred_count = 2

            while x[u] + x[v] < 1.0 - eps:
                previous_sum = x[u] + x[v]
                for z, in_prediction in ((u, pred_u), (v, pred_v)):
                    wz = float(inst.w[z])
                    additive = lam / (2.0 * wz)
                    if in_prediction:
                        additive += (1.0 - lam) / (pred_count * wz)
                    x[z] = min(1.0, x[z] * (1.0 + 1.0 / wz) + additive)

                # Apply online rounding immediately after each monotone increase.
                online_round((u, v))

                if x[u] + x[v] <= previous_sum + eps:
                    # Numerical guard; the multiplicative/additive update should be increasing.
                    if inst.w[u] <= inst.w[v]:
                        x[u] = 1.0
                    else:
                        x[v] = 1.0
                    online_round((u, v))

            # Standard randomized set-cover rounding covers the edge with high
            # probability.  The repair keeps the experimental baseline feasible
            # on every realized random run, rather than only with high probability.
            if not chosen[u] and not chosen[v]:
                chosen[u if inst.w[u] <= inst.w[v] else v] = True

    return cover_cost(inst.w, chosen)


def ratio(cost: float, opt: float) -> float:
    if opt <= 1e-15:
        return 1.0 if cost <= 1e-15 else float("inf")
    return float(cost / opt)


def add_rows(rows: List[dict], inst: Instance, opt_cost: float, opt_x: np.ndarray, model: str, group: str,
             dataset: str, p: float, trial: int, args: argparse.Namespace) -> None:
    if model == "bipartite":
        base_costs = [
            ("GreedyAllocation", greedy_allocation(inst, rng(args.seed, group, dataset, p, trial, "GreedyAllocation"))),
            ("Primal-Dual", primal_dual(inst)),
        ]
    else:
        base_costs = [("Primal-Dual", primal_dual(inst))]

    for rr in args.replacement_rates:
        for base_name, base_cost in base_costs:
            rows.append(row(
                group, model, dataset, p, trial, rr, base_name,
                np.nan, base_cost, opt_cost, ratio(base_cost, opt_cost),
            ))

        adv = make_advice(opt_x, inst.order, rr, rng(args.seed, group, dataset, p, trial, rr, "advice"))

        blind_cost = blind_following(inst, adv)
        rows.append(row(
            group, model, dataset, p, trial, rr, "Blind-Following",
            np.nan, blind_cost, opt_cost, ratio(blind_cost, opt_cost),
        ))

        for lam in args.lambdas:
            if model == "bipartite":
                la_cost = bipartite_la(inst, adv, lam, rng(args.seed, group, dataset, p, trial, rr, lam, "la"))
            else:
                la_cost = general_la(inst, adv, lam)
            rows.append(row(
                group, model, dataset, p, trial, rr, f"LA(lambda={lam:g})",
                lam, la_cost, opt_cost, ratio(la_cost, opt_cost),
            ))

            pdla_cost = set_cover_pdla(inst, adv, lam, rng(args.seed, group, dataset, p, trial, rr, lam, "pdla"))
            rows.append(row(
                group, model, dataset, p, trial, rr, f"PDLA(lambda={lam:g})",
                lam, pdla_cost, opt_cost, ratio(pdla_cost, opt_cost),
            ))

def row(group: str, model: str, dataset: str, p: float, trial: int, rr: float, alg: str,
        lam: float, cost: float, opt: float, cr: float) -> dict:
    return {
        "group": group, "model": model, "dataset": dataset, "p": p, "trial": trial,
        "replacement_rate": rr, "algorithm": alg, "lambda": lam,
        "cost": cost, "opt_cost": opt, "competitive_ratio": cr,
    }


def run_er(model: str, args: argparse.Namespace) -> List[dict]:
    group = "group1_er_bipartite" if model == "bipartite" else "group2_er_general"
    rows: List[dict] = []
    for p in args.er_ps:
        print(f"\n[{group}] p={p}, trials={args.synthetic_trials}", flush=True)
        for trial in range(args.synthetic_trials):
            if trial % max(1, args.log_every) == 0:
                print(f"  trial {trial}/{args.synthetic_trials}", flush=True)
            inst = er_instance(model, args.n, p, rng(args.seed, group, p, trial, "inst"),
                               args.weight_low, args.weight_high, not args.no_shuffle_arrivals)
            opt, x = opt_bipartite(inst) if model == "bipartite" else opt_general(inst)
            add_rows(rows, inst, opt, x, model, group, "synthetic", float(p), trial, args)
    return rows


def load_oregon(args: argparse.Namespace) -> List[Tuple[str, int, Tuple[Edge, ...]]]:
    graphs = []
    for path in download_oregon(Path(args.data_dir), not args.no_download):
        n, es = read_snap(path)
        print(f"loaded {path.name}: nodes={n}, edges={len(es)}", flush=True)
        graphs.append((path.name, n, es))
    return graphs


def run_real(model: str, raw_graphs: Sequence[Tuple[str, int, Tuple[Edge, ...]]], args: argparse.Namespace) -> List[dict]:
    group = "group3_real_bipartite" if model == "bipartite" else "group4_real_general"
    rows: List[dict] = []
    print(f"\n[{group}] datasets={len(raw_graphs)}, trials each={args.real_trials}", flush=True)
    for name, n, es in raw_graphs:
        print(f"  {name}", flush=True)
        for trial in range(args.real_trials):
            if trial % max(1, args.log_every) == 0:
                print(f"    trial {trial}/{args.real_trials}", flush=True)
            inst = real_instance(n, es, model, rng(args.seed, group, name, trial, "inst"),
                                 args.weight_low, args.weight_high, not args.no_shuffle_arrivals)
            opt, x = opt_bipartite(inst) if model == "bipartite" else opt_general(inst)
            add_rows(rows, inst, opt, x, model, group, name, np.nan, trial, args)
    return rows


def summarize(raw: pd.DataFrame, error: str) -> pd.DataFrame:
    raw = raw.copy()
    raw["competitive_ratio"] = np.log10(raw["competitive_ratio"])
    keys = ["group", "model", "p", "replacement_rate", "algorithm", "lambda"]
    s = raw.groupby(keys, dropna=False)["competitive_ratio"].agg(["mean", "std", "count"]).reset_index()
    s["err"] = (s["std"] / np.sqrt(s["count"])) if error == "se" else s["std"]
    s["err"] = s["err"].fillna(0.0)
    return s

def algorithm_lambda(alg: str) -> float:
    for prefix in ("LA(lambda=", "PDLA(lambda="):
        if alg.startswith(prefix) and alg.endswith(")"):
            return float(alg[len(prefix):-1])
    return float("inf")

def algorithm_label(alg: str, lam: Optional[float] = None, model: Optional[str] = None) -> str:
    """Legend label showing the lambda used for the curve."""
    if alg.startswith("LA("):
        if model == "bipartite":
            name = "LA-B"
        elif model == "general":
            name = "LA-G"
        else:
            name = "LA"
        return rf"{name} ($\boldsymbol{{\lambda}}\mathbf{{={float(lam):.2f}}}$)"
    if alg.startswith("PDLA("):
        return rf"PDLA ($\boldsymbol{{\lambda}}\mathbf{{={float(lam):.2f}}}$)"
    return alg


# Fixed global color map for all four experiment groups.
#
# The plotting code creates separate figures for ER-bipartite, ER-general,
# real-bipartite, and real-general results.  If colors are left to Matplotlib's
# automatic cycle, the same algorithm can receive different colors in different
# figures/panels.  This map makes the color depend only on the curve identity:
#   * base algorithms are keyed by algorithm name;
#   * LA-B and LA-G share the same LA(lambda=...) color, because they are the
#     bipartite/general versions of the proposed LA curve and never appear in
#     the same figure;
#   * PDLA(lambda=...) is keyed independently, so PDLA and LA curves with the
#     same lambda remain visually distinct.
FIXED_CURVE_COLORS: Dict[Tuple[str, Optional[float]], str] = {
    ("GreedyAllocation", None): "tab:gray",
    ("Primal-Dual", None): "tab:blue",
    ("Blind-Following", None): "tab:orange",
    ("LA", 0.25): "tab:green",
    ("LA", 0.50): "tab:red",
    ("LA", 0.75): "tab:purple",
    ("PDLA", 0.25): "tab:brown",
    ("PDLA", 0.50): "tab:pink",
    ("PDLA", 0.75): "tab:olive",
}

# Used only if the user supplies additional lambda values beyond the defaults.
FALLBACK_CURVE_COLORS = [
    "tab:cyan", "tab:blue", "tab:orange", "tab:green", "tab:red",
    "tab:purple", "tab:brown", "tab:pink", "tab:gray", "tab:olive",
]


def normalized_lambda(lam: Optional[float]) -> Optional[float]:
    """Normalize lambda values so 0.5 and 0.50 hit the same color key."""
    if lam is None or not np.isfinite(lam):
        return None
    return round(float(lam), 12)


def curve_color_key(alg: str, lam: Optional[float] = None) -> Tuple[str, Optional[float]]:
    """Return the identity used to keep curve colors fixed across all plots."""
    if alg.startswith("LA(lambda="):
        return ("LA", normalized_lambda(lam if lam is not None else algorithm_lambda(alg)))
    if alg.startswith("PDLA(lambda="):
        return ("PDLA", normalized_lambda(lam if lam is not None else algorithm_lambda(alg)))
    return (alg, None)


def band_color(alg: str, lam: Optional[float] = None) -> str:
    """Return a deterministic color for one algorithm/lambda curve."""
    key = curve_color_key(alg, lam)
    if key in FIXED_CURVE_COLORS:
        return FIXED_CURVE_COLORS[key]

    # Deterministic fallback for non-default lambda values.  Do not use Python's
    # built-in hash here because it is salted differently in each interpreter.
    key_text = f"{key[0]}:{key[1]}"
    idx = int.from_bytes(hashlib.sha256(key_text.encode()).digest()[:8], "little") % len(FALLBACK_CURVE_COLORS)
    return FALLBACK_CURVE_COLORS[idx]


ACCESSIBLE_LINE_COLORS = {
    "tab:blue": "#144d74",
    "tab:brown": "#633d35",
    "tab:gray": "#515151",
    "tab:green": "#175417",
    "tab:olive": "#49490d",
    "tab:orange": "#703706",
    "tab:pink": "#673658",
    "tab:purple": "#573d70",
    "tab:red": "#8e191a"
}
LAMBDA_DASH_SCALES = {0.25: 0.65, 0.50: 1.0, 0.75: 1.6}


def curve_color(alg: str, lam: Optional[float] = None) -> str:
    """Darken the original hue while retaining the uncertainty-fill palette."""
    original = band_color(alg, lam)
    return ACCESSIBLE_LINE_COLORS.get(original, original)


def ordered_algorithms(data: pd.DataFrame, model: str) -> List[str]:
    base_order = ("GreedyAllocation", "Primal-Dual") if model == "bipartite" else ("Primal-Dual",)
    present = set(map(str, data.algorithm.dropna().unique()))
    ordered: List[str] = []
    for alg in (*base_order, "Blind-Following"):
        if alg in present:
            ordered.append(alg)
    ordered.extend(sorted((a for a in present if a.startswith("LA(lambda=")), key=algorithm_lambda))
    ordered.extend(sorted((a for a in present if a.startswith("PDLA(lambda=")), key=algorithm_lambda))
    ordered.extend(sorted(present.difference(ordered)))
    return ordered

def algorithm_line_style(algorithm: str) -> Union[str, Tuple[int, Tuple[float, ...]]]:
    """Keep method line families and distinguish lambda values in grayscale."""
    spacing = LAMBDA_DASH_SCALES.get(round(algorithm_lambda(algorithm), 12), 1.0)
    if algorithm.startswith("LA(lambda="):
        return (0, tuple(spacing * value for value in (6.0, 2.0, 1.0, 2.0)))
    if algorithm.startswith("PDLA(lambda="):
        return (0, (1.0, 3.0 * spacing))
    if algorithm == "Blind-Following":
        return "--"
    if algorithm == "Primal-Dual":
        return (0, (9.0, 2.0))
    return "-"


def plot_algorithm_curve(
    axis: Axes,
    data: pd.DataFrame,
    algorithm: str,
) -> None:
    """Plot one algorithm and its uncertainty band on a panel."""

    subset = data[data["algorithm"] == algorithm].sort_values(
        "replacement_rate"
    )
    if subset.empty:
        return
    lam = (
        float(subset["lambda"].dropna().iloc[0])
        if subset["lambda"].notna().any()
        else None
    )
    x = subset["replacement_rate"].to_numpy(float)
    y = subset["mean"].to_numpy(float)
    error = subset["err"].to_numpy(float)
    line, = axis.plot(
        x,
        y,
        linestyle=algorithm_line_style(algorithm),
        color=curve_color(algorithm, lam),
        linewidth=1.9,
        label=algorithm,
    )
    axis.fill_between(
        x,
        np.maximum(0.0, y - error),
        y + error,
        color=band_color(algorithm, lam),
        alpha=0.08,
        linewidth=0,
    )


def format_panel(
    axis: Axes,
    title: str,
    x_limits: Tuple[float, float],
) -> None:
    """Apply the shared panel typography and axes formatting."""

    axis.set_title(title, fontsize=31, fontweight="normal")
    axis.set_xticks(
        [
            tick
            for tick in REPLACEMENT_RATE_TICKS
            if x_limits[0] <= tick <= x_limits[1]
        ]
    )
    axis.set_xlim(*x_limits)
    axis.tick_params(
        axis="both",
        which="major",
        labelsize=28,
        width=1.8,
        length=6,
    )
    axis.tick_params(
        axis="both",
        which="minor",
        labelsize=28,
        width=1.6,
        length=4,
    )
    axis.grid(True, alpha=0.25)


def plot_panel(
    axis: Axes,
    data: pd.DataFrame,
    title: str,
    algorithms: Sequence[str],
    x_limits: Tuple[float, float],
) -> None:
    for algorithm in algorithms:
        plot_algorithm_curve(axis, data, algorithm)
    format_panel(axis, title, x_limits)


def save_figure(
    figure: plt.Figure,
    output: Path,
    stem: str,
    bbox_inches: Optional[Bbox] = None,
) -> None:
    """Export vector labels and enforce the main-label size at seven inches."""
    figure.canvas.draw()
    renderer = figure.canvas.get_renderer()
    labels = [t for t in figure.findobj(match=Text) if t.get_visible() and t.get_text().strip()]
    width = (
        bbox_inches.width
        if bbox_inches is not None
        else figure.get_tightbbox(renderer).width
        + 2 * float(matplotlib.rcParams["savefig.pad_inches"])
    )
    if min(t.get_fontsize() for t in labels) * 7.0 / width < 9.0:
        raise ValueError("Figure labels would be smaller than 9 pt at manuscript width")
    export_bbox = "tight" if bbox_inches is None else bbox_inches
    figure.savefig(output / f"{stem}.png", dpi=500, bbox_inches=export_bbox)
    outlined = []
    for text in labels:
        if not text.get_usetex() and not text.get_path_effects():
            text.set_path_effects([path_effects.Normal()])
            outlined.append(text)
    try:
        figure.savefig(output / f"{stem}.pdf", bbox_inches=export_bbox)
    finally:
        for text in outlined:
            text.set_path_effects([])
    with matplotlib.rc_context({"svg.fonttype": "path"}):
        figure.savefig(output / f"{stem}.svg", bbox_inches=export_bbox)


def legend_line_sample(algorithm: str) -> DrawingArea:
    """Create the native Matplotlib line sample for one legend entry."""

    sample = DrawingArea(36, 18, 0, 0)
    lam = (
        algorithm_lambda(algorithm)
        if algorithm.startswith(("LA(lambda=", "PDLA(lambda="))
        else None
    )
    sample.add_artist(
        Line2D(
            [0, 36],
            [9, 9],
            color=curve_color(algorithm, lam),
            linestyle=algorithm_line_style(algorithm),
            linewidth=1.9,
        )
    )
    return sample


def legend_label(
    algorithm: str,
    model: str,
    legend_fontsize: float = 28,
    legend_math_fontsize: float = 28,
) -> OffsetBox:
    """Build a regular-weight label with standard mathematical notation."""

    text_properties = {
        "fontsize": legend_fontsize,
        "fontweight": "normal",
    }
    if algorithm.startswith("LA(lambda="):
        family = "LA-B" if model == "bipartite" else "LA-G" if model == "general" else "LA-B/LA-G"
    elif algorithm.startswith("PDLA(lambda="):
        family = "PDLA"
    else:
        return TextArea(algorithm, textprops=text_properties)

    lam = algorithm_lambda(algorithm)
    return HPacker(
        children=[
            TextArea(f"{family} (", textprops=text_properties),
            TextArea(
                rf"$\lambda={lam:.2f}$",
                textprops={
                    "fontsize": legend_math_fontsize,
                    "usetex": False,
                },
            ),
            TextArea(")", textprops=text_properties),
        ],
        align="baseline",
        pad=0,
        sep=0,
    )


def legend_entry(
    algorithm: str,
    model: str,
    legend_fontsize: float = 28,
    legend_math_fontsize: float = 28,
) -> HPacker:
    return HPacker(
        children=[
            legend_line_sample(algorithm),
            legend_label(
                algorithm,
                model,
                legend_fontsize,
                legend_math_fontsize,
            ),
        ],
        align="center",
        pad=0,
        sep=8,
    )


def add_shared_legend(
    figure: plt.Figure,
    algorithms: Sequence[str],
    model: str,
    legend_rows: int = 2,
    legend_anchor_y: float = 1.03,
    legend_fontsize: float = 28,
    legend_math_fontsize: float = 28,
) -> None:
    if not algorithms:
        return
    columns = max(1, math.ceil(len(algorithms) / legend_rows))
    rows = math.ceil(len(algorithms) / columns)
    column_boxes = [
        VPacker(
            children=[
                legend_entry(
                    algorithms[row * columns + column],
                    model,
                    legend_fontsize,
                    legend_math_fontsize,
                )
                for row in range(rows)
                if row * columns + column < len(algorithms)
            ],
            align="left",
            pad=0,
            sep=5,
        )
        for column in range(columns)
    ]
    legend_content = HPacker(
        children=column_boxes,
        align="top",
        pad=0,
        sep=24,
    )
    legend = AnchoredOffsetbox(
        loc="upper center",
        bbox_to_anchor=(0.5, legend_anchor_y),
        bbox_transform=figure.transFigure,
        child=legend_content,
        frameon=True,
        pad=0.5,
        borderpad=0,
    )
    legend.patch.set_linewidth(1.6)
    legend.patch.set_edgecolor("0.8")
    legend.patch.set_facecolor("white")
    legend.patch.set_alpha(0.8)
    legend.patch.set_boxstyle("round,pad=0.3,rounding_size=0.2")
    figure.add_artist(legend)


def add_shared_xlabel(
    figure: plt.Figure,
    xlabel_anchor_y: float = -0.05,
) -> None:
    """Center the original label followed by a LaTeX-rendered bold variable."""

    label = TextArea(
        "Replacement rate",
        textprops={"fontsize": 32, "fontweight": "normal"},
    )
    variable = TextArea(
        r"$\eta$",
        textprops={"fontsize": 32, "usetex": False},
    )
    packed_label = HPacker(
        children=[label, variable],
        align="baseline",
        pad=0,
        sep=4,
    )
    anchored_label = AnchoredOffsetbox(
        loc="lower center",
        child=packed_label,
        bbox_to_anchor=(0.5, xlabel_anchor_y),
        bbox_transform=figure.transFigure,
        frameon=False,
        pad=0,
        borderpad=0,
    )
    figure.add_artist(anchored_label)


def finish_figure(
    figure: plt.Figure,
    output: Path,
    stem: str,
    algorithms: Sequence[str],
    model: str,
    ylabel_y: float = 0.5,
    ylabel_fontsize: float = 29,
    xlabel_anchor_y: float = -0.05,
    legend_rows: int = 2,
    legend_anchor_y: float = 1.03,
    legend_fontsize: float = 28,
    legend_math_fontsize: float = 28,
    layout_top: float = 0.80,
    panel_box_aspect: Optional[float] = None,
) -> None:
    add_shared_legend(
        figure,
        algorithms,
        model,
        legend_rows,
        legend_anchor_y,
        legend_fontsize,
        legend_math_fontsize,
    )
    add_shared_xlabel(figure, xlabel_anchor_y)
    ylabel = figure.supylabel(
        "LACR",
        fontsize=ylabel_fontsize,
        fontweight="normal",
        x=0.045,
        y=ylabel_y,
    )
    figure.tight_layout(rect=[0.04, 0.04, 0.98, layout_top])
    if len(figure.axes) > 1:
        figure.subplots_adjust(wspace=0.18)
    if panel_box_aspect is not None:
        for axis in figure.axes:
            axis.set_box_aspect(panel_box_aspect)
    if stem in {"er_bipartite", "er_general", "real_models"}:
        axes_center = sum(
            (axis.get_position().y0 + axis.get_position().y1) / 2
            for axis in figure.axes
        ) / len(figure.axes)
        ylabel.set_position((0.025, axes_center))
    export_bbox = None
    if stem in {"er_bipartite", "er_general", "real_models"}:
        for axis in figure.axes:
            axis.set_title(axis.get_title(), fontsize=31, fontweight="normal", pad=12)
        # Keep the export bounds fixed while moving LACR toward the tick labels.
        figure.canvas.draw()
        export_bbox = figure.get_tightbbox(figure.canvas.get_renderer()).padded(
            float(matplotlib.rcParams["savefig.pad_inches"])
        )
        ylabel.set_x(0.045)
    save_figure(figure, output, stem, bbox_inches=export_bbox)
    plt.close(figure)


def plots(summary: pd.DataFrame, out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    # Use the same panel shape for releases containing only real-graph results.
    er_general_box_aspect = 0.58
    er_specs = [
        ("group1_er_bipartite", "er_bipartite", "bipartite"),
        ("group2_er_general", "er_general", "general"),
    ]
    for group, stem, model in er_specs:
        data = summary[summary["group"] == group]
        if data.empty:
            continue
        p_values = sorted(data["p"].dropna().unique())
        figure, axes = plt.subplots(
            1,
            len(p_values),
            figsize=(7.3 * len(p_values), 5.9),
            sharex=True,
            sharey=False,
            squeeze=False,
        )
        algorithms = ordered_algorithms(data, model)
        x_limits = (0.0, 0.3) if group == "group2_er_general" else (0.0, 1.0)
        for panel_index, (axis, p_value) in enumerate(
            zip(axes[0], p_values)
        ):
            plot_panel(
                axis,
                data[np.isclose(data["p"].astype(float), p_value)],
                f"p={p_value:g}",
                algorithms,
                x_limits,
            )
            if panel_index > 0:
                axis.tick_params(
                    axis="y",
                    which="both",
                    left=False,
                    labelleft=False,
                )
        finish_figure(
            figure,
            out,
            stem,
            algorithms,
            model,
            legend_fontsize=28,
            legend_math_fontsize=28,
        )
        if stem == "er_general":
            panel = axes[0][0].get_position()
            er_general_box_aspect = (
                panel.height * figure.get_figheight()
                / (panel.width * figure.get_figwidth())
            )

    real_specs = [
        (
            "group3_real_bipartite",
            "Bipartite graph model",
            "real_bipartite",
            "bipartite",
        ),
        (
            "group4_real_general",
            "General graph model",
            "real_general",
            "general",
        ),
    ]
    for group, title, stem, model in real_specs:
        data = summary[summary["group"] == group]
        if data.empty:
            continue
        figure, axes = plt.subplots(
            1,
            1,
            figsize=(11, 6.8),
            sharex=True,
            sharey=False,
            squeeze=False,
        )
        algorithms = ordered_algorithms(data, model)
        plot_panel(
            axes[0][0],
            data,
            title,
            algorithms,
            (0.0, 1.0),
        )
        finish_figure(
            figure,
            out,
            stem,
            algorithms,
            model,
            ylabel_y=0.35,
            ylabel_fontsize=29,
            xlabel_anchor_y=-0.02,
            legend_rows=3,
            legend_anchor_y=1.03,
            layout_top=0.66,
        )
    real_data = summary[summary["group"].isin(["group3_real_bipartite", "group4_real_general"])]
    if not real_data.empty:
        figure, axes = plt.subplots(1, 2, figsize=(21.9, 9.0), sharex=True, sharey=False, squeeze=False)
        for axis, group, model, title in [
            (axes[0][0], "group3_real_bipartite", "bipartite", "(a) Bipartite graph model"),
            (axes[0][1], "group4_real_general", "general", "(b) General graph model"),
        ]:
            data = summary[summary["group"] == group]
            plot_panel(axis, data, title, ordered_algorithms(data, model), (0.0, 1.0))
            axis.set_yticks([0.0, 0.25, 0.5, 0.75])
        finish_figure(
            figure,
            out,
            "real_models",
            ordered_algorithms(real_data, "bipartite"),
            "both",
            xlabel_anchor_y=-0.02,
            legend_rows=3,
            legend_anchor_y=0.95,
            legend_fontsize=28,
            legend_math_fontsize=28,
            layout_top=0.73,
            panel_box_aspect=er_general_box_aspect,
        )


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--plot-only", action="store_true", help="Replot the released summary without running experiments")
    p.add_argument("--n", type=int, default=500)
    p.add_argument("--synthetic-trials", type=int, default=100)
    p.add_argument("--real-trials", type=int, default=100)
    p.add_argument("--er-ps", type=floats, default=floats("0.1,0.2,0.5"))
    p.add_argument(
        "--replacement-rates",
        type=floats,
        default=list(DEFAULT_REPLACEMENT_RATES),
        help="comma-separated replacement rates",
    )
    p.add_argument(
        "--lambdas",
        type=floats,
        default=list(DEFAULT_LAMBDAS),
        help="comma-separated lambda values",
    )
    p.add_argument("--weight-low", type=float, default=0.0)
    p.add_argument("--weight-high", type=float, default=1.0)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--data-dir", default="data/oregon1")
    p.add_argument("--out-dir", default="results")
    p.add_argument("--no-download", action="store_true")
    p.add_argument("--no-shuffle-arrivals", action="store_true")
    p.add_argument("--error", choices=["sd", "se"], default="sd")
    p.add_argument("--log-every", type=int, default=50)
    args = p.parse_args(argv)

    if any(lam <= 0 or lam >= 1 for lam in args.lambdas):
        raise ValueError("lambda values must be in (0, 1)")
    if any(rr < 0 or rr > 1 for rr in args.replacement_rates):
        raise ValueError("replacement rates must be in [0, 1]")
    return args

# def main(argv: Optional[Sequence[str]] = None) -> int:
#     args = parse_args(argv)
#     out = Path(args.out_dir)
#     out.mkdir(parents=True, exist_ok=True)

#     start = time.time()
#     summary_path = out / "summary_results.csv"
#     summary = pd.read_csv(summary_path)
#     plots(summary, out)

#     print(f"\nDone in {time.time() - start:.2f}s")
#     print(f"Summary: {summary_path}")
#     print(f"Figures: {out}")

def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    start = time.time()
    if args.plot_only:
        plots(pd.read_csv(out / "summary_results.csv"), out)
        print(f"Figures: {out}")
        return 0
    rows: List[dict] = []
    rows += run_er("bipartite", args)
    rows += run_er("general", args)

    raw_graphs = load_oregon(args)
    rows += run_real("bipartite", raw_graphs, args)
    rows += run_real("general", raw_graphs, args)

    raw = pd.DataFrame(rows)
    summary = summarize(raw, args.error)
    raw.to_csv(out / "raw_results.csv", index=False)
    summary.to_csv(out / "summary_results.csv", index=False)
    plots(summary, out)

    print(f"\nDone in {time.time() - start:.2f}s")
    print(f"Raw:     {out / 'raw_results.csv'}")
    print(f"Summary: {out / 'summary_results.csv'}")
    print(f"Figures: {out}")

if __name__ == "__main__":
    raise SystemExit(main())
