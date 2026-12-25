import glob
import json
import sys

import numpy as np
from scipy import stats

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from experiments.two_pinch import scene
from experiments.unknown_obstacle import OBS_X, OBS_R, ARMS, D_APPEAR, SLIPS, OFFSETS
from experiments.two_pinch import Y_C

COLORS = {"fixed": "#257de0", "adaptive": "#f47230", "fixed35": "#00b894"}
NAMES = {"fixed": "fixed R=0.25", "adaptive": "adaptive R=0.25 k=1", "fixed35": "fixed R=0.35"}


def load(pattern):
    rows = []
    for f in sorted(glob.glob(pattern)):
        with open(f) as fh:
            rows += json.load(fh)
    return rows


def ci(d):
    d = np.asarray(d, float)
    d = d[~np.isnan(d)]
    n = len(d)
    if n < 2:
        return np.nan, np.nan, n
    return d.mean(), stats.t.ppf(0.975, n - 1) * d.std(ddof=1) / np.sqrt(n), n


def fmt(m, h, n):
    return "      n/a      " if np.isnan(m) else f"{m:+7.1f} ± {h:5.1f} (n={n})"


def cell(rows, v, arm, off, d, s):
    return {r["seed"]: r for r in rows if r["variant"] == v and r["arm"] == arm
            and r["off"] == off and r["d_appear"] == d and r["slip"] == s}


def report(rows):
    print(f"runs loaded: {len(rows)}")
    print("\nSANITY")
    print(f"  obstacle in planner map before run: {sum(r['in_map_before'] for r in rows)} / {len(rows)}")
    print(f"  obstacle in planner map after run:  {sum(r['in_map_after'] for r in rows)} / {len(rows)}")
    print(f"  obstacle cell lethal in costmap:    {sum(r['lethal_at_obs'] for r in rows)} / {len(rows)}")
    print(f"  max log-odds over obstacle footprint: {max(r['lo_before'] for r in rows):.2f} (occupied >= 0.85)")
    print(f"  obstacle appeared:                  {sum(r['appeared'] for r in rows)} / {len(rows)}")
    print(f"  CBF received obstacle points:       {sum(r['n_extra_seen'] > 0 for r in rows)} / {len(rows)}")
    print(f"  CBF active near obstacle (>0 cyc):  {sum(r['n_int_near'] > 0 for r in rows)} / {len(rows)}")
    for off in OFFSETS:
        g = sorted({round(r["path_gap"], 3) for r in rows if r["off"] == off})
        print(f"  offset {off:.2f} m: planned path to obstacle surface = {g} m (robot half-width 0.15)")

    for v in ARMS:
        ref_arm = ARMS[v][0][0]
        for off in OFFSETS:
            print(f"\n=== variant {v}, obstacle offset {off:.2f} m "
                  f"({'on path' if off < 0.3 else 'near path'}) ===")
            print(f"{'d_app':>5} {'slip':>4} {'arm':>20} {'succ':>5} {'stuck':>5} {'coll_obs':>8} "
                  f"{'coll_any':>8} {'clear_obs mm':>12} {'int_near':>8} {'margin mm':>9} {'err mm':>7}")
            for d in D_APPEAR:
                for s in SLIPS:
                    for arm, _, _ in ARMS[v]:
                        c = list(cell(rows, v, arm, off, d, s).values())
                        if not c:
                            continue
                        print(f"{d:5.1f} {s:4.2f} {NAMES[arm]:>20} "
                              f"{sum(r['reached'] for r in c):5d} "
                              f"{sum(r['outcome'] == 'stuck' for r in c):5d} "
                              f"{sum(r['coll_obs'] for r in c):8d} {sum(r['coll_any'] for r in c):8d} "
                              f"{np.nanmean([r['clear_obs'] for r in c]) * 1000:12.1f} "
                              f"{np.mean([r['n_int_near'] for r in c]):8.0f} "
                              f"{np.nanmean([r['margin_near'] for r in c]) * 1000:9.1f} "
                              f"{np.nanmean([r['err_near'] for r in c]) * 1000:7.0f}")
            print(f"\n  paired vs {NAMES[ref_arm]} (mean diff ± 95% CI, t-based)")
            print(f"  {'d_app':>5} {'slip':>4} {'arm':>20} {'Δ clear_obs mm':>26} {'Δ time s (both reached)':>28} "
                  f"{'int ratio':>9} {'succ +/-':>8}")
            for d in D_APPEAR:
                for s in SLIPS:
                    ref = cell(rows, v, ref_arm, off, d, s)
                    for arm, _, _ in ARMS[v][1:]:
                        c = cell(rows, v, arm, off, d, s)
                        seeds = sorted(set(ref) & set(c))
                        if not seeds:
                            continue
                        dc = [(c[k]["clear_obs"] - ref[k]["clear_obs"]) * 1000 for k in seeds]
                        dt = [c[k]["t_goal"] - ref[k]["t_goal"] for k in seeds
                              if c[k]["reached"] and ref[k]["reached"]]
                        a = np.mean([c[k]["n_int_near"] for k in seeds])
                        b = np.mean([ref[k]["n_int_near"] for k in seeds])
                        up = sum(c[k]["reached"] and not ref[k]["reached"] for k in seeds)
                        dn = sum(ref[k]["reached"] and not c[k]["reached"] for k in seeds)
                        print(f"  {d:5.1f} {s:4.2f} {NAMES[arm]:>20} {fmt(*ci(dc)):>26} "
                              f"{fmt(*ci(dt)):>28} {a / b if b else np.nan:9.2f} {up:3d}/{dn:<3d}")


def plot(rows, out):
    keep = [r for r in rows if "trail" in r]
    seg = scene(0.80, 0.75)
    for v in ARMS:
        fig, axes = plt.subplots(len(OFFSETS), len(SLIPS), figsize=(13, 6.5), sharex=True, sharey=True)
        for i, off in enumerate(OFFSETS):
            for j, s in enumerate(SLIPS):
                ax = axes[i, j]
                for x0, y0, x1, y1 in seg:
                    ax.plot([x0, x1], [y0, y1], color="#444444", lw=2)
                ax.add_patch(plt.Circle((OBS_X, Y_C + off), OBS_R, color="#888888", zorder=3))
                for arm, _, _ in ARMS[v]:
                    r = [q for q in keep if q["variant"] == v and q["arm"] == arm and q["off"] == off
                         and q["slip"] == s]
                    if not r:
                        continue
                    r = r[0]
                    t, e = np.array(r["trail"]), np.array(r["est"])
                    ax.plot(t[:, 0], t[:, 1], color=COLORS[arm], lw=2,
                            label=f"{NAMES[arm]} true ({r['outcome']})")
                    ax.plot(e[:, 0], e[:, 1], color=COLORS[arm], lw=1, ls="--")
                    if r["appear_xy"] is not None:
                        ax.plot(*r["appear_xy"], "o", ms=8, mfc="white", mec=COLORS[arm], mew=2)
                ax.set_title(f"offset {off:.2f} m, slip {s:.0%}", fontsize=10)
                ax.set_aspect("equal")
                ax.set_xlim(5.5, 10.8)
                ax.set_ylim(Y_C - 1.3, Y_C + 0.9)
                ax.grid(color="#e6e6e6", lw=0.5)
                ax.legend(fontsize=7, loc="lower left", frameon=False)
        fig.suptitle(f"Variant {v}, seed 1, appear at 1.0 m. Solid = true, dashed = EKF estimate, "
                     f"ring = robot position when obstacle appeared", fontsize=10)
        fig.tight_layout()
        fig.savefig(f"{out}/unknown_obstacle_traj_{v}.png", dpi=130)
        plt.close(fig)


if __name__ == "__main__":
    rows = load(sys.argv[1] if len(sys.argv) > 1 else "experiments/results/unknown_obstacle*.json")
    report(rows)
    plot(rows, "experiments/results")
