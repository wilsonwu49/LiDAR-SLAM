import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np

import lidar_nav.navigate as nav
import sim.scenarios as sc
from experiments.two_pinch import scene, load_prior_map, START, GOAL, Z_MAX, Y_C
from lidar_nav.control.controller import ControlParams
from lidar_nav.control.obstacles import grid_to_obstacles, scan_to_obstacles
from lidar_nav.control.pure_pursuit import pure_pursuit_command
from lidar_nav.control.safety_filter_qp import safety_filter
from sim.scenarios import DT
from sim.sensors import SimSensors

OBS_X = 7.6
OFFSETS = (0.20, 0.40)
STUCK_CYCLES = 250
STUCK_DIST = 0.05
OBS_R = 0.10
N_PERIM = 24
D_APPEAR = (0.6, 1.0, 1.5)
SLIPS = (0.0, 0.15)
ARMS = {"A": [("fixed", 0.25, 0.0), ("adaptive", 0.25, 1.0)],
        "B": [("fixed", 0.25, 0.0), ("adaptive", 0.25, 1.0), ("fixed35", 0.35, 0.0)]}
MAX_CYCLES = 3000
NEAR = 1.0

_CTX = {}


class LooseParams(ControlParams):
    def __post_init__(self):
        pass


class Stuck(Exception):
    pass


class PopupSensors(SimSensors):
    def __init__(self, *a, d_appear=1.0, obs_xy=None, **kw):
        super().__init__(*a, **kw)
        self.d_appear = d_appear
        self.obs_xy = obs_xy
        self.appear_cycle = None
        self._check()

    def _check(self):
        if self.appear_cycle is None and np.linalg.norm(self.pose_true[:2] - self.obs_xy) <= self.d_appear:
            self.appear_cycle = self.cycle
            self.movers = [dict(start=tuple(self.obs_xy), vel=(0.0, 0.0), radius=OBS_R)]

    def send(self, u):
        super().send(u)
        self._check()
        if (self.appear_cycle is not None and self.cycle - self.appear_cycle > STUCK_CYCLES
                and np.linalg.norm(self.trail[-1][:2] - self.trail[-STUCK_CYCLES][:2]) < STUCK_DIST):
            raise Stuck()


def perimeter(c):
    a = np.linspace(0, 2 * np.pi, N_PERIM, endpoint=False)
    return c + OBS_R * np.column_stack([np.cos(a), np.sin(a)])


def extra_obstacles(pose, params):
    sens, variant = _CTX["sens"], _CTX["variant"]
    if variant == "A":
        angles, ranges = sens._scan_cache
        return scan_to_obstacles(ranges, angles, pose, params.d_gate, params.n_sectors)
    if sens.appear_cycle is None:
        return np.zeros((0, 2))
    pts = perimeter(sens.obs_xy)
    return pts[np.linalg.norm(pts - pose[:2], axis=1) < params.d_gate]


def control_step(pose, P, path, grid, params):
    obstacles = grid_to_obstacles(grid, pose, params.d_gate, params.n_sectors)
    extra = extra_obstacles(pose, params)
    if len(extra):
        obstacles = np.vstack([obstacles, extra])
    u_nom, carrot = pure_pursuit_command(pose, path, params.v_desired, params.lookahead_gain,
                                         params.L_min, params.L_max, params.wheelbase)
    u, info = safety_filter(u_nom, pose, obstacles, params.v_max, params.omega_max, params.R,
                            params.ell, params.alpha_gain, P=P, k=params.k)
    info.update(n_obstacles=obstacles.shape[0], carrot=carrot, obstacles=obstacles,
                u_nom=u_nom, u=u, n_extra=len(extra))
    _CTX["log"].append(dict(active=info["active"], R_eff=info["R_eff"], n_extra=len(extra),
                            pose=pose.copy()))
    return u, info


nav.control_step = control_step


def seg_dist(seg, pts):
    a, e = seg[:, :2], seg[:, 2:] - seg[:, :2]
    L2 = np.einsum("ij,ij->i", e, e)
    out = np.empty(len(pts))
    for i, p in enumerate(pts):
        t = np.clip(np.einsum("ij,ij->i", p - a, e) / np.maximum(L2, 1e-12), 0, 1)
        out[i] = np.linalg.norm(p - (a + t[:, None] * e), axis=1).min()
    return out


def map_has_obstacle(grid, c):
    xs = np.arange(c[0] - OBS_R - 0.05, c[0] + OBS_R + 0.05, grid.s / 2)
    ys = np.arange(c[1] - OBS_R - 0.05, c[1] + OBS_R + 0.05, grid.s / 2)
    lo = -np.inf
    for x in xs:
        for y in ys:
            if np.hypot(x - c[0], y - c[1]) <= OBS_R + 0.05:
                cx, cy = grid.world_to_cell(x, y)
                lo = max(lo, grid.logodds[cy, cx])
    return bool(lo >= 0.85), float(lo)


def trial(job):
    variant, arm, R, k, off, d_appear, slip, seed, keep = job
    OBS_XY = np.array([OBS_X, Y_C + off])
    seg = scene(0.80, 0.75)
    params = LooseParams()
    params.R = R
    params.k = k
    grid = sc.make_grid(width=12.0, height=10.0)
    grid.z_max = Z_MAX
    load_prior_map(seg, grid)
    grid.integrate_scan = lambda *a, **kw: None
    in_map_before, lo_before = map_has_obstacle(grid, OBS_XY)
    path0, lethal0 = nav.plan(grid, np.array(START), np.array(GOAL), params)
    path_gap = float(np.linalg.norm(path0 - OBS_XY, axis=1).min() - OBS_R)
    cx, cy = grid.world_to_cell(*OBS_XY)
    ekf = sc.make_ekf(START)
    sens = PopupSensors(seg, START, params, dt=DT, z_max=Z_MAX, sigma_range=0.02,
                        slip_frac=slip, seed=seed, d_appear=d_appear, obs_xy=OBS_XY)
    _CTX.update(sens=sens, variant=variant, log=[])
    try:
        r = nav.navigate(sens, grid, ekf, np.array(GOAL), params, dt=DT,
                         max_cycles=MAX_CYCLES, use_covariance=k > 0)
    except Stuck:
        r = dict(outcome="stuck", cycles=sens.cycle)
    in_map_after, _ = map_has_obstacle(grid, OBS_XY)

    trail = np.array(sens.trail)
    rob = params.r_robot
    d_obs = np.linalg.norm(trail[:, :2] - OBS_XY, axis=1) - OBS_R - rob
    ac = sens.appear_cycle
    clear_obs = float(d_obs[ac:].min()) if ac is not None else np.nan
    clear_wall = float(seg_dist(seg, trail[:, :2]).min() - rob)
    log = _CTX["log"]
    active = np.array([i["active"] for i in log])
    n_ext = np.array([i.get("n_extra", 0) for i in log])
    cyc = np.arange(len(log))
    near = np.zeros(len(log), bool)
    if ac is not None:
        dl = d_obs[1:len(log) + 1] + OBS_R + rob
        near = (cyc >= ac) & (dl < NEAR)
    est = np.array([i["pose"] for i in log])
    n = min(len(est), len(trail))
    pos_err = np.linalg.norm(trail[:n, :2] - est[:n, :2], axis=1)
    Reff = np.array([i["R_eff"] for i in log]) - R
    reached = int(np.linalg.norm(sens.pose_true[:2] - np.array(GOAL)) < 0.35)
    out = dict(variant=variant, arm=arm, R=R, k=k, off=off, d_appear=d_appear, slip=slip, seed=seed,
               outcome=r["outcome"], reached=reached,
               t_goal=r["cycles"] * DT if reached else np.nan,
               appeared=int(ac is not None),
               clear_obs=clear_obs, clear_wall=clear_wall,
               clear_min=float(np.nanmin([clear_obs, clear_wall])),
               coll_obs=int(clear_obs < 0) if ac is not None else 0,
               coll_any=int(np.nanmin([clear_obs, clear_wall]) < 0),
               n_int=int(active.sum()), n_int_near=int((active & near).sum()),
               n_extra_seen=int((n_ext > 0).sum()),
               err_near=float(pos_err[near[:n]].mean()) if near[:n].any() else np.nan,
               margin_near=float(Reff[near].mean()) if near.any() else np.nan,
               in_map_before=int(in_map_before), in_map_after=int(in_map_after),
               lo_before=lo_before, lethal_at_obs=int(lethal0[cy, cx]), path_gap=path_gap)
    if keep:
        out["trail"] = trail
        out["est"] = est
        out["appear_xy"] = trail[ac, :2] if ac is not None else None
    return out


def jobs(seeds, variants):
    js = []
    for v in variants:
        for arm, R, k in ARMS[v]:
            for off in OFFSETS:
                for d in D_APPEAR:
                    for s in SLIPS:
                        for seed in seeds:
                            js.append((v, arm, R, k, off, d, s, seed, seed == 1 and d == 1.0))
    return js


def main():
    lo, hi = (int(x) for x in sys.argv[sys.argv.index("--seeds") + 1].split("-")) if "--seeds" in sys.argv else (1, 100)
    variants = sys.argv[sys.argv.index("--variants") + 1] if "--variants" in sys.argv else "AB"
    tag = sys.argv[sys.argv.index("--tag") + 1] if "--tag" in sys.argv else "unknown_obstacle"
    js = jobs(range(lo, hi + 1), variants)
    rows, t0 = [], time.perf_counter()
    with ProcessPoolExecutor() as ex:
        futs = [ex.submit(trial, j) for j in js]
        for i, f in enumerate(as_completed(futs), 1):
            rows.append(f.result())
            if i % 20 == 0 or i == len(js):
                print(f"{i}/{len(js)} {time.perf_counter() - t0:.0f}s", flush=True)
    os.makedirs("experiments/results", exist_ok=True)
    import json
    def clean(v):
        if isinstance(v, np.ndarray):
            return v.tolist()
        if isinstance(v, (np.floating, np.integer)):
            return v.item()
        return v
    with open(f"experiments/results/{tag}.json", "w") as fh:
        json.dump([{k: clean(v) for k, v in r.items()} for r in rows], fh)
    print(f"wrote experiments/results/{tag}.json")


if __name__ == "__main__":
    main()
