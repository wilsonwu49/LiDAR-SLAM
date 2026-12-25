import json
import platform
from pathlib import Path

import numpy as np

import sim.scenarios as sc
from sim.worlds import WORLDS
from tests.testkit import Suite

GOLDEN = Path(__file__).with_name("golden.json")
CASES = {"use_covariance=True": True, "use_covariance=False": False}


def measure():
    w = WORLDS["doorway"]()
    out = {}
    for name, uc in CASES.items():
        res = sc.run(w["segments"], w["start"], w["goal"], use_covariance=uc, seed=1,
                     z_max=w["z_max"], max_cycles=w["max_cycles"])
        out[name] = dict(outcome=res["outcome"], cycles=int(res["cycles"]),
                         true_final=[float(v) for v in res["true_final"]])
    return out


def load():
    return json.loads(GOLDEN.read_text(encoding="utf-8")) if GOLDEN.exists() else {}


def main():
    T = Suite("Full system: doorway run matches the golden values")
    machine = platform.machine()
    want = load().get(machine)
    got = measure()
    if want is None:
        T.fail(f"golden.json has an entry for this machine ({machine})",
               "no entry; measured:\n" + json.dumps({machine: got}, indent=2))
        T.done()
    for name in CASES:
        g, w = got[name], want[name]
        T.section(name)
        T.check(f"{name}: same outcome", g["outcome"] == w["outcome"],
                f"got {g['outcome']}  want {w['outcome']}")
        T.check(f"{name}: same cycle count", g["cycles"] == w["cycles"],
                f"got {g['cycles']}  want {w['cycles']}")
        d = np.array(g["true_final"]) - np.array(w["true_final"])
        off = np.hypot(d[0], d[1])
        T.check(f"{name}: final position within 1 mm", off <= 1e-3, f"off by {off * 1000:.3g} mm")
        yaw = abs(np.arctan2(np.sin(d[2]), np.cos(d[2])))
        T.check(f"{name}: final yaw within 0.001 rad", yaw <= 1e-3, f"off by {yaw:.3g} rad")
    T.done()


if __name__ == "__main__":
    main()
