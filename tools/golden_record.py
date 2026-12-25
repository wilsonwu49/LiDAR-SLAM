"""Record this machine's golden values: python tools/golden_record.py"""

import json
import platform
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from tests.full_system.test_golden import GOLDEN, load, measure


def main():
    p = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no", "--",
                        "lidar_nav", "sim"], cwd=ROOT, capture_output=True, text=True)
    if p.returncode != 0:
        print(f"refusing to record: git status failed\n{p.stderr.rstrip()}")
        return 1
    if p.stdout.strip():
        print(f"refusing to record: uncommitted changes under lidar_nav/ or sim/\n{p.stdout.rstrip()}")
        return 1
    machine = platform.machine()
    golden = load()
    golden[machine] = measure()
    GOLDEN.write_text(json.dumps(golden, indent=2) + "\n", encoding="utf-8")
    print(f"recorded {machine} in {GOLDEN.relative_to(ROOT)}")
    print(json.dumps(golden[machine], indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
