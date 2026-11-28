"""Where the untrusted third-party downloads live (red team RT-30).

They stay outside the repo on purpose (each in its own folder, read with `python -I`, never executed).
The folders default to /tmp and move with environment variables:
    WW_EXTERNAL  nflverse, Sleeper, ffopportunity and ID-map downloads (default /tmp/src)
    WW_DP        dynastyprocess/data files (default /tmp/dp)
"""
from __future__ import annotations

import os
from pathlib import Path

EXTERNAL = Path(os.environ.get("WW_EXTERNAL", "/tmp/src"))
DP = Path(os.environ.get("WW_DP", "/tmp/dp"))


def require(p: Path) -> Path:
    """Return `p`, or raise naming the folder setting and the download to fetch."""
    if not p.exists():
        var = "WW_DP" if p.is_relative_to(DP) else "WW_EXTERNAL"
        raise FileNotFoundError(f"{p} not found. Download it into its own folder and set {var} to that folder "
                                f"(see docs/source_mining_plan.md for each source).")
    return p
