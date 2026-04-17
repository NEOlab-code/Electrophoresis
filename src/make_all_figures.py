from __future__ import annotations

import subprocess
import sys
from pathlib import Path

SCRIPTS = [
    "plot_fig01_overview.py",
    "plot_fig02_screening.py",
    "plot_fig03_henry.py",
    "plot_fig04_flow.py",
    "plot_fig05_obstacle_model.py",
    "plot_fig06_cases.py",
    "plot_toc.py",
]


def main() -> None:
    src = Path(__file__).resolve().parent
    for script in SCRIPTS:
        subprocess.run([sys.executable, str(src / script)], check=True)


if __name__ == "__main__":
    main()
