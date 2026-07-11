from __future__ import annotations

import os
from pathlib import Path


def configure_matplotlib_environment(config_dir: str | Path = ".mplconfig") -> None:
    if "MPLCONFIGDIR" not in os.environ:
        path = Path(config_dir)
        path.mkdir(parents=True, exist_ok=True)
        os.environ["MPLCONFIGDIR"] = str(path.resolve())
    os.environ.setdefault("MPLBACKEND", "Agg")


configure_matplotlib_environment()

import matplotlib.pyplot as plt  # noqa: E402


def configure_font_fallback() -> None:
    plt.rcParams["font.sans-serif"] = [
        "Microsoft YaHei",
        "SimHei",
        "SimSun",
        "Arial Unicode MS",
        "DejaVu Sans",
    ]
    plt.rcParams["axes.unicode_minus"] = False
