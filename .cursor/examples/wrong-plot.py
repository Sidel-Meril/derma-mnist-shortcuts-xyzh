"""Intentionally failing fixture for testing the figure-review agent.

This file MUST remain a negative example. Do not use its visual style or data
encoding as a reference for scientific figures.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt

OUT = Path(__file__).resolve().parent


def build() -> plt.Figure:
    # Intentional violations: arbitrary categories, misleading title/labels,
    # unexplained logarithmic scale, truncated range, red/green encoding,
    # dark background, unnecessary gridlines, and no uncertainty/context.
    plt.style.use("dark_background")
    fields = ["A", "B", "C", "D", "E"]
    values = [3.1, 3.2, 3.4, 4.8, 5.0]
    colours = ["#d62728", "#2ca02c", "#d62728", "#2ca02c", "#d62728"]

    fig, ax = plt.subplots(figsize=(6, 3))
    ax.bar(fields, values, color=colours)
    ax.set_title("Chart")
    ax.set_xlabel("Price")
    ax.set_ylabel("Count")
    ax.set_yscale("log")
    ax.set_ylim(3, 5.2)
    ax.grid(True)
    return fig


def main() -> None:
    fig = build()
    # Intentionally low-resolution raster-only export.
    fig.savefig(OUT / "wrong-plot.png", dpi=72)
    plt.close(fig)


if __name__ == "__main__":
    main()
