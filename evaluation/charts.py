"""The two charts of the report, saved as images."""

from pathlib import Path

BLUE, ORANGE = "#257de0", "#f47230"
INK, GREY, LIGHT = "#191919", "#666666", "#e4e4e4"


def _figure(width: float, height: float):
    import matplotlib

    matplotlib.use("Agg")  # draw in a file, without opening a window
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.family": "sans-serif", "font.size": 9, "text.color": INK})
    figure, axes = plt.subplots(figsize=(width, height), dpi=200, layout="constrained")
    axes.spines[["top", "right", "left"]].set_visible(False)
    axes.spines["bottom"].set_color(LIGHT)
    axes.tick_params(colors=GREY, length=0)
    axes.set_axisbelow(True)
    return figure, axes


def scores(path: Path, scored, threshold: float) -> None:
    """One dot per question: EVSE of the right and of the wrong local answers."""
    figure, axes = _figure(6.3, 2.0)
    for row, (wrong, colour) in enumerate([(True, ORANGE), (False, BLUE)]):
        values = sorted(s.uncertainty.evse for s in scored if s.wrong == wrong)
        # Dots that would overlap are moved up and down.
        heights, last = [], {}
        for value in values:
            level = 0
            while value - last.get(level, -9) < 0.055:
                level += 1
            last[level] = value
            heights.append(row + (level + 1) // 2 * 0.13 * (1 if level % 2 else -1))
        axes.scatter(values, heights, s=34, color=colour, edgecolor="white", linewidth=0.8)
    count = sum(s.wrong for s in scored)
    axes.set_yticks(
        [0, 1], [f"Wrong ({count})", f"Right ({len(scored) - count})"], color=INK
    )
    axes.set_ylim(-0.6, 1.75)
    axes.set_xlabel("EVSE (bits)", color=GREY)
    axes.axvline(threshold, color=INK, linewidth=1, linestyle=(0, (4, 3)))
    axes.text(threshold + 0.03, 1.72, f"escalated above {threshold:.2f}", va="top", color=INK)
    figure.savefig(path)


def trade_off(path: Path, summary: dict) -> None:
    """Right final answers for every possible number of API calls."""
    n = summary["questions"]
    figure, axes = _figure(6.3, 2.6)
    curve = sorted(summary["curve"], key=lambda point: point["api_calls"])
    axes.plot([0, n], [curve[0]["correct"], curve[-1]["correct"]],
              color=GREY, linewidth=1, linestyle=(0, (4, 3)), label="Questions escalated at random")
    axes.plot([p["api_calls"] for p in curve], [p["correct"] for p in curve],
              color=BLUE, linewidth=2, label="Most uncertain questions escalated first (EVSE)")
    chosen = next(r for r in summary["trade_off"] if r["threshold"] == summary["threshold"])
    axes.scatter([chosen["api_calls"]], [chosen["correct"]], s=60, color=ORANGE,
                 edgecolor="white", linewidth=1.5, zorder=3,
                 label=f"Our threshold, {summary['threshold']:.2f} bits")
    axes.grid(axis="y", color=LIGHT, linewidth=0.6)
    axes.set_xlabel(f"Questions sent to the API, out of {n}", color=GREY)
    axes.set_ylabel(f"Right final answers, out of {n}", color=GREY)
    axes.legend(frameon=False, loc="lower right", fontsize=8)
    figure.savefig(path)
