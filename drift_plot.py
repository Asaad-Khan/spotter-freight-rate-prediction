"""Render a comparison using only aggregate development-window errors."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def plot_comparison(scores, reference, primary, path):
    full = scores.loc[scores.period.eq("full")]
    table = full.pivot(index="model", columns="window", values="mae")
    dates = [*primary, "Apr-May", "Jun-Jul"]
    base = table.loc[reference, dates]
    delta = table[dates].subtract(base).drop(index=reference)
    delta = delta.loc[[m for m in full.model.unique() if m != reference]]
    ink, text, teal, rust = "#123042", "#425B67", "#00685F", "#9B431E"
    xs = [.420, .568, .756, .904]
    with plt.rc_context({"font.family": "DejaVu Sans", "font.size": 11}):
        fig = plt.figure(figsize=(11.4, 6.25), dpi=165, facecolor="white")

        def label(x, y, value, color=text, size=11, bold=False, align="left"):
            fig.text(x, y, value, color=color, fontsize=size, ha=align, va="center",
                     weight="bold" if bold else "normal")

        label(.04, .938, "FREIGHT RATE PREDICTION    /    DEVELOPMENT BACKTESTS    /    2025",
              teal, 9.5, True)
        label(.039, .858, "How the calendar models compare with the frozen ensemble", ink, 19, True)
        label(.04, .788, "Change in mean absolute error per load. A negative value means the alternative was more accurate.",
              text, 11)
        for center, title in [(.494, "PRIMARY WINDOWS"), (.830, "OVERLAPPING CHECKS")]:
            label(center, .682, title, teal, 10, True, "center")
            fig.add_artist(plt.Line2D([center - .143, center + .143], [.650, .650],
                                     color="#B2CACB", linewidth=1))
        label(.04, .601, "Forecast window", ink, 11, True)
        label(.04, .535, "Frozen ensemble MAE", text, 10.5)
        for x, name in zip(xs, dates):
            label(x, .601, name.replace("-", "–"), ink, 11, True, "center")
            label(x, .535, f"${base[name]:.2f}", text, 10.5, False, "center")
        for i, (name, row) in enumerate(delta.iterrows()):
            y = .454 - i * .074
            label(.04, y, name, ink, 11, True)
            for x, amount in zip(xs, row):
                bg, fg = ("#D5EEE9", teal) if amount < 0 else ("#FBEBE1", rust)
                fig.add_artist(plt.Rectangle((x - .069, y - .032), .138, .064,
                                             transform=fig.transFigure, facecolor=bg, linewidth=0))
                sign = "−" if amount < 0 else "+"
                label(x, y, f"{sign}${np.abs(amount):.2f}", fg, 11, True, "center")
        label(.04, .079, "Context adds weekday effects and the same-day mean market index. "
              "Each model retains the quarter-end terms.", text, 9.6)
        label(.04, .039, "Only the two primary windows contribute to pooled scores. "
              "The other windows reuse some loads at different forecast horizons.", text, 9.6)
        fig.savefig(path)
        plt.close(fig)
