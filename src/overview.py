"""Средняя частота экстремальных дней при пяти расписаниях фондов."""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import pandas as pd

from .experiment import OUT, ROOT
from .market import phase_counts


def overview():
    data = pd.read_csv(OUT / "means.csv").query("group == 'main'").sort_values("c")
    ink, muted, teal, red = "#112E42", "#4A6371", "#006D68", "#B44232"
    fig = plt.figure(figsize=(12, 4.65), dpi=144, facecolor="#FFFFFF")
    ax = fig.add_axes([0, 0, 1, 1], xlim=(0, 120), ylim=(0, 46.5))
    ax.set_axis_off()

    def label(x, y, text, size, color=ink, bold=False, align="left"):
        ax.text(x, y, text, fontsize=size, color=color, va="center", ha=align,
                fontweight="bold" if bold else "normal")

    label(3, 42, "Сколько фондов пересматривают позицию в каждый из пяти дней?", 16, bold=True)
    label(3, 36.2, "Пик", 11, muted, True)
    for i in range(5):
        label(18 + i * 8, 36.2, f"День {i + 1}", 10, muted, align="center")
    label(60, 36.2, "Экстремальных дней на 1 000 сессий", 11, muted, True)
    for i, row in enumerate(data.itertuples()):
        y = 31 - i * 5.3
        color = red if row.c == 1 else teal if row.c == 0.2 else muted
        label(3, y, f"{row.c:.0%}", 12, color, True)
        for j, count in enumerate(phase_counts(row.c)):
            x = 18 + j * 8
            ax.add_patch(Rectangle((x - 3.8, y - 2.45), 7.6, 4.9, facecolor=teal,
                                   alpha=0.034 + 0.95 * count / 40, edgecolor="none"))
            label(x, y, str(count), 12, "white" if count >= 24 else ink, True, "center")
        rate = 10 * row.crash
        ax.barh(y, rate * 9, left=60, height=2.7, color=color)
        label(61.5 + rate * 9, y, f"{rate:.2f}".replace(".", ","), 12, color, True)
    label(3, 3.6, "День 1 обозначает начало цикла. Каждая строка показывает среднее по 160 симуляциям.", 10.5, muted)
    fig.savefig(ROOT / "docs/overview.png")
    plt.close(fig)


if __name__ == "__main__":
    overview()

# Zhilin Andrew co-wrote this code with ChatGPT, which suggested ideas
# and hypotheses and implemented some of the functions.
