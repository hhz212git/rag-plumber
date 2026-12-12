"""The verified funnel figure: for each stage, the share of gold claims lost there, and the share a repair recovers."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

LOST = "#257de0"  # categorical slot 1
RECOVERED = "#f47230"  # categorical slot 2
TEXT = "#191919"
MUTED = "#666666"
GRID = "#e6e6e6"


def funnel_figure(table: pd.DataFrame, path: str | Path, title: str = "Where gold claims are lost") -> Path:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    t = table.iloc[::-1].reset_index(drop=True)  # first stage on top
    has_repair = t["share_recovered"].notna().any()
    fig, ax = plt.subplots(figsize=(8, 0.75 * len(t) + 1.6), dpi=150)
    y = range(len(t))
    h = 0.34 if has_repair else 0.55
    off = h / 2 + 0.02 if has_repair else 0
    ax.barh([i + off for i in y], t["share_lost"], height=h, color=LOST, label="Lost at this stage")
    top = t["share_lost"].max() or 0.01
    for i, r in t.iterrows():
        ax.text(
            r.share_lost + top * 0.015,
            i + off,
            f"{r.share_lost:.0%} ({r.claims_lost})",
            va="center",
            fontsize=8,
            color=TEXT,
        )
        if not has_repair:
            continue
        if pd.isna(r.share_recovered):
            note = "not repaired (upper bound)" if r.stage == "missing_from_corpus" else "not repaired"
            ax.text(top * 0.015, i - off, note, va="center", fontsize=7.5, color=MUTED)
            continue
        err = [
            [r.share_recovered - (r.recovered_lo or r.share_recovered)],
            [(r.recovered_hi or r.share_recovered) - r.share_recovered],
        ]
        ax.barh(
            i - off,
            r.share_recovered,
            height=h,
            color=RECOVERED,
            label="Recovered by repair (net, 95% CI)"
            if i == t["share_recovered"].last_valid_index()
            else None,
        )
        ax.errorbar(r.share_recovered, i - off, xerr=err, fmt="none", ecolor=TEXT, elinewidth=1, capsize=3)
        ax.text(
            (r.recovered_hi or r.share_recovered) + top * 0.015,
            i - off,
            f"{r.share_recovered:.0%} (n={int(r.repair_n_questions)} q)",
            va="center",
            fontsize=7.5,
            color=MUTED,
        )
    ax.set_yticks(
        list(y),
        [f"{n}\n{fp}" for n, fp in zip(t["name"], t["failure_point"], strict=True)],
        fontsize=8,
        color=TEXT,
    )
    ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(5, steps=[1, 2, 5, 10]))
    ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    ax.set_xlim(0, top * 1.6)
    ax.set_xlabel(
        f"Share of {table.attrs.get('n_claims', '')} reference gold claims", fontsize=8, color=MUTED
    )
    ax.tick_params(axis="x", labelsize=8, colors=MUTED)
    ax.tick_params(axis="y", length=0)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.set_title(title, loc="left", fontsize=11, color=TEXT, pad=26 if has_repair else 8)
    if has_repair:
        ax.legend(
            loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2, fontsize=8, frameon=False, borderaxespad=0.3
        )
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return path
