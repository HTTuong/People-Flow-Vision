"""Count error by crowd density: how wrong is the count when there are few or many people?

    python -m src.analysis.density --run results/finetuned_yolo26n --out docs/images
    python -m src.analysis.density --compare docs/images/density_compare.png \\
        --panel "MOT17 test" results/baseline_yolo26n_gpu results/finetuned_yolo26n_gpu \\
        --panel "Overhead test" results/overhead_baseline_yolo26n_gpu ...

Reads `per_frame.csv` of an evaluation run, groups frames by the number of people in the ground
truth (0-5, 6-15, 16+ by default) and reports, per group, the mean absolute count error and the
mean signed error (negative: too few counted). Writes `density.json` next to the run and a bar
chart.

Why it matters: the mean over all frames hides where the model fails. In a crowd people hide
each other, boxes overlap, and NMS can merge two people into one box, so the count usually
falls short exactly when counting matters most.
"""

from __future__ import annotations

import argparse
import csv
import json
import statistics
from pathlib import Path

DEFAULT_BINS = ((0, 5), (6, 15), (16, None))


def bin_label(low: int, high: int | None) -> str:
    return f"{low}+" if high is None else f"{low}-{high}"


def by_density(rows: list[dict[str, str]], bins=DEFAULT_BINS) -> list[dict]:  # noqa: ANN001
    report = []
    for low, high in bins:
        chosen = [r for r in rows if int(r["gt"]) >= low and (high is None or int(r["gt"]) <= high)]
        errors = [int(r["pred"]) - int(r["gt"]) for r in chosen]
        report.append({
            "people": bin_label(low, high),
            "frames": len(chosen),
            "mae": statistics.fmean(abs(e) for e in errors) if errors else None,
            "mean_error": statistics.fmean(errors) if errors else None,
            "mean_gt": statistics.fmean(int(r["gt"]) for r in chosen) if chosen else None,
        })  # fmt: skip
    return report


def read_rows(run: Path) -> list[dict[str, str]]:
    with open(run / "per_frame.csv", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def chart(report: list[dict], title: str, path: Path) -> Path:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    labels = [r["people"] for r in report]
    values = [r["mae"] if r["mae"] is not None else 0 for r in report]
    fig, ax = plt.subplots(figsize=(5, 3.2), dpi=120)
    bars = ax.bar(labels, values, color="#4C72B0")
    for bar, row in zip(bars, report, strict=True):
        text = "no frames" if row["mae"] is None else f"{row['mae']:.2f}\n({row['frames']} frames)"
        ax.annotate(text, (bar.get_x() + bar.get_width() / 2, bar.get_height()),
                    ha="center", va="bottom", fontsize=8)  # fmt: skip
    ax.set_xlabel("people in the frame (ground truth)")
    ax.set_ylabel("count MAE (people)")
    ax.set_title(title, fontsize=10)
    ax.margins(y=0.25)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)
    return path


# Fixed order, one colour per model wherever it appears (validated: dataviz palette, light mode).
MODEL_COLOURS = ("#257de0", "#f47230", "#00b894")


def compare_chart(panels: list[tuple[str, list[tuple[str, list[dict]]]]], path: Path) -> Path:
    """Small multiples, one panel per test set, one bar per model in each density bin.

    Panels keep their own y scale (the test sets differ in size); each bar carries its value
    and frame count, so the numbers can be read without the colours.
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, len(panels), figsize=(5.2 * len(panels), 3.8), dpi=150)
    axes = [axes] if len(panels) == 1 else list(axes)
    for ax, (title, models) in zip(axes, panels, strict=True):
        labels = [row["people"] for row in models[0][1]]
        width = 0.8 / len(models)
        for index, (name, report) in enumerate(models):
            xs = [i + (index - (len(models) - 1) / 2) * width for i in range(len(labels))]
            values = [row["mae"] or 0 for row in report]
            bars = ax.bar(xs, values, width * 0.92, label=name, color=MODEL_COLOURS[index],
                          edgecolor="white", linewidth=1)  # fmt: skip
            for bar, row in zip(bars, report, strict=True):
                text = "-" if row["mae"] is None else f"{row['mae']:.1f}"
                ax.annotate(text, (bar.get_x() + bar.get_width() / 2, bar.get_height()),
                            ha="center", va="bottom", fontsize=7, color="#333333")  # fmt: skip
        frames = [f"{label}\n({row['frames']} frames)" for label, row in
                  zip(labels, models[0][1], strict=True)]  # fmt: skip
        ax.set_xticks(range(len(labels)), frames, fontsize=8)
        ax.set_title(title, fontsize=10, loc="left")
        ax.set_ylabel("count MAE (people per frame)", fontsize=8)
        ax.tick_params(axis="y", labelsize=8, colors="#555555")
        ax.grid(axis="y", color="#e5e5e5", linewidth=0.8)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        ax.margins(y=0.15)
    axes[0].set_xlabel("people in the frame (ground truth)", fontsize=8)
    handles, names = axes[0].get_legend_handles_labels()
    fig.legend(handles, names, loc="upper center", ncol=len(names), frameon=False, fontsize=8)
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)
    return path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--run", type=Path, help="a results/<name> folder")
    parser.add_argument("--out", type=Path, default=Path("docs/images"))
    parser.add_argument("--compare", type=Path, help="write one chart comparing runs here")
    parser.add_argument("--panel", nargs="+", action="append", default=[],
                        help="a test set: its title, then its runs")  # fmt: skip
    parser.add_argument("--names", nargs="+", default=None, help="model names, in run order")
    args = parser.parse_args()
    if args.compare:
        panels = []
        for title, *runs in args.panel:
            names = args.names or [Path(r).name for r in runs]
            panels.append((title, [(n, by_density(read_rows(Path(r))))
                                   for n, r in zip(names, runs, strict=True)]))  # fmt: skip
        summary = {title: dict(models) for title, models in panels}
        numbers = Path("results/analysis") / f"{args.compare.stem}.json"
        numbers.parent.mkdir(parents=True, exist_ok=True)
        numbers.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(f"numbers: {numbers}")
        print(json.dumps(summary, indent=2))
        print(f"chart: {compare_chart(panels, args.compare)}")
        return
    if args.run is None:
        parser.error("give --run, or --compare with --panel")
    report = by_density(read_rows(args.run))
    (args.run / "density.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    image = chart(report, f"Count error by crowd density: {args.run.name}",
                  args.out / f"density_{args.run.name}.png")  # fmt: skip
    print(json.dumps(report, indent=2))
    print(f"chart: {image}")


if __name__ == "__main__":
    main()
