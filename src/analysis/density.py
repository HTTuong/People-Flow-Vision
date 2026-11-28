"""Count error by crowd density: how wrong is the count when there are few or many people?

    python -m src.analysis.density --run results/finetuned_yolo26n --out docs/images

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


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--run", type=Path, required=True, help="a results/<name> folder")
    parser.add_argument("--out", type=Path, default=Path("docs/images"))
    args = parser.parse_args()
    report = by_density(read_rows(args.run))
    (args.run / "density.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    image = chart(report, f"Count error by crowd density: {args.run.name}",
                  args.out / f"density_{args.run.name}.png")  # fmt: skip
    print(json.dumps(report, indent=2))
    print(f"chart: {image}")


if __name__ == "__main__":
    main()
