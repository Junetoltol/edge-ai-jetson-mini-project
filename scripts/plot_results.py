#!/usr/bin/env python3
"""공개 측정값으로 SVG 그래프를 다시 생성한다."""

from __future__ import annotations

import csv
import math
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
FIGURES = RESULTS / "figures"


def read_rows(name: str) -> list[dict[str, str]]:
    with (RESULTS / name).open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def save_svg(name: str, width: int, height: int, body: list[str]) -> None:
    svg = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="#ffffff"/>',
        '<style>text{font-family:"Apple SD Gothic Neo","Noto Sans KR",Arial,sans-serif;fill:#172B4D}.title{font-size:22px;font-weight:700}.label{font-size:12px}.value{font-size:14px;font-weight:700}.axis{stroke:#5E6C84;stroke-width:1}.grid{stroke:#DFE1E6;stroke-width:1}</style>',
        *body,
        "</svg>",
    ]
    (FIGURES / name).write_text("\n".join(svg) + "\n", encoding="utf-8")


def roofline_figure() -> None:
    rows = read_rows("main_roofline_points.csv")
    width, height = 780, 500
    left, top, plot_width, plot_height = 85, 70, 620, 345
    x_min, x_max = -1.0, 3.0
    y_min, y_max = -1.0, 1.35

    def sx(value: float) -> float:
        return left + (math.log10(value) - x_min) / (x_max - x_min) * plot_width

    def sy(value: float) -> float:
        return top + plot_height - (math.log10(value) - y_min) / (y_max - y_min) * plot_height

    body: list[str] = ['<text class="title" x="390" y="32" text-anchor="middle">실측 FFN 지점은 이론적인 ridge 아래에 머물렀다</text>']
    for exponent in range(-1, 4):
        x = left + (exponent - x_min) / (x_max - x_min) * plot_width
        body.append(f'<line class="grid" x1="{x:.1f}" y1="{top}" x2="{x:.1f}" y2="{top + plot_height}"/>')
        body.append(f'<text class="label" x="{x:.1f}" y="{top + plot_height + 22}" text-anchor="middle">10^{exponent}</text>')
    for value in [0.1, 1, 10]:
        y = sy(value)
        body.append(f'<line class="grid" x1="{left}" y1="{y:.1f}" x2="{left + plot_width}" y2="{y:.1f}"/>')
        body.append(f'<text class="label" x="{left - 10}" y="{y + 4:.1f}" text-anchor="end">{value:g}</text>')
    body.append(f'<line class="axis" x1="{left}" y1="{top + plot_height}" x2="{left + plot_width}" y2="{top + plot_height}"/>')
    body.append(f'<line class="axis" x1="{left}" y1="{top}" x2="{left}" y2="{top + plot_height}"/>')

    curve_points = []
    for index in range(240):
        log_x = x_min + (x_max - x_min) * index / 239
        intensity = 10**log_x
        performance = min(17.0, 0.1024 * intensity)
        if performance >= 10**y_min:
            curve_points.append(f"{sx(intensity):.1f},{sy(performance):.1f}")
    body.append(f'<polyline points="{" ".join(curve_points)}" fill="none" stroke="#DAA520" stroke-width="3"/>')

    ridge = 17.0 / 0.1024
    ridge_x = sx(ridge)
    body.append(f'<line x1="{ridge_x:.1f}" y1="{top}" x2="{ridge_x:.1f}" y2="{top + plot_height}" stroke="#B42318" stroke-width="2" stroke-dasharray="7 5"/>')
    body.append(f'<text class="label" x="{ridge_x + 6:.1f}" y="{top + 16}">ridge 166.016</text>')

    label_offsets = {
        "8": (8, -7, "start"),
        "64": (-9, 18, "end"),
        "128": (9, -17, "start"),
        "192": (10, 17, "start"),
        "256": (10, -10, "start"),
        "512": (10, 17, "start"),
    }
    for row in rows:
        intensity = float(row["measured_ai_flop_per_byte"])
        performance = float(row["achieved_tflop_s"])
        x, y = sx(intensity), sy(performance)
        dx, dy, anchor = label_offsets[row["batch"]]
        body.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="6" fill="#176B87"/>')
        body.append(f'<text class="label" x="{x + dx:.1f}" y="{y + dy:.1f}" text-anchor="{anchor}">B={row["batch"]}</text>')

    body.append(f'<text class="label" x="{left + plot_width / 2}" y="{height - 25}" text-anchor="middle">연산집약도 (FLOP/byte, 로그 축)</text>')
    body.append(f'<text class="label" transform="translate(24 {top + plot_height / 2}) rotate(-90)" text-anchor="middle">달성 성능 (TFLOP/s, 로그 축)</text>')
    save_svg("roofline.svg", width, height, body)


def macro_micro_figure() -> None:
    width, height = 700, 420
    left, top, plot_height = 100, 80, 260
    baseline = top + plot_height * 0.45
    scale = 12
    labels = ["전체 prefill token/s", "선택 FFN TFLOP/s"]
    values = [8.3, -11.1]
    colors = ["#176B87", "#B42318"]
    body: list[str] = ['<text class="title" x="350" y="34" text-anchor="middle">전체 prefill과 선택 커널은 반대로 움직였다</text>']
    body.append(f'<line class="axis" x1="{left}" y1="{baseline}" x2="{width - 60}" y2="{baseline}"/>')
    for index, (label, value, color) in enumerate(zip(labels, values, colors)):
        x = 190 + index * 280
        bar_height = abs(value) * scale
        y = baseline - bar_height if value > 0 else baseline
        body.append(f'<rect x="{x}" y="{y:.1f}" width="120" height="{bar_height:.1f}" fill="{color}" rx="4"/>')
        value_y = y - 10 if value > 0 else y + bar_height + 22
        body.append(f'<text class="value" x="{x + 60}" y="{value_y:.1f}" text-anchor="middle">{value:+.1f}%</text>')
        body.append(f'<text class="label" x="{x + 60}" y="{height - 35}" text-anchor="middle">{label}</text>')
    body.append(f'<text class="label" x="{left}" y="{baseline - 7}">0%</text>')
    save_svg("macro_micro_change.svg", width, height, body)


def main() -> None:
    FIGURES.mkdir(parents=True, exist_ok=True)
    roofline_figure()
    macro_micro_figure()


if __name__ == "__main__":
    main()
