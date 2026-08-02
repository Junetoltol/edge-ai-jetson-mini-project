#!/usr/bin/env python3
"""Small, testable helpers for the FFN Roofline calculation."""

from __future__ import annotations

import argparse
import json


DEFAULT_D = 2048
DEFAULT_F = 6144
DEFAULT_PEAK_FLOPS = 17e12
DEFAULT_BANDWIDTH_BYTES = 102.4e9


def operation_flops(batch: int, d_model: int = DEFAULT_D, d_ff: int = DEFAULT_F) -> int:
    return 2 * batch * d_model * d_ff


def ideal_bytes(
    batch: int,
    d_model: int = DEFAULT_D,
    d_ff: int = DEFAULT_F,
    bytes_per_element: int = 2,
) -> int:
    return bytes_per_element * (batch * d_model + d_model * d_ff + batch * d_ff)


def ideal_arithmetic_intensity(batch: int, d_model: int = DEFAULT_D, d_ff: int = DEFAULT_F) -> float:
    return operation_flops(batch, d_model, d_ff) / ideal_bytes(batch, d_model, d_ff)


def ridge_point(
    peak_flops: float = DEFAULT_PEAK_FLOPS,
    bandwidth_bytes: float = DEFAULT_BANDWIDTH_BYTES,
) -> float:
    return peak_flops / bandwidth_bytes


def achieved_performance_tflops(batch: int, duration_us: float) -> float:
    return operation_flops(batch) / (duration_us * 1e-6) / 1e12


def measured_arithmetic_intensity(batch: int, soc_bytes_mb: float) -> float:
    return operation_flops(batch) / (soc_bytes_mb * 1e6)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--batch", type=int, required=True)
    parser.add_argument("--duration-us", type=float)
    parser.add_argument("--soc-bytes-mb", type=float)
    args = parser.parse_args()

    result: dict[str, float | int] = {
        "batch": args.batch,
        "flops": operation_flops(args.batch),
        "ideal_bytes": ideal_bytes(args.batch),
        "ideal_ai_flop_per_byte": round(ideal_arithmetic_intensity(args.batch), 6),
        "ridge_flop_per_byte": round(ridge_point(), 6),
    }
    if args.duration_us is not None:
        result["achieved_tflop_s"] = round(achieved_performance_tflops(args.batch, args.duration_us), 6)
    if args.soc_bytes_mb is not None:
        result["measured_ai_flop_per_byte"] = round(
            measured_arithmetic_intensity(args.batch, args.soc_bytes_mb), 6
        )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()

