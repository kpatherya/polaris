"""CPU smoke test: run baseline-b end to end on synthetic frames (no model, no dataset)."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import cv2
import numpy as np

from polaris.matching.runner import run_match_cli


def _write_synthetic_dataset(root: Path) -> Path:
    rng = np.random.default_rng(0)
    base = cv2.GaussianBlur((rng.random((240, 320)) * 255).astype(np.uint8), (5, 5), 0)
    base = cv2.cvtColor(base, cv2.COLOR_GRAY2BGR)

    data: dict[str, list[dict]] = {"autumn": [], "winter": []}
    for season, offset in (("autumn", 0), ("winter", 5)):
        for i in range(3):
            path = root / f"{season}_{i:04d}.png"
            cv2.imwrite(str(path), np.roll(base, shift=3 * i + offset, axis=1))
            data[season].append(
                {
                    "frame_id": f"{season}_{i:04d}",
                    "image_path": str(path),
                    "detections": [{"label": "house", "bbox": [40, 40, 200, 200]}],
                }
            )

    detections = root / "detections.json"
    detections.write_text(json.dumps(data))
    return detections


def test_baseline_b_runs_on_synthetic_frames(tmp_path: Path) -> None:
    detections = _write_synthetic_dataset(tmp_path)
    log_file = tmp_path / "baseline_b.csv"

    code = run_match_cli(
        [
            "--strategy", "baseline-b",
            "--detections", str(detections),
            "--autumn-idx", "0",
            "--top-k", "3",
            "--log-file", str(log_file),
        ]
    )

    assert code == 0
    rows = list(csv.DictReader(log_file.open()))
    assert len(rows) == 3
    assert all(float(row["geometric_confidence"]) > 0.5 for row in rows)


def test_missing_query_image_fails_loudly(tmp_path: Path) -> None:
    detections = tmp_path / "detections.json"
    frame = {"frame_id": "f", "image_path": str(tmp_path / "missing.png"), "detections": []}
    detections.write_text(json.dumps({"autumn": [frame], "winter": [frame]}))

    code = run_match_cli(["--strategy", "baseline-b", "--detections", str(detections), "--autumn-idx", "0"])

    assert code == 1
