# POLARIS

POLARIS matches landmarks across seasons in rover imagery (for example, autumn vs winter
traversals of the same route). It detects objects with OWL-ViT, embeds them with FastVLM,
and scores candidate matches with semantic overlap, depth consistency and ORB/SIFT + RANSAC
geometric verification. It is a research prototype: there is no paper, and the experiment
plan states hypotheses, not measured results. Project page:
[kausarpatherya.com/projects/polaris](https://kausarpatherya.com/projects/polaris/index.html).

![Cross-season matching example](docs/pair_005_comparison.jpg)

## Install

Requires [uv](https://docs.astral.sh/uv/) and Python 3.10 to 3.12 (uv selects one).

```bash
make setup        # uv sync --extra dev --extra viz
make test         # 5 tests, about 15 s on CPU
uv run polaris --help
```

Verified on Linux x86_64, CPU only, Python 3.11: `make setup`, `make test` and `make lint`
pass from a fresh clone. The lockfile pulls the default PyPI torch build, which is about 6 GB
installed on Linux.

## Minimal run

`make test` includes `tests/test_baseline_b_smoke.py`, which builds six synthetic frames and
runs the geometric matcher (`baseline-b`) end to end without a model or dataset. To run the
same strategy on your own data:

```bash
uv run polaris match --strategy baseline-b \
  --detections data/detections.json \
  --autumn-idx 0 --top-k 3
```

It prints the top matches (`final`, `g` = geometric confidence, `iou`) and appends them to a
CSV. The command exits with an error if the query image in the detections file is not found.

## Reproducing results

You need three things that are not in this repository:

1. **Rover RGB and depth frames** (RealSense D435i, traversals from 2024-01-13 and
   2024-04-11). See [`docs/DATA.md`](docs/DATA.md) for the expected layout.
2. **A detections file** (`data/detections.json`). `artifacts/archive/experiments_legacy/outputs/detections.json`
   is the snapshot used for the archived results, but its `image_path` entries are absolute
   paths on the author's machine; rewrite them to point at your copy of the frames.
3. **FastVLM checkpoints** for `baseline-a` and `full-pipeline`:
   `bash scripts/get_models.sh` downloads them from Apple into `checkpoints/` (all six
   variants; the experiments use `llava-fastvithd_0.5b_stage2`).

Then:

```bash
WINTER_DEPTH=/path/to/2024-01-13/realsense_D435i/depth \
AUTUMN_DEPTH=/path/to/2024-04-11/realsense_D435i/depth \
bash experiments/run_all_experiments.sh
```

This runs the three strategies on fixed query frames (autumn 0, 305, 864, 1136, 1726;
winter 0, 309, 491, 797, 1109) and writes CSVs and visualizations to `artifacts/runs/latest/`.
Earlier outputs are in `artifacts/archive/experiments_legacy/outputs/`.

Other commands:

```bash
uv run polaris analyze-detections --image-dir /path/to/rgb --query-set recommended
uv run polaris convert-video --input-dir /path/to/rgb --output-path out.mp4 --fps 30
```

`--device` defaults to `auto` (cuda, then mps, then cpu).

Not verified in this audit: `baseline-a`, `full-pipeline` and `analyze-detections` (they need
the FastVLM checkpoints and the OWL-ViT weights from Hugging Face, which were not downloaded),
and the archived result numbers (they need the rover dataset). `baseline-b` and
`convert-video` were run on synthetic frames only.

## Repository layout

```
src/polaris/       package and CLI (matching, detection analysis, video conversion)
experiments/       entry scripts and run_all_experiments.sh
scripts/           model download, data conversion; scripts/compat/ keeps old entry points
tests/             pytest suite
llava/             FastVLM / LLaVA model code (upstream)
app/, model_export/  upstream FastVLM iOS/macOS app and export tools (not part of the Python package)
artifacts/         older analysis scripts and archived outputs
docs/              data contract, reproduce notes, legal files, figures
```

## Upstream code and licenses

This repository is a derivative of [apple/ml-fastvlm](https://github.com/apple/ml-fastvlm).
`app/`, `llava/` and `model_export/` come from that project, and `llava/` itself derives from
[LLaVA](https://github.com/haotian-liu/LLaVA). Upstream notices are in
[`docs/legal/ACKNOWLEDGEMENTS`](docs/legal/ACKNOWLEDGEMENTS).

The FastVLM model weights are not Apache-2.0. They are covered by Apple's Machine Learning
Research Model license in [`docs/legal/LICENSE_MODEL`](docs/legal/LICENSE_MODEL), which
limits use to research.

## Citation

See [`CITATION.cff`](CITATION.cff). It covers the cross-temporal matching work; cite FastVLM
and LLaVA separately for the components this builds on.

## License

Code: Apache-2.0 ([`LICENSE`](LICENSE)). Model weights: see above.
