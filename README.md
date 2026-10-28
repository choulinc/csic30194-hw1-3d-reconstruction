# CSIC30194 HW1 — 3D Scene Reconstruction

Student ID: **B123245028**.

This repository contains the required reconstruction functions, a custom ICP implementation, a workflow for real RGB-D experiments, data validation, an English report, and submission packaging tools. **See `report.pdf` for measured results, comparisons of successful and unsuccessful interventions, and reconstruction figures for both floors.** The report generator preserves all run history and marks reports as drafts when required evidence is missing. In that case, the packager only permits a `DRAFT` filename.

The implementation is based on the course [HW1 scaffold](https://github.com/HCIS-Lab/physicalai26-hw/tree/main/hw1) at commit `dcf1909d9a083e9e2d8075d0bfd1eabe5f3a994f`. It retains the official `load.py`, `api.py`, ontology, and simulator, completes `utils.py`, and extends `reconstruct.py` with traceable measurement JSON files, parameters, and timing records.

## Environment Setup

If the agent sandbox cannot access the network, run the following in a regular Ubuntu terminal that shares this working directory:

```bash
sudo apt-get update
sudo apt-get install -y --no-install-recommends libgl1
python3 /home/ubuntu/hw1_3d_reconstruction/scripts/prepare_downloads.py --replica
```

`libgl1` provides `libGL.so.1`, which both OpenCV and Open3D require. The script checks system libraries, creates the project `.venv`, installs reconstruction dependencies, and downloads and validates the first-floor data and Replica scene while preserving the archive directory structure. It does not change system DNS or routing or overwrite existing data. After setup, the agent can use `.venv/bin/python` to run the first-floor experiments. Set up the Habitat environment and second-floor capture using the course workflow below.

Full data acquisition requires Linux, Habitat-Sim, and a Replica scene. Clone the original course repository and copy this package into its `hw1/` directory to preserve the Habitat-Lab submodule used by Pixi:

```bash
git clone --recurse-submodules https://github.com/HCIS-Lab/physicalai26-hw.git
cd physicalai26-hw/hw1
# Copy this package into the hw1 directory, then run:
pixi install -e habitat
pixi run -e habitat smoke
pixi run -e habitat fetch-replica
```

Habitat is not required when reconstructing an existing RGB-D capture:

```bash
# Ubuntu graphics libraries required by OpenCV/Open3D/Habitat:
sudo apt-get update
sudo apt-get install -y --no-install-recommends libgl1 libegl1 libegl-mesa0 libopengl0
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-reconstruction.txt
```

The commands below use the course Pixi environment. With the standalone environment, replace `pixi run -e habitat python` with `.venv/bin/python`. You can also run `python3 scripts/prepare_downloads.py` from a terminal with network access to create the reconstruction environment and download the assignment data. The recorded registration runs used Open3D 0.19.0 in `.venv`; data acquisition used Habitat-Sim 0.3.3 in a separate `.habitat` environment. Environments, datasets, and `.deps` are excluded from the submission ZIP.

## Implementation

- Read each capture's `intrinsics.json` and manually perform pinhole depth unprojection with NumPy, without calling Open3D projection functions.
- Apply voxel downsampling, estimate normals with radius `2v` and at most 30 neighbors, and compute FPFH with radius `5v` and at most 100 neighbors.
- Initialize registration with seeded FPFH RANSAC. The required backend is Open3D point-to-plane ICP.
- Estimate each current-to-previous frame transform and compose the transforms in order to obtain the trajectory and map in the first processed frame's coordinate system.
- Use ground truth (GT) only for evaluation and visualization. Align coordinate conventions using the first evaluated pose and a fixed axis conversion, without fitting rotation, translation, or scale to GT. Mean L2 is the average per-frame Euclidean position error.
- Display the estimated trajectory in red and GT in black. Ceiling cropping affects only the displayed map. Matplotlib figures can be saved in headless environments.
- Provide an additional `my_local_icp_algorithm` with nearest-neighbor matching, a distance threshold, Kabsch SVD with reflection correction, iterative updates, and convergence checks. It does not replace the required backend.

The default registration voxel size is `0.05 m`, and the RANSAC/ICP correspondence gate is `1.5v`. ICP runs for at most 100 iterations. `--map-voxel-size 0.03` only reduces the number of output map points; it does not change the estimated trajectory. Each run JSON records the exact parameters and source-code hashes.

## First Floor: Baseline, Inspection, and Intervention

Download `first_floor.zip` (90,853,792 bytes) from the [assignment data link](https://drive.google.com/file/d/17dnyifA0LOi6CXWGOYgl3db1WSuOOHbl/view?usp=sharing) and extract it while preserving its directory structure. The capture directory must directly contain `rgb/`, `depth/`, `intrinsics.json`, and `GT_pose.npy`. If the archive has an extra enclosing directory, point `--data-dir` to the inner capture directory.

The first-floor capture used here is located at `eval/first_floor/first_floor` and contains **191 frames**, numbered **1–191**. This differs from the 152 frames shown in the assignment reference figure; the evaluation uses the actual downloaded capture.

```bash
pixi run -e habitat python api.py declare \
  --name floor1_v005 --data-dir eval/first_floor/first_floor --floor 1
```

**Before reconstruction**, edit the label and `PREDICTION` comment in `experiments/floor1_v005/floor1_v005.ttl` to record your hypothesis, then run:

```bash
pixi run -e habitat python reconstruct.py \
  --experiment experiments/floor1_v005 --voxel-size 0.05 --seed 0 --no-vis
pixi run -e habitat python api.py explore experiments/floor1_v005
pixi run -e habitat python scripts/export_verification_plots.py \
  experiments/floor1_v005
```

The baseline measures eight factors: per-frame `RawPointCount` and `VoxelizedPointYield`, plus RANSAC/ICP fitness, RMSE, and correspondence count for each adjacent frame pair. Measurements are sealed only after completeness checks pass, and the baseline run is recorded. `api.py explore` also generates interactive HTML. The exporter and report generator can produce static PNG figures from the sealed measurements. No pass/fail thresholds are imposed in advance.

Inspect the plots and reconstruction failures before generating a query from the observed value ranges. The values `500` and `0.10` below only illustrate the command format. **Choose thresholds from actual evidence; these example values are not validated optima.**

```bash
pixi run -e habitat python scripts/create_selection_query.py \
  --experiment-name floor1_v005 \
  --first-frame 1 --min-yield 500 --min-fitness 0.10 \
  --reason "Replace with the observed baseline factor pattern and hypothesis" \
  --out experiments/floor1_v005/queries/support_v1.rq
pixi run -e habitat python api.py query experiments/floor1_v005 \
  --query-file experiments/floor1_v005/queries/support_v1.rq
pixi run -e habitat python reconstruct.py \
  --experiment experiments/floor1_v005 \
  --selection-query experiments/floor1_v005/queries/support_v1.rq \
  --no-vis --write --run-note "Replace with the evidence-backed intervention reason"
```

Set `--first-frame` to the earliest numeric filename in the actual capture. Retaining this frame preserves a common reference. Removing frames creates larger motions across gaps and requires new registration; the original adjacent-pair measurements remain unchanged. **Reruns after sealing do not write results by default; add `--write` for the selected run.** Create a new experiment when changing the voxel size, backend, or other processing choices. Do not modify a sealed declaration or use GT values to select frames.

## Second Floor: Capture Data and Repeat the Workflow

```bash
pixi run -e habitat python load.py \
  --config configs/second_floor.yaml \
  --output-root eval/_data/second_floor/B123245028
```

Use `w/s` to move forward/backward, `a/d` to turn, `c` or Space to capture, and `q` or Esc to exit. Take short steps to maintain frame overlap, cover the main rooms, corridors, and corners, and record the route. Avoid reconstructing only a small area. Preserve the original uncertainty settings unless a separate comparison experiment explicitly declares a change.

This project also uses `scripts/collect_second_floor.py` to create its own second-floor navigation route, without replaying an external GT trajectory. It uses the scene navmesh to identify the upper-floor elevation, selects spatially distributed waypoints, and uses Habitat's follower with the configured 0.2 m movement and 6° turning actions. It retains the course `Engine`, `ZoneScheduler`, depth noise, and spatial uncertainty handling. Sensor poses are stored only as GT for subsequent evaluation. `capture_route.json` records the route, actual frame count, zone visit counts, and unreached waypoints; the report describes coverage limitations.

```bash
# Install a standalone headless Habitat-Sim environment from a network-enabled terminal:
python3 scripts/prepare_habitat.py
.habitat/bin/python scripts/collect_second_floor.py \
  --config configs/second_floor.yaml \
  --output eval/_data/second_floor/B123245028_auto \
  --seed 28 --max-frames 320 --software-rendering
```

Omit `--software-rendering` when GPU/EGL rendering is available. The script refuses to overwrite an existing capture; use a new output path to collect another one. Automated captures are actual simulation observations, rather than reconstruction results synthesized from point clouds or GT.

To investigate geometric degeneracy near walls in the original capture, an additional wide-angle capture changes HFOV from 90° to 120° and waypoint stand-off from 0.35 m to 0.9 m. Noise models, spatial zones, camera extrinsics, and action magnitudes retain their original settings:

```bash
.habitat/bin/python scripts/collect_second_floor.py \
  --config configs/second_floor_wide.yaml \
  --output eval/_data/second_floor/B123245028_wide \
  --seed 28 --max-frames 400 --goal-radius 0.9 --software-rendering
```

The original and wide-angle captures follow different actual routes and have different zone exposure, so their differences cannot be attributed solely to HFOV. Each capture has its own experiment, baseline, and selection. All attempts are retained in the comparison table.

`scripts/reconstruct_planar.py` is a **separate experimental treatment** that leaves the default six-DoF method in `utils.py` unchanged. It retains FPFH/RANSAC and native point-to-plane ICP, tests coarse and identity initializations, then projects motion to yaw-only rotation with zero vertical displacement and recomputes fitness/RMSE. The per-pair physical bounds of 0.35 m and 20° come from the level camera, flat upper floor, and capture action settings, without consulting GT. Only complete, continuous captures are accepted. The script stops explicitly if there is a frame gap, invalid calibration, or both candidates violate the bounds. This prior does not apply to arbitrary six-DoF camera motion.

```bash
# Declare a new experiment first and document the planar prior and bounds before sealing.
.venv/bin/python scripts/reconstruct_planar.py \
  --experiment experiments/floor2_wide_planar \
  --acquisition-config configs/second_floor_wide.yaml \
  --voxel-size 0.08 --seed 0 --no-vis
```

The selected run here uses a retain-all-frames query as a control to check reproducibility under the same treatment. Its results cannot be described as improvements from frame selection. The chosen candidates and measured metrics before and after projection are saved separately in diagnostic files for local inspection.

Declare the actual output capture with `api.py declare --name floor2_v005 --floor 2 ...`, then repeat the baseline, plots, intervention, and selected run with `--write`. Record the capture path, route, and frame count. Use a separate experiment to test a voxel size of `0.03` or `0.08 m`. A `my_icp` comparison must also record its backend in the declaration. See the [official workflow documentation](docs/e2e-workflow.md).

## Report and Submission

Each run produces `experiments/<name>/results_<mode>_<timestamp>.json` and corresponding figures. The JSON records measured Mean L2, frame count, runtime, parameters, and source and query hashes. By default, the report generator reads these files and includes actual figures and timelines for all eight factors. If real results are unavailable, it explicitly produces a draft rather than inserting invented measurements.

After completing the experiments, create `analysis.json` with the following fields and write the analysis from the observed evidence:

```json
{
  "observed_findings": [],
  "limitations": [],
  "phase2_capture": {"path": "", "route": "", "frame_count": 0},
  "implementation_checks": []
}
```

Use `observed_findings` to explain intervention choices, before/after differences, failure cases, and comparisons between the two floors. Fill `phase2_capture` with the actual capture records. Select runs explicitly with multiple `--run PATH` options or `--runs 'GLOB'`. Discuss the retained fraction, spatial coverage, and registration risks across frame gaps.

`run_labels` maps run JSON filenames to short table labels. `figure_runs` selects run JSON filenames for displayed figures; all loaded attempts remain in the results table. `verification_experiments` selects experiments whose factor plots should appear in the report. The report prefers the full 191-frame ICP comparison in `artifacts/bonus_icp_full.json`. The earlier 32-frame prefix in `artifacts/bonus_icp.json` is retained only as a local exploration record. The comparison uses the same input, voxel size, seed, map settings, and identical RANSAC initializations for Open3D point-to-plane ICP and custom Kabsch point-to-point ICP. To repeat the full comparison, run:

```bash
.venv/bin/python scripts/benchmark_icp.py \
  --capture eval/first_floor/first_floor --frame-count 191 \
  --voxel-size 0.08 --seed 0 --build-cloud \
  --out artifacts/bonus_icp_full.json
```

```bash
pixi run -e habitat python scripts/build_report.py \
  --student-id B123245028 --analysis analysis.json
pixi run -e habitat python scripts/package_submission.py --student-id B123245028
```

When completeness requirements are not yet met, use `--draft` to produce `B123245028_hw1_DRAFT.zip`. The final submission filename is `B123245028_hw1.zip`. The packager keeps the required source, configuration, documentation, and report, placing `load.py`, `reconstruct.py`, `utils.py`, `api.py`, `ontology/hw1.ttl`, `report.pdf`, and `README.md` directly at the ZIP root. It excludes captures, Replica, experiment Turtle files, diagnostic outputs, `.deps`, and caches.

## Validation Scope

```bash
.venv/bin/python tests/run_validation.py
# In the full environment:
pixi run -e habitat python -m unittest discover -s tests -p 'test_*.py'
```

The recorded full-environment validation passed **24/24 checks with 0 skips**. Contract tests cover manual geometry, coordinate conventions, pose composition, callbacks, data proportions, frame indexing, empty frames, and custom ICP. Some use Open3D/OpenCV test doubles. Additional checks exercise real Open3D unprojection, FPFH, and point-to-plane ICP, plus real RDFLib sealing, SPARQL, run round-trips, and plot export. These synthetic fixtures do not establish reconstruction quality on apartment_0; quality is evaluated separately using the measured runs in the report.
