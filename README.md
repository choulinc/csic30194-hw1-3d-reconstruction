# CSIC30194 HW1 — 3D Scene Reconstruction

Student ID: **B123245028**.

This submission implements the RGB-D reconstruction pipeline and data-verification workflow for HW1. **`report.pdf` contains the results for both floors, the failed selection experiments, and the custom ICP comparison.** Required native point-to-plane ICP is the default backend; the Bonus solver is optional.


## Bonus ICP update: 2026-11-06

The default `my_local_icp_algorithm` now uses the independently implemented
point-to-plane least-squares solver with full SE(3) updates in
`icp_refinements.py`. It retains point-to-point v1 as
`my_local_icp_algorithm_v1` and as a fallback when target normals are absent.
The required native Open3D `local_icp_algorithm` is unchanged.

On all 191 first-floor frames at voxel size 0.08 m and seed 0, full uncached
confirmation measured Mean L2 0.235302 m for bonus v2, 0.699447 m for v1, and
0.274007 m for required native point-to-plane. These are exploratory single-seed
results. Native and revised custom point-to-point agree numerically; raising
their iteration limit from 60 to 100 did not help. The tested Huber variant
was worse and is not the default.

The academic single-column report integrates the v1 analysis, all eight controlled
conditions, and three uncached full-map confirmations in its Bonus section.
An appendix shows trajectory-error curves and the three reconstructed maps.
The original custom solver remains available as `my_local_icp_algorithm_v1`
in `utils.py`.
Raw diagnostics and captures are excluded from this submission.

To compare the new bonus against native ICP, use the existing benchmark command
below. Add `--legacy-custom` to reproduce v1 instead. The standard
`reconstruct.py --version my_icp` path uses bonus v2 when the experiment declares
`icpBackend` as `my_icp`; the default Open3D backend stays unchanged.

## Completed Results

The first-floor 191-frame baseline reached Mean L2 **0.058835 m** at voxel size 0.05 m. The original geometry-only second-floor wide baseline reached **2.746773 m**. A separate RGB-assisted refinement with acquisition-derived motion guards reduced this to **0.303180 m over all 304 frames**, retaining RANSAC and the required native point-to-plane ICP stage. Both second-floor frame-selection trials worsened the score, and finer geometry alone also failed. The report compares 12 reconstruction settings, including unsuccessful interventions.

The RGB-assisted result uses 0.05 m voxels; its matched-voxel geometry-only control measured 3.815606 m. The improvement therefore tests a combined color/initialization/motion-guard treatment, rather than voxel size alone. It uses no GT pose input, frame removal, planar projection or motion clipping. Final position error remains 0.691132 m, and no loop closure is used.

The optional planar-motion attempt stopped when neither ICP candidate satisfied its declared motion bounds, so it has no complete trajectory or final accuracy score. The original v1 full 191-frame custom-ICP comparison measured 0.699447 m for custom point-to-point ICP versus 0.274007 m for Open3D point-to-plane ICP at voxel size 0.08 m with identical RANSAC initializations. These are single-seed observations, not general performance guarantees.

The implementation is based on the course [HW1 scaffold](https://github.com/HCIS-Lab/physicalai26-hw/tree/main/hw1) at commit `dcf1909d9a083e9e2d8075d0bfd1eabe5f3a994f`. It retains the official `load.py`, `api.py`, ontology, and simulator, completes `utils.py`, and extends `reconstruct.py` with traceable measurement JSON files, parameters, and timing records.

## Spatial Coverage Evidence

The coverage audit identified a real bathroom-side gap in the 304-frame
second-floor wide capture. A new 578-frame navmesh-guided capture surveyed that
gap and two bedroom corners, recording every 0.2 m move and 6-degree turn plus
a full yaw panorama at each target. All three targets and the return goal were
reached. The original observations and the 0.303180 m result are preserved.

Using an independent official Replica navmesh and a 0.05 m grid, the fraction
of navigable floor locations with recorded depth line of sight increases from
**94.88% to 99.77%** in the 882-frame union; the bathroom-side zone increases
from **57.42% to 99.42%**. The provided first-floor capture measures 89.65%
and retains local blind areas. **These are capture-visibility measurements,
not whole-scene 3D reconstruction completeness or grading thresholds.**
The remaining 27 second-floor grid locations are explicitly retained as gaps.

Section 7 of `report.pdf` describes the independent domain, regional results,
and limits of the coverage measurement. The supplemental trajectory is
reconstructed and scored independently with the
same declared RGB-assisted treatment; `scripts/fuse_coverage_maps.py` anchors
the two complete estimated maps using their overlapping initial RGB-D clouds,
without reading GT or inventing a joint trajectory score.

```bash
.venv/bin/python api.py declare --name floor2_coverage_rgb_guard \
  --data-dir eval/_data/second_floor/B123245028_coverage --floor 2
# Edit the declaration's label and PREDICTION before measuring.
.venv/bin/python scripts/reconstruct_rgb_guarded.py \
  --experiment experiments/floor2_coverage_rgb_guard \
  --acquisition-config configs/second_floor_wide.yaml \
  --voxel-size 0.05 --seed 0 --no-vis
```

## Environment Setup

For reconstruction from an existing RGB-D capture, run these commands from the unpacked submission directory:

```bash
sudo apt-get update
sudo apt-get install -y python3-venv python3-pip libgl1 libegl1 libegl-mesa0 libopengl0 libgomp1
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements-reconstruction.txt
python tests/run_validation.py
```

Download and extract the first-floor capture using the assignment link below, or run `python3 scripts/prepare_downloads.py`. Add `--replica` if the Replica scene is also needed for new data collection. The helper validates the downloads and preserves the archive directory structure.

New scene collection also requires Habitat-Sim and Replica. To use the original course Pixi environment, clone the course repository with its submodules and copy the submitted source into `hw1/`:

```bash
git clone --recurse-submodules https://github.com/HCIS-Lab/physicalai26-hw.git
cd physicalai26-hw/hw1
# Copy the submitted files into this directory.
pixi install -e habitat
pixi run -e habitat smoke
pixi run -e habitat fetch-replica
```

Alternatively, `python3 scripts/prepare_habitat.py` creates the separate `.habitat` environment used by the automated collector. Reconstruction was tested with Open3D 0.19.0; collection used Habitat-Sim 0.3.3. In the commands below, replace `pixi run -e habitat python` with `.venv/bin/python` when using the standalone reconstruction environment.

## Implementation

- Read each capture's `intrinsics.json` and manually perform pinhole depth unprojection with NumPy, without calling Open3D projection functions.
- Apply voxel downsampling, estimate normals with radius `2v` and at most 30 neighbors, and compute FPFH with radius `5v` and at most 100 neighbors.
- Initialize registration with seeded FPFH RANSAC. The required backend is Open3D point-to-plane ICP.
- Estimate each current-to-previous frame transform and compose the transforms in order to obtain the trajectory and map in the first processed frame's coordinate system.
- Use ground truth (GT) only for evaluation and visualization. Align coordinate conventions using the first evaluated pose and a fixed axis conversion, without fitting rotation, translation, or scale to GT. Mean L2 is the average per-frame Euclidean position error.
- Display the estimated trajectory in red and GT in black. Ceiling cropping affects only the displayed map. Matplotlib figures can be saved in headless environments.
- Provide bonus v2 in `my_local_icp_algorithm` using nearest-neighbor matching, point-to-plane least squares and SE(3) updates. The original Kabsch point-to-point v1 is retained separately. Neither replaces the required native backend.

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

The baseline measures eight factors: per-frame `RawPointCount` and `VoxelizedPointYield`, plus RANSAC/ICP fitness, RMSE, and correspondence count for each adjacent frame pair. Measurements are sealed only after completeness checks pass, and the baseline run is recorded. `api.py explore` also generates interactive HTML. The exporter produces static PNG figures from the sealed measurements. No pass/fail thresholds are imposed in advance.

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

### Reproduce the reported first-floor selection tests

For the 0.08 m comparisons in Table 3, use the experiment name expected by the supplied queries:

```bash
.venv/bin/python api.py declare --name floor1_v008 \
  --data-dir eval/first_floor/first_floor --floor 1
# Record the hypothesis in the declaration before the baseline.
.venv/bin/python reconstruct.py --experiment experiments/floor1_v008 \
  --voxel-size 0.08 --seed 0 --no-vis
.venv/bin/python reconstruct.py --experiment experiments/floor1_v008 \
  --selection-query queries/floor1_v008_support_tail_v1.rq \
  --voxel-size 0.08 --seed 0 --no-vis --write \
  --run-note "Test whether removing the low-fitness/high-RMSE tail improves alignment."
.venv/bin/python reconstruct.py --experiment experiments/floor1_v008 \
  --selection-query queries/floor1_v008_raw_outlier_v2.rq \
  --voxel-size 0.08 --seed 0 --no-vis --write \
  --run-note "Retain temporal overlap; remove only the isolated raw-point minimum."
```

The expected Mean L2 values are 0.2740 m for the 191-frame baseline, 8.4783 m for the 165-frame aggressive selection, and 0.2709 m for the 190-frame conservative selection. Each command saves a separate result JSON and image; the latest selected run is written to the experiment record.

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

The recorded attempt stopped after the progress marker at frame 150/303 because neither candidate satisfied the declared bounds. It remains an unsealed, incomplete experiment; no completed planar baseline, selected control, or final Mean L2 is claimed. The candidate diagnostics and failure log are retained locally.

Declare the actual output capture with `api.py declare --name floor2_v005 --floor 2 ...`, then repeat the baseline, plots, intervention, and selected run with `--write`. Record the capture path, route, and frame count. Use a separate experiment to test a voxel size of `0.03` or `0.08 m`. A `my_icp` comparison must also record its backend in the declaration.

### Additional RGB-assisted refinement

For the existing wide capture, `scripts/reconstruct_rgb_guarded.py` retains the base FPFH RANSAC and native point-to-plane ICP, then adds Open3D colored ICP from the native output and identity. The geometric weight is 0.968, with at most 100 iterations. Supported color candidates within 0.35 m translation and 20 degrees full rotation are preferred, ranked by fitness and then RMSE. Native ICP is a fallback only when color candidates fail these checks. All-invalid candidates stop the run. Bounds come from the 0.2 m move and paired 6-degree turn acquisition settings, without reading GT.

Declare a fresh experiment and record this treatment in its label and PREDICTION before measurement:

```bash
.venv/bin/python api.py declare --name floor2_rgb_new \
  --data-dir eval/_data/second_floor/B123245028_wide --floor 2
# Edit experiments/floor2_rgb_new/floor2_rgb_new.ttl before assessing.
.venv/bin/python scripts/reconstruct_rgb_guarded.py \
  --experiment experiments/floor2_rgb_new \
  --voxel-size 0.05 --seed 0 --no-vis
```

This is an additional treatment; the required six-DoF implementation in `utils.py` is unchanged. It requires complete consecutive captures and validates acquisition configuration. The measured `floor2_wide_rgb_guard` run records candidate transformations and additional source hashes locally. Lighting changes or unrelated acquisition settings may invalidate its assumptions. See the [Open3D colored registration documentation](https://www.open3d.org/docs/0.19.0/tutorial/pipelines/colored_pointcloud_registration.html).

## Bonus Benchmarks

The benchmark uses the same frames, voxel size, seed, map settings and RANSAC initializations for both backends. By default it compares native point-to-plane ICP with the improved custom point-to-plane solver. Add `--legacy-custom` to compare the original Kabsch point-to-point implementation instead.

```bash
.venv/bin/python scripts/benchmark_icp.py \
  --capture eval/first_floor/first_floor --frame-count 191 \
  --voxel-size 0.08 --seed 0 --build-cloud \
  --out artifacts/bonus_icp_v2_comparison.json
```

To repeat all eight controlled conditions and the three full reconstruction checks:

```bash
.venv/bin/python scripts/icp_improvement_lab.py prepare
.venv/bin/python scripts/icp_improvement_lab.py run
.venv/bin/python scripts/confirm_icp_improvement.py
.venv/bin/python scripts/summarize_icp_improvements.py
```

These commands save results under `artifacts/`. The experiment scripts refuse to overwrite completed trials. Each ordinary reconstruction also saves a measured result JSON and image in its experiment workspace.

## Submission Contents

`B123245028_hw1.zip` includes the reconstruction and data-verification source, simulator package, configurations, selection queries, tests, dependencies, this README, and the finished English `report.pdf`.

The required `load.py`, `reconstruct.py`, `utils.py`, `api.py`, `ontology/hw1.ttl`, `report.pdf`, and `README.md` are at the ZIP root. Captures, Replica assets, experiment Turtle files, generated diagnostics and caches are excluded. Report-generation scripts, LaTeX source, report configuration and the separate `docs/` directory are omitted. Duplicate implementation backups, the ZIP-building script and the simulator subpackage's standalone workspace configuration are also excluded.

## Validation Scope

```bash
.venv/bin/python tests/run_validation.py
# In the full environment:
pixi run -e habitat python -m unittest discover -s tests -p 'test_*.py'
```

Final candidate validation passed **40/40 checks with 0 skips**. Contract tests cover manual geometry, coordinate conventions, pose composition, callbacks, data proportions, frame indexing, empty frames, custom ICP, and the separate planar wrapper. Some use Open3D/OpenCV test doubles. Additional checks exercise real Open3D unprojection, FPFH, point-to-plane ICP, RGB-refinement motion recovery and unsupported-pair rejection, plus real RDFLib sealing, SPARQL, run round-trips, and plot export. Coverage checks independently verify an analytic floor domain, depth occlusion and tolerance, binary reference parsing, and replay of estimated pose chains without a GT file. These synthetic fixtures do not establish reconstruction quality on apartment_0; quality is evaluated separately using the measured runs in the report.
