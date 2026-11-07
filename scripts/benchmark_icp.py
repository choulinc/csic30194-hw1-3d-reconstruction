#!/usr/bin/env python3
"""Compare required and bonus ICP on fixed capture frames, never chosen by GT.

The default bounded prefix complements full-floor experiments. Selecting every
capture frame enables a full-capture comparison without claiming general speed.
"""
import argparse
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import platform
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import utils


def finite_or_none(value):
    value = float(value)
    return value if math.isfinite(value) else None


def ratio(numerator, denominator):
    if numerator is None or denominator is None or denominator <= 0:
        return None
    return numerator / denominator


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--capture", type=Path, default=ROOT / "eval/first_floor/first_floor")
    parser.add_argument("--frame-count", type=int, default=32)
    parser.add_argument("--voxel-size", type=float, default=0.08)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--build-cloud", action="store_true",
                        help="Accumulate both maps and save actual map/trajectory images")
    parser.add_argument("--map-voxel-size", type=float, default=0.03,
                        help="Map-only downsampling in metres when --build-cloud is enabled")
    parser.add_argument("--legacy-custom", action="store_true", help="Reproduce original point-to-point v1 instead of improved point-to-plane v2")
    parser.add_argument("--out", type=Path, default=ROOT / "artifacts/bonus_icp.json")
    args = parser.parse_args()
    if args.legacy_custom:
        utils.my_local_icp_algorithm = utils.my_local_icp_algorithm_v1
    if args.frame_count < 2:
        parser.error("frame-count must be at least two")
    if not np.isfinite(args.voxel_size) or args.voxel_size <= 0:
        parser.error("voxel-size must be finite and positive")
    if not np.isfinite(args.map_voxel_size) or args.map_voxel_size <= 0:
        parser.error("map-voxel-size must be finite and positive")
    capture = args.capture.resolve()
    capture_stems = list(utils._common_frame_paths(str(capture)))
    if len(capture_stems) < args.frame_count:
        parser.error("capture has fewer paired frames than the requested fixed prefix")
    frames = capture_stems[:args.frame_count]
    full_capture = frames == capture_stems
    print(f"Fixed prefix selected without GT: {len(frames)} / {len(capture_stems)} paired frames; "
          f"stems {frames[0]}..{frames[-1]}", flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    output = {
        "schema_version": 1,
        "benchmark_type": ("full_capture_backend_comparison" if full_capture else
                           "fixed_prefix_backend_comparison"),
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "capture_path": str(capture),
        "capture_frame_count": len(capture_stems),
        "selected_frames": frames,
        "selection_rule": "First N numerically sorted common RGB/depth stems; N fixed before any GT evaluation.",
        "voxel_size_m": args.voxel_size,
        "seed": args.seed,
        "build_cloud": args.build_cloud,
        "map_voxel_size_m": args.map_voxel_size if args.build_cloud else None,
        "complete": False,
        "execution_order": ["open3d", "my_icp"],
        "utils_sha256": hashlib.sha256(Path(utils.__file__).read_bytes()).hexdigest(),
        "python_version": platform.python_version(),
        "library_versions": {name: importlib.metadata.version(name) for name in
                             ("numpy", "open3d", "scipy", "opencv-python")},
        "omp_num_threads": os.environ.get("OMP_NUM_THREADS"),
        "runtime_scope": "Wall-clock reconstruction includes image loading, preprocessing, RANSAC, selected ICP backend and optional map accumulation. GT scoring and optional map rendering are timed separately; both backends use identical map settings.",
        "limitations": [
            ("This full-capture benchmark evaluates the provided first-floor capture only; map coverage depends on that route and is not an independent whole-building coverage guarantee."
             if full_capture else
             f"This fixed {len(frames)}-frame prefix is separate from required full-floor reconstruction and does not establish full-floor quality or coverage."),
            "Single runs execute sequentially Open3D then custom; OS cache, CPU scheduling and concurrent experiment load can affect runtime. No general backend speed or accuracy advantage is claimed.",
            "The same RANSAC seed, input frames and preprocessing are used; exact coarse transforms are checked below to verify equal initializations.",
        ],
        "runs": [],
    }
    coarse = {}
    def save():
        temporary = args.out.with_suffix(args.out.suffix + ".tmp")
        temporary.write_text(json.dumps(output, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        temporary.replace(args.out)
    for backend in output["execution_order"]:
        initializations = []
        def diagnostics(values):
            initializations.append(np.asarray(values["trans_init"], dtype=float).copy())
        print(f"Starting {backend}: voxel={args.voxel_size} m; seed={args.seed}", flush=True)
        started = time.perf_counter()
        point_cloud, predicted = utils.reconstruct(str(capture), backend, voxel_size=args.voxel_size,
            verbose=True, build_cloud=args.build_cloud, frames=frames,
            down_voxel=args.map_voxel_size if args.build_cloud else None,
            registration_seed=args.seed, diagnostics_callback=diagnostics)
        reconstruction_seconds = time.perf_counter() - started
        evaluation_started = time.perf_counter()
        image_path = (args.out.with_name(args.out.stem + "_" + backend + ".png")
                      if args.build_cloud else None)
        error = utils.visualize_and_evaluate(point_cloud, predicted, str(capture),
            frames=frames, title=f"{'Full-capture' if full_capture else 'Fixed-prefix'} bonus benchmark: {backend}",
            show=False, save_path=None if image_path is None else str(image_path))
        evaluated = len(utils._trajectory_data(predicted, str(capture), frames)[2])
        evaluation_seconds = time.perf_counter() - evaluation_started
        coarse[backend] = np.asarray(initializations, dtype=float)
        run = {
            "backend": backend,
            "mode": "full_capture_benchmark" if full_capture else "prefix_benchmark",
            "requested_frame_count": len(frames),
            "processed_frame_count": len(predicted),
            "evaluated_frame_count": evaluated,
            "processed_frames": list(predicted.frame_stems),
            "mean_l2_m": finite_or_none(error),
            "reconstruction_time_s": reconstruction_seconds,
            "evaluation_time_s": evaluation_seconds,
            "map_point_count": len(point_cloud.points),
            "reconstruction_image": None if image_path is None else str(image_path.resolve()),
            "predicted_camera_positions_image_axes_m": np.asarray(predicted).tolist(),
            "coarse_transform_count": len(initializations),
            "coarse_transform_sha256": hashlib.sha256(coarse[backend].astype("<f8").tobytes()).hexdigest(),
            "icp_parameters": ({"formulation": "point-to-plane", "max_iterations": 100,
                "correspondence_threshold_m": args.voxel_size * 1.5,
                "relative_fitness": 1e-6, "relative_rmse": 1e-6} if backend == "open3d" else
                ({"formulation": "point-to-point Kabsch v1", "nearest_neighbors": "scipy cKDTree",
                 "max_iterations": 60, "minimum_correspondences": 10,
                 "correspondence_threshold_m": args.voxel_size * 1.5,
                 "mean_inlier_error_change_tolerance_m": 1e-6} if args.legacy_custom else
                {"formulation": "custom point-to-plane least squares and SE3 v2", "nearest_neighbors": "scipy cKDTree",
                 "max_iterations": 100, "minimum_correspondences": 10,
                 "correspondence_threshold_m": args.voxel_size * 1.5,
                 "fitness_change_tolerance": 1e-6, "rmse_change_tolerance_m": 1e-6})),
        }
        output["runs"].append(run)
        save()
        print(f"Finished {backend}: Mean L2={error:.6f} m over {evaluated} frames; "
              f"reconstruction={reconstruction_seconds:.2f} s", flush=True)
    a, b = output["runs"]
    same_shape = coarse["open3d"].shape == coarse["my_icp"].shape
    maximum_difference = (float(np.max(np.abs(coarse["open3d"] - coarse["my_icp"])))
                          if same_shape and coarse["open3d"].size else None)
    output["same_ransac_initializations"] = bool(same_shape and np.allclose(
        coarse["open3d"], coarse["my_icp"], rtol=0, atol=1e-12))
    output["maximum_coarse_transform_difference"] = maximum_difference
    output["custom_over_open3d_runtime_ratio"] = ratio(b["reconstruction_time_s"], a["reconstruction_time_s"])
    output["custom_over_open3d_mean_l2_ratio"] = ratio(b["mean_l2_m"], a["mean_l2_m"])
    output["complete"] = True
    save()
    print(f"Saved {args.out}; identical RANSAC initialization check="
          f"{output['same_ransac_initializations']}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
