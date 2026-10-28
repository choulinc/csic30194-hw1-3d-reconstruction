"""Thin CLI over utils.py (reconstruct.py).

    Full module guide migrated to docs/reconstruct.md — baseline +
    selected runs, query-driven selection, write-back, and CLI flags.
"""
import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
import sys
import argparse
import shutil
import json
import math
import time
import hashlib
from datetime import datetime, timezone

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import api                                              # noqa: E402
import utils                                            # noqa: E402


def _segments_from_frames(frames):
    """Sorted frame indices -> maximal contiguous segments, including singletons."""
    segments = []
    for frame in sorted(set(int(value) for value in frames)):
        if segments and frame == segments[-1][-1] + 1:
            segments[-1].append(frame)
        else:
            segments.append([frame])
    return segments


def _plan_query_selected(exp, query_path):
    """SPARQL file -> (frames, segments) to reconstruct.

    Runs the query against the experiment graph via
    api.frames_from_sparql_query and records maximal contiguous segments.
    The flattened subset is registered across segment boundaries too; a
    removed interval therefore creates a larger registration jump.
    Returns (None, []) when the selection is empty (nothing to run).
    """
    try:
        selected = api.frames_from_sparql_query(exp, query_path)
    except OSError as exc:
        raise ValueError(f"cannot read query {query_path!r}: {exc}") from None
    segments = _segments_from_frames(selected)
    if not segments:
        print("[reconstruct] SPARQL selection is EMPTY: no selected run.")
        return None, []
    frames = [frame for segment in segments for frame in segment]
    spans = ", ".join(f"{segment[0]}..{segment[-1]}({len(segment)})"
                      for segment in segments[:8])
    if len(segments) > 8:
        spans += f", … +{len(segments) - 8} more"
    print(f"[reconstruct] SPARQL selection: {len(segments)} segment(s), "
          f"{len(frames)} frames [{spans}]")
    return frames, segments



def _segment_metadata(segments):
    """Statusless evidence for the temporal discontinuities in a selected run."""
    if not segments:
        return {"spliceCount": 0, "maxGapLength": 0}
    gaps = [max(0, int(right[0]) - int(left[-1]) - 1)
            for left, right in zip(segments, segments[1:])]
    return {"spliceCount": max(0, len(segments) - 1),
            "maxGapLength": max(gaps, default=0)}


def _sha256_file(path):
    if path is None or not os.path.isfile(path):
        return None
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _save_run_summary(args, exp, mode, data_root, frames, predicted, l2,
                      png_path, pcd, backend, timings, written_to_turtle):
    """Save measured report inputs outside the sealed experiment section."""
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
    workspace = api._workspace_for_experiment_file(args.experiment)
    stem = f"results_{mode}_{stamp}"
    screenshot = None
    if png_path and os.path.isfile(png_path):
        screenshot = os.path.join(workspace, stem + ".png")
        shutil.copyfile(png_path, screenshot)
    batch_name = exp["batch_name"]
    actual_frames = getattr(predicted, "frame_stems", None)
    if actual_frames is None:
        actual_frames = getattr(predicted, "processed_frames", None)
    capture_frames = [int(s) for s, _, _ in api._pair_frames(data_root)]
    requested = capture_frames if frames is None else list(frames)
    trajectory_data = getattr(utils, "_trajectory_data", None)
    evaluated_count = (len(trajectory_data(predicted, data_root, frames)[2])
                       if callable(trajectory_data) else None)
    summary = {
        "schema_version": 1,
        "created_utc": stamp,
        "experiment": os.path.abspath(args.experiment),
        "experiment_name": exp["exp_name"],
        "floor": api._floor_from_batch_name(batch_name),
        "mode": mode,
        "backend": backend,
        "capture_path": os.path.abspath(data_root),
        "capture_frame_count": len(capture_frames),
        "requested_frame_count": len(requested),
        "processed_frame_count": len(predicted),
        "evaluated_frame_count": evaluated_count,
        "selected_frames": None if frames is None else [int(x) for x in frames],
        "processed_frames": None if actual_frames is None else [int(x) for x in actual_frames],
        "mean_l2_m": float(l2) if math.isfinite(float(l2)) else None,
        "voxel_size_m": args.voxel_size,
        "map_voxel_size_m": getattr(args, "map_voxel_size", None),
        "seed": args.seed,
        "registration_parameters": {
            "normal_radius_multiplier": 2.0,
            "normal_max_nn": 30,
            "fpfh_radius_multiplier": 5.0,
            "fpfh_max_nn": 100,
            "correspondence_threshold_multiplier": 1.5,
            "ransac_max_iterations": 100000,
            "ransac_confidence": 0.999,
            "ransac_sample_size": 3,
            "mutual_feature_filter": True,
            "open3d_icp_max_iterations": 100,
        },
        "reconstruction_image": screenshot,
        "query_path": None if args.selection_query is None else os.path.abspath(args.selection_query),
        "query_sha256": _sha256_file(args.selection_query),
        "intervention_note": args.run_note,
        "written_to_turtle": bool(written_to_turtle),
        "visualization_enabled": not args.no_vis,
        "timing_note": "Wall-clock seconds; total includes processing, rendering and experiment I/O. Use --no-vis for comparable runs.",
        "map_point_count": len(pcd.points),
        "utils_sha256": _sha256_file(utils.__file__),
        "experiment_sha256": _sha256_file(args.experiment),
        **timings,
    }
    output = os.path.join(workspace, stem + ".json")
    with open(output + ".tmp", "w", encoding="utf-8") as stream:
        json.dump(summary, stream, indent=2, allow_nan=False)
        stream.write("\n")
    os.replace(output + ".tmp", output)
    print(f"[reconstruct] measured run summary -> {output}")
    return output


def main():
    """Workflow: declare -> reconstruct (measures + seals) -> select -> reconstruct -> show.

    1. ``api.py declare`` scaffolds the experiment (factor selection).
    2. First-pass ``reconstruct.py --experiment DECL.ttl`` measures the raw data
       inline and seals the machine section.
    3. Here, frame selection is one of two modes:
       fullbatch (frames=None, the whole batch) or a SPARQL file
       (``--selection-query``) whose ?frame/?frameIndex bindings become the
       frame list fed to ``utils.reconstruct``.
    4. One reconstruction run, one Mean L2 number, one Open3D window.
    """
    total_started = time.perf_counter()
    parser = argparse.ArgumentParser(
        description="Reconstruct a capture (fullbatch or SPARQL-selected frames), "
                    "print Mean L2, show the cloud + trajectories.")
    # dest default is None ON PURPOSE: it is the only way to tell "caller asked for
    # open3d" from "caller said nothing", and the icpBackend rule below needs that.
    parser.add_argument('-v', '--version', choices=('open3d', 'my_icp'), default=None,
                        help='open3d or my_icp (default: the experiment\'s icpBackend '
                             'setting, else open3d). Passing this AND an experiment '
                             'that records a different backend is an error.')
    parser.add_argument('--voxel-size', type=float, default=0.05,
                        help='registration voxel size in metres (default: 0.05)')
    parser.add_argument('--map-voxel-size', type=float, default=0.03,
                        help='map-only downsampling size in metres; trajectory registration is unaffected (default: 0.03)')
    parser.add_argument('--seed', type=int, default=0,
                        help='Open3D RANSAC seed (default: 0)')
    parser.add_argument('--no-vis', action='store_true',
                        help='skip the Open3D window (print metrics only)')
    parser.add_argument('--experiment', type=str, required=True,
                        help='experiment Turtle (or its workspace directory); an '
                             'UNSEALED declaration triggers the measuring first pass, '
                             'which consumes the declared hw1:batchFile. The run value '
                             'is written back below the machine marker.')
    parser.add_argument('--selection-query', metavar='QUERY.rq', default=None,
                        help='SPARQL SELECT over --experiment binding ?frame (frame IRI) '
                             'or ?frameIndex (integer). The bindings become the frame '
                             'list; results are cut into contiguous segments.')
    parser.add_argument('--run-note', default="",
                        help='evidence-based rationale recorded in the measured JSON report input')
    parser.add_argument('--override-experiment', '--write', dest='override_experiment',
                        action='store_true', default=False,
                        help='write run results to the experiment file (default: no-write / dry run)')
    parser.add_argument('--no-write', action='store_true', default=False,
                        help='explicit dry run (default behavior): print the results but write nothing into the '
                             'experiment file')
    args = parser.parse_args()

    args.experiment = api.resolve_experiment_path(args.experiment)
    if args.selection_query and not os.path.isfile(args.selection_query):
        candidate = os.path.join(api._workspace_for_experiment_file(args.experiment),
                                 "queries", args.selection_query)
        if os.path.isfile(candidate):
            args.selection_query = candidate

    if not math.isfinite(args.voxel_size) or args.voxel_size <= 0:
        parser.error("--voxel-size must be finite and positive")
    if not math.isfinite(args.map_voxel_size) or args.map_voxel_size <= 0:
        parser.error("--map-voxel-size must be finite and positive")
    if args.seed < 0:
        parser.error("--seed must be non-negative")
    version = args.version

    exp = None
    if not api.is_assessed(args.experiment):
        # Unsealed declaration: first-pass measuring baseline run
        if args.selection_query is not None:
            parser.error("an unsealed declaration is measured by a full-batch baseline run; selection runs come after sealing")
        if args.no_write:
            parser.error("the measuring run writes the machine section; drop --no-write")

        decl = api.read_declaration(args.experiment)
        # No --data_root: the measuring run consumes the declared hw1:batchFile.
        data_root = decl["batch_path"]

        set_backend = decl["required"].get("icpBackend")
        if set_backend is not None:
            set_backend = str(set_backend)
            if version is None:
                version = set_backend
                print(f"[reconstruct] icpBackend from declaration: {version}")
            elif version != set_backend:
                parser.error(
                    f"--version {version!r} disagrees with the icpBackend setting "
                    f"{set_backend!r} recorded in {args.experiment}. That setting is "
                    f"part of the treatment this experiment declares; write a new "
                    f"declaration for the other backend instead of overriding it.")
        if version is None:
            version = "open3d"

        frames = api._pair_frames(data_root)
        pipe_cb, pipe_frame_recs, pipe_pair_recs = api.make_pipeline_measurement_callback(
            api.load_quality_factors())

        build_cloud = True
        print("[reconstruct] === baseline measuring run ===")
        reconstruction_started = time.perf_counter()
        pcd, pred_cam_pos = utils.reconstruct(
            data_root, version, frames=[int(stem) for stem, _, _ in frames],
            build_cloud=build_cloud, voxel_size=args.voxel_size,
            down_voxel=args.map_voxel_size,
            registration_seed=args.seed, pipeline_callback=pipe_cb)
        reconstruction_seconds = time.perf_counter() - reconstruction_started

        # Require one set of frame factors per consumed frame and one set of
        # pair factors per adjacent consumed frame. An incomplete pipeline run
        # must never be sealed as if it had complete evidence.
        frame_stems = [int(stem) for stem, _, _ in frames]
        missing_keys = []
        for stem in frame_stems:
            for factor in ("RawPointCount", "VoxelizedPointYield"):
                if (factor, stem) not in pipe_frame_recs:
                    missing_keys.append(f"frame {stem} factor {factor}")
        for previous, current in zip(frame_stems, frame_stems[1:]):
            for factor in ("CoarseRANSACFitness", "CoarseRANSACRMSE",
                           "CoarseRANSACCorrespondences", "ICPInlierFitness",
                           "ICPInlierRMSE", "ICPInlierCorrespondences"):
                if (factor, previous, current) not in pipe_pair_recs:
                    missing_keys.append(
                        f"pair ({previous}, {current}) factor {factor}")
        if missing_keys:
            sample = ", ".join(missing_keys[:5])
            raise RuntimeError(
                f"measuring run failed to record all pipeline factors "
                f"({len(missing_keys)} missing); first missing: {sample}")

        exp_dir = api._workspace_for_experiment_file(args.experiment)
        png_path = os.path.join(exp_dir, "reconstruction.png")
        evaluation_started = time.perf_counter()
        l2 = utils.visualize_and_evaluate(
            pcd, pred_cam_pos, data_root, frames=frame_stems,
            title=f'{os.path.basename(os.path.normpath(data_root))} ({version}, baseline)',
            show=not args.no_vis,
            save_path=png_path)
        evaluation_seconds = time.perf_counter() - evaluation_started
        if not os.path.isfile(png_path):
            utils.save_reconstruction_image(
                pcd, pred_cam_pos, data_root, png_path,
                frames=frame_stems,
                title=f'{os.path.basename(os.path.normpath(data_root))} ({version}, baseline)')
        if os.path.isfile(png_path):
            baseline_png = os.path.join(exp_dir, "reconstruction_baseline.png")
            if not os.path.isfile(baseline_png):
                shutil.copyfile(png_path, baseline_png)
            print(f"[reconstruct] saved reconstruction image -> {png_path}")

        api.seal_experiment(
            args.experiment, decl, frames,
            pipeline_frame_records=pipe_frame_recs,
            pipeline_pair_records=pipe_pair_recs)
        frame_count = len(pred_cam_pos)
        api.write_run(
            args.experiment, "baseline", {"mapMeanL2": l2},
            frame_count=frame_count)
        print(f"[reconstruct] wrote baseline run: Mean L2 Distance = {l2!r} "
              f"(stored as hw1:mapMeanL2 at file precision), "
              f"runFrameCount = {frame_count} -> {args.experiment}")
        _save_run_summary(
            args, decl, "baseline", data_root, frame_stems, pred_cam_pos, l2,
            png_path, pcd, version,
            {"reconstruction_time_s": reconstruction_seconds,
             "evaluation_time_s": evaluation_seconds,
             "total_execution_time_s": time.perf_counter() - total_started}, True)
        return

    # Sealed run: consume the sealed hw1:batchPath (no --data_root to mismatch).
    exp = api.read_experiment(args.experiment)
    if not exp["complete"]:
        details = "; ".join(exp["completion"]["errors"][:5])
        parser.error("sealed experiment has incomplete pipeline evidence: " + details)
    data_root = exp["batch_path"]
    if not data_root:
        parser.error(f"{args.experiment}: sealed batch carries no hw1:batchPath; re-seal from its declaration")
    print(f"[reconstruct] {args.experiment}: experiment {exp['exp_name']} on batch "
          f"{exp['batch_name']!r}, {len(exp['frame_indices'])} frames, "
          f"{sum(exp['factor_counts'].values())} factor occurrences")

    # The RECORDED icpBackend setting is authoritative.
    set_backend = exp["settings"].get("icpBackend")
    if set_backend is not None:
        set_backend = str(set_backend)
        if version is None:
            version = set_backend
            print(f"[reconstruct] icpBackend from experiment: {version}")
        elif version != set_backend:
            parser.error(
                f"--version {version!r} disagrees with the icpBackend setting "
                f"{set_backend!r} recorded in {args.experiment}. That setting is "
                f"part of the treatment this experiment declares; write a new "
                f"declaration for the other backend instead of overriding it.")
    if version is None:
        version = 'open3d'

    # Selection: fullbatch (whole batch) or SPARQL (frame list from query).
    if args.selection_query is not None:
        frames, segments = _plan_query_selected(exp, args.selection_query)
        if frames is None:
            return  # empty selection: nothing to reconstruct, nothing written
        mode = "selected"
    else:
        frames, segments = None, []
        mode = "baseline"

    # The map is only ever looked at by the visualiser; skipping it halves peak
    # memory and utils.reconstruct guarantees the trajectory is identical either way.
    build_cloud = True

    print(f"[reconstruct] === {mode} run ===")
    reconstruction_started = time.perf_counter()
    pcd, pred_cam_pos = utils.reconstruct(
        data_root, version, frames=frames, build_cloud=build_cloud,
        voxel_size=args.voxel_size, registration_seed=args.seed,
        down_voxel=args.map_voxel_size,
        )
    reconstruction_seconds = time.perf_counter() - reconstruction_started
    exp_dir = api._workspace_for_experiment_file(args.experiment)
    png_path = os.path.join(exp_dir, "reconstruction.png")
    evaluation_started = time.perf_counter()
    l2 = utils.visualize_and_evaluate(
        pcd, pred_cam_pos, data_root, frames=frames,
        title=f'{os.path.basename(os.path.normpath(data_root))} '
              f'({version}, {mode})',
        show=not args.no_vis,
        save_path=png_path)
    evaluation_seconds = time.perf_counter() - evaluation_started
    if png_path is not None:
        if not os.path.isfile(png_path):
            utils.save_reconstruction_image(
                pcd, pred_cam_pos, data_root, png_path,
                frames=frames,
                title=f'{os.path.basename(os.path.normpath(data_root))} ({version}, {mode})')
        if os.path.isfile(png_path):
            mode_png = os.path.join(exp_dir, f"reconstruction_{mode}.png")
            shutil.copyfile(png_path, mode_png)
            print(f"[reconstruct] saved reconstruction image -> {png_path}")

    if not args.override_experiment or args.no_write:
        print(f"[reconstruct] default no-write (pass --override-experiment to write): {mode} Mean L2 Distance = {l2!r} NOT written "
              f"to {args.experiment}")
    else:
        frame_count = len(pred_cam_pos)
        if frames is not None and frame_count != len(frames):
            print(f"[reconstruct] *** WARNING: {mode} run selected {len(frames)} "
                  f"frames but reconstructed {frame_count}; some frame failed to "
                  f"load. hw1:runFrameCount reports what was consumed.",
                  file=sys.stderr)
        run_metadata = {}
        if mode == "selected":
            run_metadata.update(_segment_metadata(segments))
        api.write_run(
            args.experiment, mode, {"mapMeanL2": l2},
            used_frames=frames if frames is not None else None,
            frame_count=frame_count, metadata=run_metadata)
        print(f"[reconstruct] wrote {mode} run: Mean L2 Distance = {l2!r} "
              f"(stored as hw1:mapMeanL2 at file precision), "
              f"runFrameCount = {frame_count} -> {args.experiment}")
    _save_run_summary(
        args, exp, mode, data_root, frames, pred_cam_pos, l2, png_path, pcd,
        version,
        {"reconstruction_time_s": reconstruction_seconds,
         "evaluation_time_s": evaluation_seconds,
         "total_execution_time_s": time.perf_counter() - total_started},
        args.override_experiment and not args.no_write)


if __name__ == '__main__':
    main()

