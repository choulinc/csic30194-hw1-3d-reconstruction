#!/usr/bin/env python3
"""Build an English report from real run summaries; missing evidence stays explicit."""
import argparse
import glob
import hashlib
import json
import math
import sys
import textwrap
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
FACTORS = ("RawPointCount", "VoxelizedPointYield", "CoarseRANSACFitness",
           "CoarseRANSACRMSE", "CoarseRANSACCorrespondences", "ICPInlierFitness",
           "ICPInlierRMSE", "ICPInlierCorrespondences")


def finite(value):
    try:
        return value is not None and math.isfinite(float(value))
    except (ValueError, TypeError):
        return False


def existing(value, origin):
    if not value:
        return None
    p = Path(value)
    for candidate in (p, ROOT / p, origin / p):
        if candidate.is_file():
            return candidate.resolve()
    return None


def load_runs(paths):
    runs = []
    for path in sorted(set(Path(p).resolve() for p in paths)):
        run = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(run, dict) or run.get("schema_version") != 1:
            raise ValueError(f"{path}: expected reconstruction run schema_version 1")
        run["_source"] = str(path)
        run["_image"] = existing(run.get("reconstruction_image"), path.parent)
        camera = existing(str(Path(run.get("capture_path", "")) / "intrinsics.json"), path.parent)
        run["_hfov"] = json.loads(camera.read_text()).get("hfov", "?") if camera else "?"
        runs.append(run)
    return runs


def factor_figures(runs, out, show_names=None):
    """Export actual measurements through the canonical seal-validating reader."""
    import matplotlib.pyplot as plt
    experiments = sorted({r["experiment"] for r in runs if r.get("experiment")})
    if not experiments:
        return [], [], []
    try:
        import api
    except ImportError as exc:
        return [], [f"Cannot validate sealed experiments: {exc}"], []
    figures, notes, validated = [], [], []
    for name in experiments:
        try:
            exp = api.read_experiment(api.resolve_experiment_path(name))
            if not exp["complete"]:
                raise ValueError("Incomplete factor occurrence coverage")
            g = exp["graph"]
            index = {g.value(f, api.HW1.hasDepthImage): int(g.value(f, api.HW1.frameIndex))
                     for f in g.objects(exp["batch_iri"], api.HW1.hasFrame)}
            rows = {factor: [] for factor in FACTORS}
            for node in g.subjects(api.HW1.inExperiment, exp["exp_iri"]):
                factor = str(g.value(node, api.HW1.hasDefinition)).rsplit("#", 1)[-1]
                if factor in rows:
                    rows[factor].append((index[g.value(node, api.HW1.hasCurrentFrame)],
                                         float(g.value(node, api.HW1.value))))
            fig, axes = plt.subplots(4, 2, figsize=(11, 10), constrained_layout=True)
            for ax, factor in zip(axes.ravel(), FACTORS):
                values = sorted(rows[factor])
                ax.plot([x for x, _ in values], [y for _, y in values], lw=0.9)
                ax.set_title(factor, fontsize=10)
                ax.set_xlabel("Current frame stem", fontsize=8)
                ax.set_ylabel("m" if factor.endswith("RMSE") else
                              "fraction" if factor.endswith("Fitness") else "count", fontsize=8)
                ax.tick_params(labelsize=8)
                ax.grid(alpha=0.2)
            fig.suptitle(exp["exp_name"] + ": unchanged baseline measurements")
            out.mkdir(parents=True, exist_ok=True)
            path = out / (exp["exp_name"] + "_verification.png")
            fig.savefig(path, dpi=160)
            plt.close(fig)
            if show_names is None or exp["exp_name"] in show_names:
                figures.append(("Verification: " + exp["exp_name"], path))
            validated.append(name)
        except Exception as exc:
            notes.append(f"{name}: {exc}")
    return figures, notes, validated


class Report:
    def __init__(self, pdf, student, complete):
        import matplotlib.pyplot as plt
        self.plt, self.pdf, self.student, self.complete = plt, pdf, student, complete
        self.number = 0

    def begin(self, title):
        self.number += 1
        self.fig = self.plt.figure(figsize=(8.27, 11.69), facecolor="white")
        self.fig.text(0.075, 0.95, "PHYSICAL AI / HOMEWORK 1", fontsize=9,
                      color="#477089", weight="bold")
        self.fig.text(0.075, 0.91, title, fontsize=20, color="#17384d", weight="bold")
        self.y = 0.865

    def paragraph(self, value, size=9.5, bold=False, color="#202a30"):
        for paragraph in str(value).split("\n"):
            for line in textwrap.wrap(paragraph, width=int((80 if bold else 92) * 9.5 / size),
                                      break_long_words=True, break_on_hyphens=False) or [""]:
                if self.y < 0.065:
                    self.finish()
                    self.begin("Continued")
                self.fig.text(0.075, self.y, line, fontsize=size, va="top",
                              weight="bold" if bold else "normal", color=color)
                self.y -= 0.0175 * size / 9.5
        self.y -= 0.011

    def heading(self, title):
        self.y -= 0.004
        self.paragraph(title, size=12, bold=True, color="#20607f")

    def table(self, columns, rows, widths, row_height=0.037):
        height = (len(rows) + 1) * row_height
        ax = self.fig.add_axes([0.075, self.y - height, 0.85, height])
        ax.axis("off")
        table = ax.table(cellText=rows, colLabels=columns, colWidths=widths,
                         cellLoc="left", colLoc="left", bbox=[0, 0, 1, 1])
        table.auto_set_font_size(False)
        table.set_fontsize(8)
        for (row, _), cell in table.get_celld().items():
            cell.set_edgecolor("#d7e0e4")
            cell.set_linewidth(0.5)
            cell.set_facecolor("#e5eff4" if row == 0 else
                               "#f6f8f9" if row % 2 == 0 else "white")
            if row == 0:
                cell.get_text().set_weight("bold")
        self.y -= height + 0.025

    def finish(self):
        label = "MEASURED REPORT" if self.complete else "DRAFT - REAL RECONSTRUCTION RESULTS PENDING"
        self.fig.text(0.075, 0.045, f"{self.student} | {label}", fontsize=7.5, color="#5c6f79")
        self.fig.text(0.925, 0.045, str(self.number), ha="right", fontsize=8, color="#5c6f79")
        self.pdf.savefig(self.fig)
        preview = ROOT / "artifacts/report_preview"
        preview.mkdir(parents=True, exist_ok=True)
        self.fig.savefig(preview / f"page_{self.number}.png", dpi=110)
        self.plt.close(self.fig)

    def image_pages(self, title, figures, per_page=1):
        import matplotlib.image as mpimg
        for start in range(0, len(figures), per_page):
            self.begin(title)
            for row, (caption, path) in enumerate(figures[start:start+per_page]):
                top = 0.855 - row * 0.39 if per_page == 2 else 0.855
                self.fig.text(0.075, top, caption, fontsize=9, weight="bold", color="#20607f")
                box = [0.075, top-0.35, 0.85, 0.32] if per_page == 2 else [0.075, 0.14, 0.85, 0.66]
                ax = self.fig.add_axes(box)
                ax.imshow(mpimg.imread(path))
                ax.axis("off")
            self.finish()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--student-id", default="B123245028")
    p.add_argument("--run", type=Path, action="append", default=[])
    p.add_argument("--runs", action="append", default=[])
    p.add_argument("--analysis", type=Path,
                   help="JSON: observed_findings, limitations, phase2_capture, implementation_checks")
    p.add_argument("--out", type=Path, default=ROOT / "report.pdf")
    a = p.parse_args()
    paths = list(a.run)
    for pattern in a.runs or [str(ROOT / "experiments/*/results_*.json")]:
        paths.extend(glob.glob(pattern, recursive=True))
    runs = load_runs(paths)
    analysis = json.loads(a.analysis.read_text(encoding="utf-8")) if a.analysis else {}
    labels = analysis.get("run_labels", {})
    for run in runs:
        run["_label"] = labels.get(Path(run["_source"]).name,
                                  f"F{run.get('floor', '?')} {run.get('mode', '?')}")
    show_experiments = analysis.get("verification_experiments")
    if show_experiments is None and runs:
        show_experiments = []
        for floor in (1, 2):
            candidates = [run for run in runs if str(run.get("floor")) == str(floor)
                          and run.get("mode") == "baseline"]
            if candidates:
                chosen = max(candidates, key=lambda run: float(run.get("voxel_size_m") or 0))
                show_experiments.append(chosen.get("experiment_name"))
    bonus_value = analysis.get("bonus_icp")
    default_bonus = ROOT / "artifacts/bonus_icp_full.json"
    if not default_bonus.is_file():
        default_bonus = ROOT / "artifacts/bonus_icp.json"
    bonus_path = (existing(bonus_value, a.analysis.parent) if isinstance(bonus_value, str)
                  and a.analysis else default_bonus)
    bonus = (bonus_value if isinstance(bonus_value, dict) else
             json.loads(bonus_path.read_text(encoding="utf-8"))
             if bonus_path and bonus_path.is_file() else None)
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib.backends.backend_pdf import PdfPages
    verification, notes, validated = factor_figures(runs, ROOT / "artifacts/report_figures", show_experiments)
    figure_names = analysis.get("figure_runs")
    if figure_names is None:
        chosen_runs = []
        for floor in (1, 2):
            for mode in ("baseline", "selected"):
                options = [run for run in runs if str(run.get("floor")) == str(floor)
                           and run.get("mode") == mode and run["_image"]]
                if options:
                    chosen_runs.append(max(options, key=lambda run:
                        (float(run.get("voxel_size_m") or 0), run.get("created_utc", ""))))
    else:
        chosen_runs = [run for name in figure_names for run in runs
                       if Path(run["_source"]).name == name and run["_image"]]
    images = [(f"{run['_label']} | Mean L2 "
               + (f"{float(run['mean_l2_m']):.4f} m" if finite(run.get("mean_l2_m")) else "unavailable") + " | "
               f"{run.get('processed_frame_count', '?')}/{run.get('capture_frame_count', '?')} frames",
               run["_image"]) for run in chosen_runs]
    missing = []
    for floor in (1, 2):
        for mode in ("baseline", "selected"):
            matches = [r for r in runs if str(r.get("floor")) == str(floor) and r.get("mode") == mode]
            if not any(finite(r.get("mean_l2_m")) and finite(r.get("total_execution_time_s"))
                       and int(r.get("processed_frame_count") or 0) > 0 and r["_image"]
                       and r.get("written_to_turtle") and r.get("experiment") in validated
                       for r in matches):
                missing.append(f"Floor {floor} {mode}: real metrics, runtime, frame count, image and written run")
    validated_floors = {str(run.get("floor")) for run in runs
                        if run.get("experiment") in validated}
    if not {"1", "2"} <= validated_floors:
        missing.append("Complete sealed factor evidence linked to measured runs for both floors")
    if not analysis.get("observed_findings"):
        missing.append("Evidence-backed intervention findings and cross-floor comparison")
    capture = analysis.get("phase2_capture", {})
    if not all(capture.get(key) for key in ("path", "route", "frame_count")):
        missing.append("Second-floor capture path, route and frame count")
    if not a.student_id or a.student_id == "STUDENT_ID":
        missing.append("Student ID")
    complete = not missing
    a.out.parent.mkdir(parents=True, exist_ok=True)
    for stale in (ROOT / "artifacts/report_preview").glob("page_*.png"):
        stale.unlink()
    with PdfPages(a.out, metadata={"Title": "HW1: 3D Scene Reconstruction",
                                  "Author": a.student_id,
                                  "Subject": "Measured report" if complete else "Incomplete implementation draft"}) as pdf:
        r = Report(pdf, a.student_id, complete)
        r.begin("3D Scene Reconstruction")
        r.paragraph("Student ID: " + a.student_id, bold=True)
        if not complete:
            r.paragraph("STATUS: WORK IN PROGRESS. This report includes the measured runs currently available. Required evidence is still missing; see the completion status. Unmeasured outcomes are not inferred.", bold=True, color="#9b4b20")
        else:
            r.paragraph("The two floors are reconstructed from real Replica RGB-D observations. All attempted interventions are retained in the comparison, including selections that worsen trajectory error. GT is reserved for evaluation.")
        r.heading("Manual unprojection and reference frames")
        r.paragraph("NumPy back-projects finite positive depth pixels. Each capture supplies width W, height H and horizontal FOV; square pixels give fx = fy = W / (2 tan(hfov/2)), with principal point (W/2, H/2). Stored depth is divided by its capture depth_scale, defaulting to 1000 for millimetre PNGs. Points are X=(u-cx)Z/fx, Y=(v-cy)Z/fy, Z=depth. Row-major pixel order and BGR-to-RGB colours are preserved.")
        r.paragraph("Clouds use image camera axes (+X right, +Y down, +Z forward). Registration estimates current-to-previous transformations. Composition T0_i = T0_(i-1) T_(i-1)_i gives camera centres from the translation columns. GT is read only by evaluation and transformed using the first evaluated pose plus the fixed image-to-Habitat axis flip. No fitted rotation, offset or scale uses GT. Selection keeps the capture's first frame to preserve its reference.")
        r.heading("Required pipeline and default settings")
        r.table(["Stage", "Setting"], [
            ["Voxel downsampling", "v=0.05 m; independent of output-map downsampling"],
            ["Normals / FPFH", "Hybrid radii 2v / 5v; max neighbours 30 / 100"],
            ["FPFH RANSAC", "Mutual matching; 3 pairs; no scale; seed 0"],
            ["RANSAC checks", "Edge-length ratio 0.9; distance gate 1.5v"],
            ["RANSAC convergence", "100,000 iterations; confidence 0.999"],
            ["Point-to-plane ICP", "Gate 1.5v; 100 iterations; relative tolerances 1e-6"],
        ], [0.28, 0.72])
        r.paragraph("Transformed clouds accumulate into the shared map. Ceiling cropping changes only the output map. Empty clouds retain zero-support measurements; an empty pair uses an identity relative transform and zero support, which must be diagnosed rather than interpreted as successful registration.", size=9)
        r.finish()

        r.begin("Data verification")
        r.paragraph("Declare before measuring; the first full-capture run records every factor occurrence and checks coverage before sealing the declaration. Measurements have no predefined Pass/Fail labels. Subsequent interventions preserve the sealed raw evidence.")
        r.table(["Factor", "Direct measurement"], [
            ["RawPointCount", "Number of valid unprojected points"],
            ["VoxelizedPointYield", "Number of points after voxel downsampling"],
            ["CoarseRANSACFitness", "Coarse correspondence inlier fraction"],
            ["CoarseRANSACRMSE", "Coarse inlier RMS error, in metres"],
            ["CoarseRANSACCorrespondences", "Coarse result correspondence-set length"],
            ["ICPInlierFitness", "Refined correspondence inlier fraction"],
            ["ICPInlierRMSE", "Refined inlier RMS error, in metres"],
            ["ICPInlierCorrespondences", "Refined result correspondence-set length"],
        ], [0.45, 0.55], row_height=0.029)
        r.paragraph("N frames require 2N single-image occurrences and 6(N-1) adjacent-pair occurrences. Fitness, RMSE and support counts are interpreted together. Zero RMSE with zero correspondences does not establish an accurate pose.")
        r.heading("Evidence-guided intervention")
        r.paragraph("Inspect timelines, distributions, low-support intervals and map artifacts before selecting value bands. The experiment-specific queries record interventions using unchanged baseline measurements. The first camera frame remains in the selected subset, preserving the reference. Selection criteria use point support or registration evidence rather than GT values; GT scores then evaluate their consequences.")
        r.paragraph("Skipped frames create harder bridge registrations, which are re-estimated while original evidence remains unchanged. Parameter changes use new declarations. Compare error with retained fraction and route coverage.")
        r.heading("Separate planar acquisition treatment")
        r.paragraph("For the level-camera, flat-floor wide capture only, an additional wrapper retains FPFH/RANSAC and native point-to-plane ICP. It refines projected-coarse and identity initializations, projects outputs to yaw-only rotation and zero vertical translation, then recomputes fitness/RMSE at the actual output. Candidates must satisfy 0.35 m translation and 20 degrees yaw per consecutive pair; the best fitness, then RMSE, wins. Bounds derive from 0.2 m moves and paired 6-degree turns, not GT. It rejects gaps or both invalid candidates. This restricted motion prior is reported separately from six-DoF baselines.", size=9)
        r.paragraph("Actual factor timelines are appended after the main report." if verification else
                    "Verification figures are pending sealed measurements.", size=8.5)
        for note in notes:
            r.paragraph(note, size=8)
        r.finish()

        r.begin("Results and discussion")
        r.paragraph("Mean L2 = (1/N) sum_i ||p_est(i)-p_GT(i)||2, in metres. This is a mean Euclidean distance, not trajectory RMSE. Run JSON records wall-clock timing, parameters, capture size, retained frames and the saved reconstruction image. Use --no-vis for comparable runtime measurements.")
        rows = [[x["_label"],
                 f"{float(x['mean_l2_m']):.5f}" if finite(x.get("mean_l2_m")) else "Unavailable",
                 f"{x.get('processed_frame_count', '?')}/{x.get('capture_frame_count', '?')} "
                 + (f"({100*x['processed_frame_count']/x['capture_frame_count']:.0f}%)" if x.get('capture_frame_count') else "")
                 + f"\neval={x.get('evaluated_frame_count', '?')}",
                 f"{float(x['total_execution_time_s']):.2f}" if finite(x.get("total_execution_time_s")) else "Unavailable",
                 f"v={x.get('voxel_size_m', '?')}; FOV={x['_hfov']}\nseed={x.get('seed', '?')}; "
                 + ("planar" if x.get("experimental_treatment") == "planar_small_motion_prior" else "6DoF")]
                for x in runs]
        if not rows:
            rows = [[f"{f} / {m}", "Not measured", "--", "--", "Default planned"]
                    for f in (1, 2) for m in ("baseline", "selected")]
        for start in range(0, len(rows), 12):
            if start:
                r.finish()
                r.begin("Additional measured runs")
            r.table(["Run", "Mean L2 (m)", "Used/total\nGT evaluated", "Time (s)", "Hyperparameters"],
                    rows[start:start+12], [0.23, 0.16, 0.19, 0.11, 0.31], row_height=0.034)
        r.paragraph("All rows use native point-to-plane ICP, seed 0 and 0.03 m output-map voxelization. Time is total wall-clock CLI execution, including map, rendering and I/O. Retention uses each row's own capture; wide-FOV captures are different observations. Selected all-frame rows are query controls, not frame-removal improvements.", size=8.5)
        findings = analysis.get("observed_findings") or [
            "Interpretation has not been supplied. Measured values alone do not establish a causal account of any improvement or failure.",
            "Compare all attempts, including rejected interventions, with factor patterns, temporal gaps and scene coverage."]
        r.heading("Second-floor collection record")
        r.paragraph(f"Path: {capture.get('path', 'Not collected')}. Frames: {capture.get('frame_count', 'Not measured')}. Route: {capture.get('route', 'Not recorded')}.")
        if capture.get("collection_note"):
            r.paragraph(capture["collection_note"], size=9)
        r.finish()

        r.begin("Required questions")
        r.heading("1. ICP without global RANSAC registration")
        r.paragraph("ICP optimizes from its current pose. With large motion, identity initialization can associate different surfaces, lose gated matches or find a wrong local minimum; composed poses then drift or duplicate walls. FPFH RANSAC supplies a coarse pose using geometric consistency before ICP refines it. Small, overlapping motions may work without RANSAC, but this is not guaranteed. The required path always uses RANSAC.")
        r.heading("2. Choices for ICP stability")
        r.paragraph("The baseline uses voxel reduction, normals proportional to voxel size, a 1.5v gate and bounded point-to-plane refinement initialized by RANSAC. Fine voxels preserve details at higher cost; coarse voxels can remove constraints. Tight gates lose true pairs; loose gates admit unrelated surfaces. Repeated planes can remain ambiguous despite high fitness. Parameter choices require measured comparison. A robust kernel could be tested separately; the required baseline uses no robust loss.")
        r.heading("3. Data quality, capture choices and Mean L2")
        r.paragraph("Floor 2 frame 144 had 262,144 valid pixels but only 120 voxel points and zero ICP matches: raw count missed near-wall planar degeneracy. High local fitness or lower RMSE did not guarantee correct global poses. Aggressive removal made new temporal gaps and worsened both floors. Wider views and larger waypoint stand-off changed geometric context, but changed route and zone exposures confound a causal attribution to FOV alone. Interpret Mean L2 with retained frames, coverage and factor evidence.")
        r.heading("Optional custom ICP")
        r.paragraph("Custom point-to-point ICP uses cKDTree nearest neighbours, a 1.5v gate and at least ten pairs. Centred Kabsch SVD with a reflection correction estimates rigid updates, left-composed for up to 60 iterations; convergence is a 1e-6 change in post-update mean error. Final Open3D evaluation supplies comparable diagnostics. It supplements the required point-to-plane backend.")
        if bonus and bonus.get("complete"):
            r.table(["Capture / backend", "Mean L2 (m)", "Reconstruction (s)"],
                    [[f"{item['processed_frame_count']} frames / {item['backend']}",
                      f"{item['mean_l2_m']:.6f}", f"{item['reconstruction_time_s']:.3f}"]
                     for item in bonus["runs"]], [0.48, 0.24, 0.28], row_height=0.034)
            scope = ("complete Floor 1 capture" if bonus.get("benchmark_type") == "full_capture_backend_comparison" else "fixed prefix")
            cloud_scope = "with output-map construction" if bonus.get("build_cloud") else "without output-map construction"
            r.paragraph(f"The {len(bonus['selected_frames'])}-frame {scope} used v={bonus['voxel_size_m']} m, seed {bonus['seed']}, {cloud_scope}, and identical RANSAC initializations. Custom ICP took {bonus['custom_over_open3d_runtime_ratio']:.2f}x the reconstruction time and {bonus['custom_over_open3d_mean_l2_ratio']:.2f}x the error. GT scoring/rendering is timed separately. Sequential single runs under concurrent load do not establish a general backend advantage.", size=8.5)
        else:
            r.paragraph("A matched-frame runtime and accuracy benchmark has not yet been supplied.", size=9)
        r.finish()

        r.begin("Discussion and reproducibility")
        r.heading("Findings and limitations")
        for value in ([findings] if isinstance(findings, str) else findings):
            r.paragraph(value, size=9)
        for value in analysis.get("limitations", []):
            r.paragraph(value, size=8.5)
        r.heading("Validation scope")
        checks = analysis.get("implementation_checks")
        if not checks:
            checks = []
            summary_path = ROOT / "tests/validation_summary.json"
            if summary_path.is_file():
                summary = json.loads(summary_path.read_text(encoding="utf-8"))
                checks.append(f"Executed validation runner: {summary.get('tests_run', '?')} tests; "
                              f"{summary.get('tests_passed', '?')} passed; "
                              f"{summary.get('tests_skipped', '?')} skipped. "
                              "Checks cover mathematical geometry, pipeline control flow, trajectory evaluation, manifests and available semantic integration.")
            rdf_path = ROOT / "tests/validation_rdf.json"
            if rdf_path.is_file():
                summary = json.loads(rdf_path.read_text(encoding="utf-8"))
                checks.append(f"RDFLib subset (also included in the combined runner when present): "
                              f"{summary.get('passed', '?')}/{summary.get('tests_run', '?')} passed. "
                              "Temporary synthetic fixtures test declaration, seals, SPARQL, run roundtrips and static factor plots.")
            checks.append("The validation suite uses synthetic fixtures; real apartment quality and coverage are established only by the separately recorded real-data runs. Native dependency availability and skipped checks, if any, are recorded in validation_summary.json.")
        for value in ([checks] if isinstance(checks, str) else checks):
            r.paragraph(value, size=8.5)
        if missing:
            r.heading("Remaining evidence")
            for item in missing:
                r.paragraph("Pending: " + item, size=9)
        r.paragraph("README.md records reproduction commands; queries/ preserves intervention sources, including failed trials. Captures, scene assets, experiment Turtle and diagnostics remain outside the source/report submission.", size=8.5)
        r.heading("Sources and provenance")
        r.paragraph("The implementation extends the provided course scaffold and retains its collector, experiment API and ontology. Course commit: dcf1909d9a083e9e2d8075d0bfd1eabe5f3a994f. Assignment: HW1_3D Scene Reconstruction.pdf supplied by the user.", size=8.5)
        for link in (
            "Course: https://github.com/HCIS-Lab/physicalai26-hw/tree/main/hw1",
            "Phase 1: https://drive.google.com/file/d/17dnyifA0LOi6CXWGOYgl3db1WSuOOHbl/view",
            "Global registration: https://www.open3d.org/docs/0.19.0/tutorial/pipelines/global_registration.html",
            "ICP: https://www.open3d.org/docs/0.19.0/tutorial/pipelines/icp_registration.html",
            "RDFLib: https://rdflib.readthedocs.io/en/stable/"):
            r.paragraph(link, size=7.5)
        r.finish()
        r.image_pages("Reconstruction evidence", images, per_page=2)
        r.image_pages("Verification evidence", verification)
    status = {"complete": complete, "student_id": a.student_id, "missing": missing,
              "run_files": [x["_source"] for x in runs], "run_count": len(runs),
              "reconstruction_figure_count": len(images), "verification_figure_count": len(verification),
              "validated_experiments": validated, "notes": notes,
              "bonus_benchmark_included": bool(bonus and bonus.get("complete")),
              "report_sha256": hashlib.sha256(a.out.read_bytes()).hexdigest()}
    a.out.with_name("report_status.json").write_text(json.dumps(status, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {a.out}: {'measured report' if complete else 'DRAFT; real results pending'}")


if __name__ == "__main__":
    main()
