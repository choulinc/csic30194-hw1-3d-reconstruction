"""Run the local suite and save an honest machine-readable validation summary."""
import argparse
import contextlib
from datetime import datetime, timezone
import hashlib
import importlib.util
import io
import json
from pathlib import Path
import sys
import time
import unittest


ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=ROOT / "tests" / "validation_summary.json")
    args = parser.parse_args()
    sys.path.insert(0, str(ROOT))
    dependencies = {name: importlib.util.find_spec(name) is not None
                    for name in ("numpy", "open3d", "cv2", "scipy", "rdflib")}
    stream = io.StringIO()
    stdout = io.StringIO()
    suite = unittest.defaultTestLoader.discover(str(ROOT / "tests"))
    started = time.perf_counter()
    with contextlib.redirect_stdout(stdout):
        result = unittest.TextTestRunner(stream=stream, verbosity=2).run(suite)
    elapsed = time.perf_counter() - started
    hashes = {str(path.relative_to(ROOT)): hashlib.sha256(path.read_bytes()).hexdigest()
              for path in (ROOT / "utils.py", ROOT / "reconstruct.py",
                           ROOT / "tests" / "test_contracts.py", ROOT / "tests" / "test_native.py",
                           ROOT / "tests" / "test_run_summary.py")}
    summary = {
        "schema_version": 1,
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "command": f"{sys.executable} tests/run_validation.py",
        "tests_run": result.testsRun,
        "tests_passed": result.testsRun - len(result.failures) - len(result.errors) - len(result.skipped),
        "tests_skipped": len(result.skipped),
        "failures": [{"test": str(test), "traceback": trace} for test, trace in result.failures],
        "errors": [{"test": str(test), "traceback": trace} for test, trace in result.errors],
        "skips": [{"test": str(test), "reason": reason} for test, reason in result.skipped],
        "successful": result.wasSuccessful(),
        "elapsed_s": elapsed,
        "dependencies_available": dependencies,
        "scope": "Mathematical NumPy geometry, trajectory scoring, pipeline control-flow/callback, and report-manifest contracts use test doubles for Open3D/OpenCV. A separate native Open3D unprojection/FPFH/point-to-plane ICP smoke test and actual RDF seal/SPARQL tests run when their dependencies are available; unavailable checks are explicitly skipped.",
        "limitations": "This suite uses synthetic fixtures and does not reconstruct the real Replica apartment. Passing checks establish no apartment reconstruction quality, scene coverage, or real trajectory error; those require separately recorded real-data runs.",
        "source_sha256": hashes,
        "test_output": stream.getvalue(),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(stream.getvalue(), end="")
    print(f"Validation summary: {args.output}")
    return 0 if result.wasSuccessful() else 1


if __name__ == "__main__":
    raise SystemExit(main())
