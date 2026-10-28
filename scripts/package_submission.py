#!/usr/bin/env python3
"""Create a flat-root HW1 ZIP, excluding captures and generated experiment evidence."""
import argparse
import hashlib
import json
import re
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REQUIRED = ("load.py", "reconstruct.py", "utils.py", "api.py",
            "ontology/hw1.ttl", "report.pdf", "README.md")
SUPPORT = ("plot.py", "pixi.toml", "pixi.lock", "requirements-reconstruction.txt")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--student-id", default="B123245028")
    p.add_argument("--draft", action="store_true", help="Allow explicitly incomplete results; add DRAFT to filename.")
    p.add_argument("--out", type=Path)
    a = p.parse_args()
    if not re.fullmatch(r"[A-Za-z0-9_-]+", a.student_id):
        p.error("student ID contains unsafe filename characters")
    for name in REQUIRED:
        if not (ROOT / name).is_file():
            p.error("required file missing: " + name)
    if not a.draft:
        status_path = ROOT / "report_status.json"
        if not status_path.is_file():
            p.error("rebuild report first so its measured-evidence status can be checked")
        status = json.loads(status_path.read_text(encoding="utf-8"))
        if not status.get("complete"):
            p.error("real evidence is incomplete; use --draft for an explicitly labelled draft package")
        if status.get("student_id") != a.student_id:
            p.error("report student ID differs from package ID")
        digest = hashlib.sha256((ROOT / "report.pdf").read_bytes()).hexdigest()
        if digest != status.get("report_sha256"):
            p.error("report changed after its status was generated; rebuild it")
    names = set(REQUIRED)
    names.update(name for name in SUPPORT if (ROOT / name).is_file())
    for folder, suffixes in (("scripts", {".py"}), ("configs", {".yaml", ".yml"}),
                              ("packages/simulator", {".py", ".toml"}),
                              ("tests", {".py"}), ("docs", {".md"}), ("queries", {".rq"})):
        for source in (ROOT / folder).rglob("*"):
            if (source.is_file() and source.suffix in suffixes
                    and "__pycache__" not in source.parts
                    and not source.relative_to(ROOT).as_posix().startswith("packages/simulator/tests/")
                    and not source.is_symlink()):
                names.add(source.relative_to(ROOT).as_posix())
    # Allow only the curated source paths above. Experiment .ttl, data, logs,
    # report status, diagnostics, local libraries and scene assets cannot enter.
    if any(name.endswith(".ttl") and name != "ontology/hw1.ttl" for name in names):
        p.error("unexpected experiment Turtle in curated file list")
    suffix = "_hw1_DRAFT.zip" if a.draft else "_hw1.zip"
    output = a.out or ROOT.parent / (a.student_id + suffix)
    if a.draft and "DRAFT" not in output.name:
        p.error("draft output filename must include DRAFT")
    output.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(output, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for name in sorted(names):
            archive.write(ROOT / name, name)
    with zipfile.ZipFile(output) as archive:
        if archive.testzip() is not None:
            raise RuntimeError("ZIP integrity check failed")
        if not set(REQUIRED) <= set(archive.namelist()):
            raise RuntimeError("ZIP lost a required root entry")
    print(f"Wrote {output} ({len(names)} files, {output.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
