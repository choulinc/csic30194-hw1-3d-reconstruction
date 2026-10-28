#!/usr/bin/env python3
"""Write an experiment-scoped SPARQL intervention after inspecting measurements."""
import argparse
import math
import re
from pathlib import Path


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--experiment-name", required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--min-yield", type=float)
    p.add_argument("--min-fitness", type=float)
    p.add_argument("--max-rmse", type=float)
    p.add_argument("--first-frame", type=int, required=True,
                   help="Capture's first numeric stem; always retained to preserve the reference.")
    p.add_argument("--reason", required=True,
                   help="Observed measurement pattern motivating the chosen bands; no GT fitting.")
    a = p.parse_args()
    if not re.fullmatch(r"[A-Za-z0-9_-]+", a.experiment_name):
        p.error("invalid experiment name")
    bands = [("VoxelizedPointYield", ">=", a.min_yield),
             ("ICPInlierFitness", ">=", a.min_fitness),
             ("ICPInlierRMSE", "<=", a.max_rmse)]
    bands = [(factor, op, value) for factor, op, value in bands if value is not None]
    if not bands:
        p.error("choose at least one band after inspecting the baseline evidence")
    if any(not math.isfinite(value) or value < 0 for _, _, value in bands):
        p.error("band values must be finite and non-negative")
    if a.min_fitness is not None and a.min_fitness > 1:
        p.error("fitness must be in [0, 1]")
    filters = []
    for i, (factor, op, value) in enumerate(bands):
        filters.append("""    EXISTS {
      ?o%d hw1:inExperiment exp:%s ;
          hw1:hasCurrentFrame ?depth ;
          hw1:hasDefinition hw1:%s ;
          hw1:value ?v%d .
      FILTER (?v%d %s %.12g)
    }""" % (i, a.experiment_name, factor, i, i, op, value))
    reason = " ".join(a.reason.splitlines())
    text = ("# Intervention hypothesis: " + reason + "\n"
            "# Bands refer to unchanged baseline measurements; bridge pairs are re-registered.\n"
            "PREFIX hw1: <http://taica.course/hw1/ontology#>\n"
            "PREFIX exp: <http://taica.course/hw1/experiment/>\n"
            "SELECT DISTINCT ?frame ?frameIndex WHERE {\n"
            f"  exp:{a.experiment_name} hw1:onBatch ?batch .\n"
            "  ?batch hw1:hasFrame ?frame .\n"
            "  ?frame hw1:frameIndex ?frameIndex ; hw1:hasDepthImage ?depth .\n"
            f"  FILTER (?frameIndex = {a.first_frame} || (\n" +
            " &&\n".join(filters) + "\n  ))\n}\nORDER BY ?frameIndex\n")
    if a.out.exists():
        p.error("output already exists; use a new file to preserve the intervention history")
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(text, encoding="utf-8")
    print(a.out)


if __name__ == "__main__":
    main()
