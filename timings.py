"""Repeat the Table 1 timing protocol. Times vary by machine."""
import os
from statistics import median
from time import perf_counter

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"

from experiment import STAGES, model, solve_outer


if __name__ == "__main__":
    models = {stage: model(stage) for stage in STAGES}
    solve_outer(*models[STAGES[0]])
    print("stage,LP_solves,eigencuts,median_seconds")
    for stage, (lines, blocks) in models.items():
        times = []
        for repeat in range(5):
            start = perf_counter()
            _, _, solves, cuts, _ = solve_outer(lines, blocks)
            times.append(perf_counter() - start)
        print(f"{stage},{solves},{cuts},{median(times):.4f}")
