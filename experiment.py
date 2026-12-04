"""Verify and reproduce five nested linear and semidefinite relaxations of Example 3."""
import csv
import itertools
import json
import platform
import sys
from fractions import Fraction
from pathlib import Path

import numpy as np
import scipy
from scipy.optimize import linprog
import sympy as sp

from model import STAGES, basis, etri1, exact, model, row, v

ROOT = Path(__file__).resolve().parent
COEFF = [2, 140, 4523, 8, 11, 3500, 2732, -4923, -5960]
OBJECTIVE = np.array([0, *COEFF], dtype=int)
DIRECTION_SCALE = 10**6
DUAL_SCALE = 10**10
ROW_SCALE = DIRECTION_SCALE**2
EIGEN_TOL = 1e-9


def integer_row(tag, lines, blocks):
    # Every such row has the common denominator ROW_SCALE.
    if isinstance(tag, int):
        return lines[tag] * ROW_SCALE
    block_index, direction = tag
    direction = np.asarray(direction, dtype=np.int64)
    return np.einsum("i,ijk,j->k", direction, blocks[block_index], direction)


def solve_outer(lines, blocks):
    tags = list(range(len(lines)))
    rows = [integer_row(tag, lines, blocks) / ROW_SCALE for tag in tags]
    for iteration in range(1, 1001):
        result = linprog(OBJECTIVE, A_ub=-np.asarray(rows), b_ub=np.zeros(len(rows)),
                         bounds=[(1, 1)] + [(0, 1)] * (len(basis) - 1),
                         method="highs-ds",
                         options={"dual_feasibility_tolerance": 1e-10,
                                  "primal_feasibility_tolerance": 1e-10})
        if not result.success:
            raise RuntimeError(result.message)
        new_tags = []
        worst = 0.0
        for index, block in enumerate(blocks):
            eigenvalues, eigenvectors = np.linalg.eigh(block @ result.x)
            worst = min(worst, float(eigenvalues[0]))
            for vector in eigenvectors[:, eigenvalues < -EIGEN_TOL].T:
                direction = np.rint(vector * DIRECTION_SCALE).astype(int).tolist()
                new_tags.append([index, direction])
        if not new_tags:
            dual = []
            for tag, multiplier in zip(tags, -result.ineqlin.marginals):
                weight = round(max(float(multiplier), 0.0) * DUAL_SCALE)
                if weight:
                    dual.append([tag, weight])
            return result, dual, iteration, len(rows) - len(lines), worst
        for tag in new_tags:
            rows.append(integer_row(tag, lines, blocks) / ROW_SCALE)
        tags.extend(new_tags)
    raise RuntimeError("Outer approximation exceeded its iteration limit")


def certified_lower(dual, lines, blocks):
    # For feasible moments m, every row a has a.m >= 0. Thus c.m >=
    # (c - sum(lambda*a)).m when lambda >= 0. Minimize that residual
    # exactly on the unit box, with the constant moment fixed at one.
    denominator = ROW_SCALE * DUAL_SCALE
    residual = [int(c) * denominator for c in OBJECTIVE]
    for tag, weight in dual:
        assert weight >= 0
        for j, a in enumerate(integer_row(tag, lines, blocks)):
            residual[j] -= int(a) * weight
    return Fraction(residual[0] + sum(min(0, a) for a in residual[1:]), denominator)


def feasible_point(numerators, denominator, lines, blocks):
    if numerators[0] != denominator or not all(0 <= x <= denominator for x in numerators):
        return False
    nums = np.array(numerators, dtype=object)
    if min(lines @ nums) < 0:
        return False
    for block in blocks:
        matrix = sp.Matrix((block @ nums).tolist())
        for size in range(1, matrix.rows + 1):
            for subset in itertools.combinations(range(matrix.rows), size):
                if matrix.extract(subset, subset).det() < 0:
                    return False
    return True


def rational_feasible(moments, lines, blocks):
    denominator = 10**12
    nums = np.rint(moments * denominator).astype(int).tolist()
    if feasible_point(nums, denominator, lines, blocks):
        return nums, denominator
    # A small mixture with independent continuous uniforms moves slightly
    # inside all cones. Round, then check the resulting point exactly.
    uniform = np.array([np.prod([1 / (p + 1) for p in sp.Poly(m, *v).monoms()[0]])
                        for m in basis], dtype=float)
    denominator = 10**12
    for power in range(13, 1, -1):
        for multiplier in (1, 2, 5):
            alpha = multiplier * 10.0**(-power)
            mixed = (1 - alpha) * moments + alpha * uniform
            nums = np.rint(mixed * denominator).astype(int).tolist()
            if feasible_point(nums, denominator, lines, blocks):
                return nums, denominator
    raise RuntimeError("Could not certify a relaxation-feasible rational point")


def point_value(nums, denominator):
    return Fraction(sum(int(c) * x for c, x in zip(OBJECTIVE, nums)), denominator)


def canonical_reverse_side():
    # An auxiliary check: minimize on the part of the triangle model where
    # the thesis inequality is tight or violated. This is not a relaxation stage.
    lines, blocks = model("add_triangles")
    return np.vstack([lines, -row(etri1(*v))]), blocks


def verify_examples():
    lines, blocks = model("add_one_etri1")
    before = [16, 8, 8, 4, 8, 8, 3, 4, 4, 4]
    assert feasible_point(before, 16, lines, blocks)
    assert point_value(before, 16) == Fraction(-681, 4)
    a, b, c = v
    assert int(row(etri1(a,b,c)) @ before) == 12
    assert int(row(etri1(c,a,b)) @ before) == -1
    lines, blocks = model("add_all_etri1")
    after = [8, 2, 6, 2, 2, 6, 1, 1, 1, 2]
    assert feasible_point(after, 8, lines, blocks)
    assert point_value(after, 8) == Fraction(-639, 8) < Fraction(-10, 7)
    print("Checked both small rational points, including their exact objective values.")


def run():
    optimum, minimizer = exact(COEFF)
    exact_value = Fraction(str(optimum))
    report = {"stage_order": list(STAGES), "coefficients": COEFF,
              "moment_order": [str(m) for m in basis],
              "exact_minimum": str(optimum), "exact_minimizer": list(map(str, minimizer)),
              "eigenvalue_tolerance": EIGEN_TOL, "direction_scale": DIRECTION_SCALE,
              "dual_scale": DUAL_SCALE, "python": platform.python_version(),
              "scipy": scipy.__version__, "numpy": np.__version__, "sympy": sp.__version__,
              "stages": {}}
    rows = []
    for stage in STAGES:
        lines, blocks = model(stage)
        result, dual, iterations, cuts, worst = solve_outer(lines, blocks)
        lower = certified_lower(dual, lines, blocks)
        nums, denominator = rational_feasible(result.x, lines, blocks)
        upper = point_value(nums, denominator)
        assert lower <= upper <= exact_value
        report["stages"][stage] = {
            "linear_rows": len(lines), "psd_block_sizes": [len(b) for b in blocks],
            "lp_iterations": iterations, "added_eigenvector_cuts": cuts,
            "lp_objective": result.fun, "min_eigenvalue_at_lp_point": worst,
            "certified_lower": str(lower), "certified_upper": str(upper),
            "relaxation_point_numerators": nums, "relaxation_point_denominator": denominator,
            "dual_certificate": dual,
        }
        rows.append(dict(stage=stage, certified_minimum_rounded_3dp=f"{float(lower):.3f}",
                         raw_lp_objective=result.fun,
                         certified_lower=str(lower), certified_upper=str(upper),
                         gap_to_exact= float(exact_value) - result.fun,
                         iterations=iterations))
        assert f"{float(lower):.3f}" == f"{float(upper):.3f}"
        print(stage, result.fun, (float(lower), float(upper)), iterations, flush=True)
    lines, blocks = canonical_reverse_side()
    _, dual, _, _, _ = solve_outer(lines, blocks)
    lower = certified_lower(dual, lines, blocks)
    assert lower > -1
    report["reverse_side"] = {"certified_lower": str(lower), "dual_certificate": dual}
    verify_examples()
    (ROOT / "certificates.json").write_text(json.dumps(report, indent=2) + "\n")
    with (ROOT / "bounds.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def verify():
    report = json.loads((ROOT / "certificates.json").read_text())
    optimum, minimizer = exact(COEFF)
    assert str(optimum) == report["exact_minimum"] and list(map(str, minimizer)) == report["exact_minimizer"]
    assert report["stage_order"] == list(STAGES) and report["coefficients"] == COEFF
    lines, blocks = canonical_reverse_side()
    check = report["reverse_side"]
    lower = certified_lower(check["dual_certificate"], lines, blocks)
    assert lower > -1 and check["certified_lower"] == str(lower)
    verify_examples()
    print("Verified: the triangle and single-ETRI1 optima coincide for this objective.")
    for stage in STAGES:
        lines, blocks = model(stage)
        record = report["stages"][stage]
        lower = certified_lower(record["dual_certificate"], lines, blocks)
        nums, denom = record["relaxation_point_numerators"], record["relaxation_point_denominator"]
        assert feasible_point(nums, denom, lines, blocks)
        upper = point_value(nums, denom)
        assert str(lower) == record["certified_lower"] and str(upper) == record["certified_upper"]
        assert lower <= upper <= Fraction(str(optimum))
        # Print an outward-rounded interval while checking exact rationals above.
        scale = 10**9
        low_display = (lower * scale).__floor__() / scale
        high_display = (upper * scale).__ceil__() / scale
        print(f"{stage}: verified [{low_display:.9f}, {high_display:.9f}]")


if __name__ == "__main__":
    if sys.argv[1:] == ["--verify"]:
        verify()
    elif not sys.argv[1:]:
        run()
    else:
        raise SystemExit("Use experiment.py or experiment.py --verify")
