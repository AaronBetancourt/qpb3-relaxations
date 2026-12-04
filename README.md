# Convex relaxations for three-variable box-constrained quadratic optimization

Computational companion to Aaron Betancourt’s UF undergraduate thesis.

All five runs minimize the same linear objective in the nine coordinates
`x1,x2,x3,X11,X22,X33,X12,X13,X23`. Its coefficient vector, in that order, is
`(2,140,4523,8,11,3500,2732,-4923,-5960)`. The problem is Example 3 of A. Khajavirad,
*Tight semidefinite programming relaxations for sparse box-constrained quadratic programs*.
The original box minimum is −10/7 at (1,0,2/35). The code checks this in rational
arithmetic using all 27 face patterns. See §5 of the thesis for the edge calculation.

## Running the comparison

From the repository root, use Python 3.12 in a virtual environment.

```sh
python -m pip install -r requirements.txt
python experiment.py --verify
python check_point.py
python timings.py
python experiment.py
```

The first Python command after installation verifies the saved certificates, both small
points, and the exact equality of the two middle bounds. The last command runs the
optimization again and writes a fresh bounds.csv and certificates.json. A solver license
is unnecessary. The original versions are recorded in certificates.json. Run with standard
Python (assertions enabled).

## Reproducing Table 1 and Section 5.3

The LP solver is HiGHS dual simplex via SciPy. Each run starts fresh. A negative
eigenvalue below −1e−9 triggers a cut in its rounded eigenvector direction.
The solve loop ends when all eigenvalues pass the tolerance. The rational
certificates verify the relaxation minima to the precision shown in the table.

| Run | Lower bound | Eigencuts added | LP solves | Thesis time (s) |
|---|---:|---:|---:|---:|
| Box products | −3109.000 | 0 | 1 | 0.0015 |
| Add PSD | −270.811 | 58 | 59 | 0.1095 |
| Add triangles | −173.927 | 56 | 56 | 0.1099 |
| Add one ETRI1 | −173.927 | 58 | 58 | 0.0990 |
| Complete ETRI1 | −90.657 | 49 | 50 | 0.0915 |

The times above are the original measurements. The timing script reports the
middle of five elapsed solve-loop times after one warm-up solve. Model setup
and rational verification are excluded. Times vary between machines and runs.

The point check evaluates the 24 ETRI1, 24 ETRI2 and 48 ETRI3 inequalities
using the paper’s integer scaling. The respective minimum slacks are 0, 1/8,
and 1/8. This checks a fixed point; the five optimization runs use only ETRI1.

## Reading the rows

The nine coordinates lie between zero and one. Every stage retains all earlier constraints.

1. **Box products.** For the three distinct pairs, impose the four McCormick inequalities on each product. For each diagonal, use the three linear bounds from the box: Xii ≥ 0, Xii ≥ 2xi−1, Xii ≤ xi. This gives 21 distinct linear rows plus the simple coordinate bounds.
2. **Add PSD.** The augmented matrix with first row (1,xᵀ) and lower block (x,X) must be positive semidefinite. For example, it implies Xii ≥ xi².
3. **Add triangles.** Impose the three distinguished-index inequalities and the symmetric fourth inequality. There are now 25 distinct linear rows.
4. **Add one ETRI1.** Add exactly the inequality with X11 from §3.3. Its left-hand side is h1 = 2x1+X11−2X12−2X13+X23.
5. **Complete ETRI1.** Add the other 23 type-1 inequalities. Permute the indices and optionally substitute 1−xi for each xi in the polynomial *before* lifting. The 24 distinct rows agree with Table 7 of Anstreicher and Puges. This gives 49 distinct linear rows and the same 4-by-4 PSD constraint.

Each model has a minimum. The CSV's certified minimum column is rounded to three decimal
places. The unrounded LP objectives are intermediate numerical approximations and need
not be monotone to their last decimal. For the exact enclosing intervals, see the
certified lower and upper columns or run the verifier.

## Two points to check by hand

The table gives the coordinates **before division** by the common denominator in the first column.

| denominator | x1 | x2 | x3 | X11 | X22 | X33 | X12 | X13 | X23 | lifted objective |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|16|8|8|4|8|8|3|4|4|4|−681/4|
|8|2|6|2|2|6|1|1|1|2|−639/8|

For the first point, try the two type-1 inequalities with distinguished variables 1 and 3.
The left sides are 3/4 and −1/16. Thus one test accepts the point and the other excludes it.

For the second, form X−xxᵀ. Multiplying by 16 gives the symmetric matrix with rows
(3,−1,1), (−1,3,1), (1,1,1). Its quadratic form is the sum of squares in §5.3. To
inspect every type-1 row and its exact slack at this point, run the following from
the experiment folder. The first coefficient of a row is the constant term.

```python
from fractions import Fraction
from model import model

triangles, _ = model("add_triangles")
final, _ = model("add_all_etri1")
type_one = sorted(set(map(tuple, final)) - set(map(tuple, triangles)))
point = [8, 2, 6, 2, 2, 6, 1, 1, 1, 2]
for row in type_one:
    print(row, Fraction(sum(int(a)*b for a, b in zip(row, point)), 8))
```

The second point satisfies every final constraint. Its value is −79.875, strictly below
the original minimum, so it is outside the hull. It is an easily checked feasible
point of the final model. The final model minimum is even lower, about −90.657.

## Why the single cut leaves the optimum exactly unchanged

The triangle model admits the first point above with objective −170.25. A separate
diagnostic solves on the part of the triangle model where h1 ≤ 0. Its certified lower
bound exceeds −1. Consequently every minimizer of the triangle model has h1 > 0 and
remains feasible after adding h1 ≥ 0. This establishes equality independently of any
rounding in the table. This diagnostic is separate from the five nested relaxations.

## How the numerical check works

For a PSD matrix M, every direction d gives a valid linear inequality dᵀMd ≥ 0.
The solver repeatedly adds violated inequalities of this form and resolves a linear
program. To certify a lower endpoint, the script combines valid rows with nonnegative
rational multipliers and bounds the leftover objective on the coordinate box.
To certify an upper endpoint for a relaxation, it constructs a feasible rational
point and checks every linear row and principal minor with exact arithmetic. The
intervals bound the *relaxation minima*. The exact feasible box solution independently
bounds the original problem.

Sources: [Khajavirad, Example 3](https://optimization-online.org/wp-content/uploads/2026/02/PaperRevision.pdf)
and [Anstreicher–Puges, equations (7), (12), (13) and Tables 7–9](https://optimization-online.org/wp-content/uploads/2025/01/QPB3.pdf).
