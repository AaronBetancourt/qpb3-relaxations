"""Three-variable box lifts in the order 1,x1,x2,x3,X11,X22,X33,X12,X13,X23."""
import itertools as it

import numpy as np
import sympy as sp

v = sp.symbols("x1 x2 x3")
one = sp.Integer(1)
pairs = list(it.combinations(range(3), 2))
basis = [one, *v, *(x**2 for x in v), *(v[i] * v[j] for i, j in pairs)]
indices = {sp.Poly(m, *v).monoms()[0]: i for i, m in enumerate(basis)}
STAGES = ("box_products", "add_psd", "add_triangles", "add_one_etri1", "add_all_etri1")


def row(polynomial):
    coefficients = np.zeros(len(basis), dtype=np.int64)
    for powers, coefficient in sp.Poly(polynomial, *v).terms():
        coefficients[indices[powers]] = int(coefficient)
    return coefficients


def etri1(a, b, c):
    return 2*a + a**2 - 2*a*b - 2*a*c + b*c


def model(stage):
    level = STAGES.index(stage)
    lines = set()
    def line(polynomial):
        lines.add(tuple(row(polynomial)))

    # McCormick envelopes off the diagonal and box-product bounds on each square.
    for i,j in it.combinations_with_replacement(range(3), 2):
        for a,b in it.product([v[i],1-v[i]], [v[j],1-v[j]]):
            line(a*b)
    assert len(lines) == 21
    blocks = []
    if level >= 1:
        u = (one, *v)
        blocks = [np.array([[row(a*b) for b in u] for a in u])]
    if level >= 2:
        for a,b,c in it.permutations(v):
            line(a - a*b - a*c + b*c)
        line(1 - sum(v) + sum(v[i]*v[j] for i,j in pairs))
        assert len(lines) == 25
    if level >= 3:
        line(etri1(*v))
    if level >= 4:
        for bits in it.product([False, True], repeat=3):
            switched = [1-x if flip else x for x, flip in zip(v,bits)]
            for a,b,c in it.permutations(switched):
                line(etri1(a,b,c))
        assert len(lines) == 25 + 24
    return np.asarray(sorted(lines), dtype=np.int64), blocks


def exact(coefficients):
    """For this objective every nonempty free-coordinate Hessian is nonsingular."""
    objective = sum(c*m for c,m in zip(coefficients, basis[1:]))
    candidates = []
    for face in it.product([0, 1, None], repeat=3):
        fixed = {x:t for x,t in zip(v,face) if t is not None}
        free = [x for x in v if x not in fixed]
        if free:
            restriction = objective.subs(fixed)
            hessian, rhs = sp.linear_eq_to_matrix([restriction.diff(x) for x in free],free)
            if not hessian.det():
                raise ValueError("Face enumeration here requires nonsingular free Hessians")
            point = hessian.inv()*rhs
            if not all(0 <= t <= 1 for t in point):
                continue
            fixed.update(zip(free,point))
        candidates.append((objective.subs(fixed), tuple(fixed[x] for x in v)))
    return min(candidates)
