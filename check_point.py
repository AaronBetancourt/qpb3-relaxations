"""Exact ETRI slack checks for the point in Section 5.3."""
from fractions import Fraction
from itertools import permutations, product
from model import etri1, row, v


def etri2(a, b, c):
    return 4*a + 4*a**2 - 4*a*b - 4*a*c + b*c


def etri3(a, b, c):
    return 4*a + 4*a**2 - 8*a*b - 4*a*c + b**2 + 3*b*c


def family_rows(polynomial):
    rows = set()
    for flips in product((False, True), repeat=3):
        switched = [1-x if flip else x for x, flip in zip(v, flips)]
        for order in permutations(switched):
            rows.add(tuple(row(polynomial(*order))))
    return rows


if __name__ == "__main__":
    point = (8, 2, 6, 2, 2, 6, 1, 1, 1, 2)
    for polynomial, count, minimum in (
        (etri1, 24, 0), (etri2, 24, Fraction(1, 8)), (etri3, 48, Fraction(1, 8))
    ):
        rows = family_rows(polynomial)
        slacks = [Fraction(sum(int(a)*b for a, b in zip(coefficients, point)), 8)
                  for coefficients in rows]
        assert len(rows) == count and min(slacks) == minimum
        print(f"{polynomial.__name__.upper()}: {count} inequalities, minimum slack {min(slacks)}")
