#!/usr/bin/env python3
"""Exact transport checks from the real density in Sec. II.

Run: python verify_transport.py
Requires SymPy. This script neither imports verify_symbolic.py nor reads files.
The coupling remains symbolic throughout; no floating-point samples are used.
These local identities support the transport derivation in Appendix B. They do
not replace the current-conservation proof or the thermodynamic-limit argument.
"""

from itertools import product

import sympy as sp


q = sp.symbols('q', real=True)
q_squared = q**2


def equal(actual, expected, label):
    residual = sp.cancel(actual - expected)
    if residual != 0:
        raise AssertionError(f'{label}: nonzero residual {residual}')


def contraction(left, right):
    """Normalized tr(left*right), without forming the matrix product."""
    if left.shape != right.shape or left.rows != left.cols:
        raise ValueError('Contractions require equal square matrix shapes')
    return sp.expand(sum(value * right[j, i]
                         for (i, j), value in left.todok().items()) / left.rows)


def real_density():
    """Transcribe v and M directly as two-site matrix elements."""
    diagonal = ((2*q_squared-2)/3, (1-q_squared)/3, (1-q_squared)/3)
    coefficients = ((q_squared-2, q, 2), (q, 2, q), (2, q, q_squared-2))
    h = sp.MutableSparseMatrix(9, 9, {})
    for a, b in product(range(3), repeat=2):
        h[3*a+b, 3*a+b] = diagonal[a] + diagonal[b]
    for a, b in product(range(3), repeat=2):
        row, column = 3*((a+1) % 3)+b, 3*a+(b+1) % 3
        h[row, column] += coefficients[a][b]
        h[column, row] += coefficients[a][b]
    return h


def main():
    identity = sp.eye(3)
    h = real_density()
    equal(sp.trace(h), 0, 'traceless density')
    h12 = sp.kronecker_product(h, identity)
    h23 = sp.kronecker_product(identity, h)
    current = sp.I * (h12*h23 - h23*h12)
    equal(sp.trace(current), 0, 'zero mean current')

    h_self = contraction(h, h)
    h_adjacent = contraction(h12, h23)
    j_self = contraction(current, current)
    j_adjacent = contraction(sp.kronecker_product(current, identity),
                             sp.kronecker_product(identity, current))
    equal(h_self, sp.Rational(4, 9)*(2*q_squared**2-4*q_squared+11), 'energy self contraction')
    equal(h_adjacent, sp.Rational(2, 9)*(q_squared-1)**2, 'adjacent energy contraction')
    equal(j_self, sp.Rational(4, 9)*(3*q_squared**4-16*q_squared**3+33*q_squared**2-30*q_squared+64),
          'current self contraction')
    equal(j_adjacent, sp.Rational(4, 9)*q_squared*(q_squared-4)*(q_squared-1)**2,
          'adjacent current contraction')
    # Separation two is the only further overlapping pair of three-site currents.
    identity2 = sp.eye(9)
    equal(contraction(sp.kronecker_product(current, identity2),
                      sp.kronecker_product(identity2, current)),
          0, 'current contraction at separation two')
    print('PASS exact energy and current contractions, including adjacent currents', flush=True)

    p_j = 5*q_squared**4-28*q_squared**3+51*q_squared**2-38*q_squared+64
    equal(6*(q**4 - 2*q**2 + 4)**2 - p_j,
          (q**2 - 1)**2*(q**4 + 6*q**2 + 32),
          'maximum of the normalized current variance (Fig. 1)')
    chi_e = h_self + 2*h_adjacent
    chi_j = j_self + 2*j_adjacent
    equal(chi_e, sp.Rational(4, 3)*(q_squared**2-2*q_squared+4), 'energy susceptibility')
    equal(chi_j, sp.Rational(4, 9)*p_j, 'current susceptibility')
    equal(chi_j/2, sp.Rational(2, 9)*p_j, 'leading thermal Drude coefficient')
    equal(2*h_adjacent/chi_e, (q_squared-1)**2/(3*(q_squared**2-2*q_squared+4)),
          'initial energy-correlation second moment')
    equal(chi_j/chi_e, p_j/(3*(q_squared**2-2*q_squared+4)), 'quadratic second-moment coefficient')
    print('PASS susceptibilities, leading thermal Drude weight and second-moment coefficients',
          flush=True)

    x = sp.symbols('x')
    positive = ((x-4)**2*(x**2+2*x+3)
                + 2*(x-1)**2*(2*x**2-7*x+8))
    equal(5*x**4-28*x**3+51*x**2-38*x+64, positive, 'positivity decomposition')
    equal(x**2+2*x+3, (x+1)**2+2, 'first positive quadratic')
    equal(2*x**2-7*x+8, 2*(x-sp.Rational(7, 4))**2+sp.Rational(15, 8),
          'second positive quadratic')
    equal(sp.gcd(x-4, x-1), 1, 'noncoincident zeros of the squared factors')
    # Strict positivity then follows analytically from the two positive constants.
    print('PASS exact positivity decomposition and its completed squares', flush=True)

    # At the nonchiral clock point, H_q=2 = -2 H_clock in the common basis.
    # Manna--Sreejith Eq. (22) at J=f=1 gives lim D_th/beta^2 = 3.
    clock_coefficient = sp.Rational(1, 2)*24/(5-1)
    equal((chi_j/2).subs(q, 2), (-2)**4*clock_coefficient,
          'clock-point energy normalization')
    equal((chi_j/2).subs(q, 2), 48, 'clock-point coefficient')
    print('PASS clock-point coefficient 48 = (-2)^4 * 3', flush=True)
    print('All exact transport checks passed.')


if __name__ == '__main__':
    main()
