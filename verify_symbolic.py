#!/usr/bin/env python3
"""Exact checks of the displayed R-matrix and finite effective Hamiltonians.

Run: python verify_symbolic.py [--small-l]
Requires SymPy. No research archive, saved matrices, or numerical data are read.
Polynomial checks use Q[q,z,w,omega]/(omega**2+omega+1), not spectral-parameter samples.
The optional finite-chain checks use exact rational arithmetic at L=2,3,4
(open) and L=3,4 (periodic blocks, adjacent-length relation and spectator
operator bound in the uniform real gauge). They also check the local
three-site XXZ spectrum used in the low-energy protection proof.
These finite checks supplement the analytic all-length proofs in the paper.
"""

import argparse
from itertools import product

import sympy as sp
from sympy.polys.rings import ring

q, z, w, omega = sp.symbols('q z w omega')
cyclotomic = sp.Poly(omega**2 + omega + 1, omega)
SECTORS = ((0, 5, 7), (1, 3, 8), (2, 4, 6))


def reduce_omega(expr):
    return sp.Poly(sp.expand(expr), omega).rem(cyclotomic).as_expr().expand()


def zero(matrix, label, reducer=sp.cancel):
    for index, entry in enumerate(matrix):
        if reducer(entry) != 0:
            raise AssertionError(f'{label}: nonzero entry {index}: {entry}')


def assemble(blocks):
    result = sp.zeros(9)
    for sector, block in zip(SECTORS, blocks):
        for i, row in enumerate(sector):
            for j, column in enumerate(sector):
                result[row, column] = block[i, j]
    return result


def density():
    """Charge blocks in Sec. II, embedded in the lexicographic basis."""
    a = (q**2 - 1) / 3
    return assemble((
        sp.Matrix([[4*a, 2, 2*omega**2], [2, -2*a, 2*omega**2],
                   [2*omega, 2*omega, -2*a]]),
        sp.Matrix([[a, (q**2-2)*omega**2, q], [(q**2-2)*omega, a, q*omega],
                   [q, q*omega**2, -2*a]]),
        sp.Matrix([[a, q*omega, (q**2-2)*omega], [q*omega**2, -2*a, q],
                   [(q**2-2)*omega**2, q, a]]),
    )).applyfunc(reduce_omega)


def r_matrix():
    """Appendix A, including the three displayed changes of basis."""
    kappa = 1 + 2*omega
    a = (z-1)**2 * (z**2-z+1)
    n = z**4 - 8*z**2 + 1 - q**2*a
    f = z*(z**2-1)
    k = (z**2-1)*(q**2*(z**2-z+1)-(z**2+1))
    a0 = sp.Matrix([[-(kappa*k+n)/6, -2*kappa*f/3],
                    [-kappa*f/3, (kappa*k-n)/6]])
    alpha = -omega*(z+omega**2)*(z-omega)*(q**2*(z**2+(omega-1)*z-omega)-z**2+omega)/3
    beta = (1-omega)*q*z*(z-1)*(z+omega**2)/3
    delta = -(z+omega**2)*(z-omega**2)*(q**2*(z**2+(omega**2-1)*z-omega**2)
                               -z**2+omega**2)/3
    a1 = sp.Matrix([[alpha, beta], [2*beta, delta]])
    phi = q**2*(z**2+omega**2*z+omega)-z**2+2*omega**2*z-omega
    c0 = omega**2*(z+omega**2)**2*phi/3
    c1 = omega*(z+omega**2)*(z+omega)*phi/3
    bases = (
        sp.Matrix([[1, 0, 0], [0, 1, -omega**2], [0, omega, 1]]),
        sp.Matrix([[1, 0, -omega**2], [omega, 0, 1], [0, 1, 0]]),
        sp.Matrix([[1, 0, -omega], [0, 1, 0], [omega**2, 0, 1]]),
    )
    a2 = sp.diag(omega, 1)*a1*sp.diag(omega**2, 1)
    blocks = []
    for basis, active, scalar in zip(bases, (a0, a1, a2), (c0, c1, c1)):
        inverse = basis.adjugate()*sp.invert(basis.det(), cyclotomic.as_expr(), omega)
        blocks.append((basis*sp.diag(active, scalar)*inverse).applyfunc(reduce_omega))
    return assemble(blocks)


def check_r():
    r = r_matrix()
    zero(r.subs(z, 1)-sp.eye(9), 'R(1)=I', reduce_omega)
    derivative = r.diff(z).subs(z, 1)
    # z=exp(i*sqrt(3)*u) and trace normalization are essential here.
    normalized = (1+2*omega)*(derivative-sp.trace(derivative)*sp.eye(9)/9)
    zero(normalized-density(), 'check R derivative at u=0', reduce_omega)
    print('PASS regularity and trace-normalized Hamiltonian derivative', flush=True)

    # Differentiate R(exp(kappa*u)), then divide its Taylor series by tr(R)/9.
    kappa = 1 + 2*omega
    raw1 = kappa*derivative
    raw2 = kappa**2*(r.diff(z)+r.diff(z, 2)).subs(z, 1)
    raw3 = kappa**3*(r.diff(z)+3*r.diff(z, 2)+r.diff(z, 3)).subs(z, 1)
    s1, s2, s3 = (reduce_omega(sp.trace(item)/9)
                  for item in (raw1, raw2, raw3))
    r2 = (raw2-2*s1*raw1+(2*s1**2-s2)*sp.eye(9)).applyfunc(reduce_omega)
    r3 = (raw3-3*s1*raw2+(6*s1**2-3*s2)*raw1
          +(-6*s1**3+6*s1*s2-s3)*sp.eye(9)).applyfunc(reduce_omega)
    h = density()
    h2 = (h*h).applyfunc(reduce_omega)
    zero(r2-h2+sp.trace(h2)*sp.eye(9)/9, 'second derivative', reduce_omega)
    witness = (r3-h2*h+sp.trace(h2)*h/3).applyfunc(reduce_omega)
    h12, h23 = sp.kronecker_product(h, sp.eye(3)), sp.kronecker_product(sp.eye(3), h)
    inner = (h12*h23-h23*h12).applyfunc(reduce_omega)
    nested = (h12+h23)*inner-inner*(h12+h23)
    zero(nested-sp.kronecker_product(sp.eye(3), witness)
         +sp.kronecker_product(witness, sp.eye(3)),
         'local commutator from the Reshetikhin condition', reduce_omega)
    print('PASS second derivative and two-site operator Y(q) for energy-current conservation', flush=True)

    # Replace the real-axis conjugate of the cyclotomic root by omega**2.
    unitary_polynomial = (
        (q**2 - 1)**2 * (z**4 + 1)
        - (q**2 - 1) * (q**2 + 2) * (z**3 + z)
        + 3 * (2*q**2 + 1) * z**2
    )
    norm_factor = (z**2 - z + 1)**2 * unitary_polynomial / 9
    adjoint = r.subs(omega, omega**2).T
    zero(adjoint*r - norm_factor*sp.eye(9), 'scalar unitarity', reduce_omega)
    print('PASS scalar unitarity on the real z axis', flush=True)

    polynomials, _, _, _, Omega = ring('q,z,w,omega', sp.QQ)
    modulus = Omega**2 + Omega + 1
    weights = [dict() for _ in range(3)]
    for row in range(9):
        for column in range(9):
            entry = r[row, column]
            if not entry:
                continue
            if (row//3+row%3-column//3-column%3) % 3:
                raise AssertionError('R does not preserve the displayed charge')
            for table, spectral in zip(weights, (z, w, z*w)):
                table[row, column] = polynomials.from_expr(entry.subs(z, spectral))
    rz, rw, rzw = weights

    def weight(table, a, b, c, d):
        return table.get((3*c+d, 3*a+b), polynomials.zero)

    checked = 0
    for a, b, c, d, f, g in product(range(3), repeat=6):
        if (a+b+c-d-f-g) % 3:
            continue  # Both sides vanish by the checked charge selection rule.
        residual = polynomials.zero
        for rindex in range(3):
            s = (a+b-rindex) % 3
            k = (a+b+c-g-rindex) % 3
            residual += (weight(rw, a, b, rindex, s)
                         * weight(rzw, s, c, k, g)
                         * weight(rz, rindex, k, d, f))
            s = (b+c-rindex) % 3
            k = (a+rindex-d) % 3
            residual -= (weight(rz, b, c, rindex, s)
                         * weight(rzw, a, rindex, d, k)
                         * weight(rw, k, s, f, g))
        if residual.rem(modulus):
            raise AssertionError(f'YBE component {(a, b, c, d, f, g)} is nonzero')
        checked += 1
    print(f'PASS all {checked} charge-compatible YBE polynomial components; '
          'all other components vanish by charge conservation', flush=True)


def real_coefficients():
    """Independent transcription of the real density v and M in Sec. II."""
    v = (q**2-1)*sp.diag(2, -1, -1)/3
    h = sp.kronecker_product(v, sp.eye(3))+sp.kronecker_product(sp.eye(3), v)
    n = sp.Matrix([[q**2-2, q, 2], [q, 2, q], [2, q, q**2-2]])
    steps = []
    for i in range(3):
        step = sp.zeros(3)
        step[(i+1) % 3, i] = 1
        steps.append(step)
    for i, j in product(range(3), repeat=2):
        h += n[i, j]*(sp.kronecker_product(steps[i], steps[j].T)
                      + sp.kronecker_product(steps[i].T, steps[j]))
    return tuple(h.applyfunc(lambda entry: sp.expand(entry).coeff(q, k))
                 for k in (0, 1, 2))


def check_real_gauge():
    """Verify Eq. (7) real-gauge map and Sec. V closing-bond Z_3^L twist."""
    h_charge = density()
    h0, h1, h2 = real_coefficients()
    h_real = (h0 + q*h1 + q**2*h2).applyfunc(sp.expand)
    z3 = sp.diag(1, omega, omega**2)
    z3_inv = sp.diag(1, omega**2, omega)
    u_loc = sp.diag(1, 1, omega)
    u_loc_inv = sp.diag(1, 1, omega**2)
    for j in range(3):
        gj = (z3**j * u_loc).applyfunc(reduce_omega)
        gj1 = (z3**(j+1) * u_loc).applyfunc(reduce_omega)
        gj_dag = (u_loc_inv * z3_inv**j).applyfunc(reduce_omega)
        gj1_dag = (u_loc_inv * z3_inv**(j+1)).applyfunc(reduce_omega)
        g = sp.kronecker_product(gj, gj1)
        g_dag = sp.kronecker_product(gj_dag, gj1_dag)
        zero((g*h_charge*g_dag - h_real).applyfunc(reduce_omega),
             f'Eq. (7) real-gauge transform at j={j}', reduce_omega)
    for length in (3, 4, 5):
        gl = (z3**length * u_loc).applyfunc(reduce_omega)
        g1 = (z3 * u_loc).applyfunc(reduce_omega)
        gl_dag = (u_loc_inv * z3_inv**length).applyfunc(reduce_omega)
        g1_dag = (u_loc_inv * z3_inv).applyfunc(reduce_omega)
        g_close = sp.kronecker_product(gl, g1)
        g_close_dag = sp.kronecker_product(gl_dag, g1_dag)
        pulled_back = (g_close_dag*h_real*g_close).applyfunc(reduce_omega)
        twist = sp.kronecker_product(sp.eye(3), (z3**length).applyfunc(reduce_omega))
        twist_dag = sp.kronecker_product(sp.eye(3), (z3_inv**length).applyfunc(reduce_omega))
        expected = (twist*h_charge*twist_dag).applyfunc(reduce_omega)
        zero(pulled_back - expected,
             f'Sec. V closing-bond Z_3^L twist at L={length}', reduce_omega)
    print('PASS real-gauge transformation Eq. (7) and Sec. V closing-bond Z_3^L twist',
          flush=True)


def word_index(word, local):
    index = 0
    for letter in word:
        index = local*index+letter
    return index


def chain(local_h, length, local, periodic=False):
    result = sp.zeros(local**length)
    for column, word in enumerate(product(range(local), repeat=length)):
        for j in range(length if periodic else length-1):
            k = (j+1) % length
            source = local*word[j]+word[k]
            for target in range(local**2):
                value = local_h[target, source]
                if value:
                    output = list(word)
                    output[j], output[k] = divmod(target, local)
                    result[word_index(output, local), column] += value
    return result


def active_basis(length):
    result = sp.zeros(3**length, 2**length)
    for column, word in enumerate(product((1, 2), repeat=length)):
        result[word_index(word, 3), column] = 1
    return result


def xxz(length, periodic=False):
    h = sp.Matrix([[-sp.Rational(1, 3), 0, 0, 0],
                   [0, sp.Rational(2, 3), 2, 0],
                   [0, 2, sp.Rational(2, 3), 0],
                   [0, 0, 0, -sp.Rational(1, 3)]])
    return chain(h, length, 2, periodic)


def translation(length):
    result = sp.zeros(2**length)
    for column, word in enumerate(product((0, 1), repeat=length)):
        result[word_index(word[-1:]+word[:-1], 2), column] = 1
    return result


def signed_supercharge(n):
    """Signed matching of Sec. V, with sqrt(n/(2(n+1))) removed."""
    # Active bits 0 and 1 encode up and down, i.e., qutrit colors 1 and 2.
    shift = translation(n)
    projector = sum(((-1)**((n+1)*j)*shift**j for j in range(n)),
                    sp.zeros(2**n))/n
    insertions = []
    for j in range(n):
        insertion = sp.zeros(2**(n+1), 2**n)
        for column, word in enumerate(product((0, 1), repeat=n)):
            output = word[:j]+(1-word[j], 1-word[j])+word[j+1:]
            insertion[word_index(output, 2), column] = (-1)**j
        insertions.append(insertion)
    boundary = -translation(n+1).T*insertions[0]*shift
    signed = (boundary+sum(insertions, sp.zeros(2**(n+1), 2**n)))*projector
    return signed


def supercharge_square(n):
    """Compute Q_n Q_n^dagger with rational matrices, Appendix D conventions."""
    signed = signed_supercharge(n)
    # Local 1/sqrt(2) and overall sqrt(n/(n+1)) were removed above.
    return sp.Rational(n, 2*(n+1))*signed*signed.T


def check_l3_degeneracy():
    k = xxz(3, True)
    correction = supercharge_square(2)
    difference = sp.zeros(8, 1)
    difference[0], difference[7] = 1, -1
    zero(correction-sp.Rational(3, 2)*difference*difference.T,
         'L=3 rank-one supercharge splitting')
    if k.eigenvals() != {-1: 6, 5: 2}:
        raise AssertionError('L=3 XXZ eigenvalues and multiplicities')
    if (k+correction).eigenvals() != {-1: 5, 2: 1, 5: 2}:
        raise AssertionError('L=3 effective eigenvalues and multiplicities')
    print('PASS L=3 rank-one splitting and ground degeneracies 6 and 5', flush=True)


def check_small_l():
    check_l3_degeneracy()
    spectral = sp.symbols('spectral')
    expected = ((spectral+sp.Rational(2, 3))**2
                *(spectral-sp.Rational(1, 3))**2
                *(spectral**2-sp.Rational(5, 3)*spectral-sp.Rational(68, 9))**2)
    if sp.expand(xxz(3).charpoly(spectral).as_expr()-expected) != 0:
        raise AssertionError('three-site XXZ spectrum used in the uniform energy bound')
    print('PASS exact three-site spectrum for the protected energy interval', flush=True)
    coefficients = real_coefficients()
    for length in (2, 3, 4):
        h0, h1, h2 = (chain(h, length, 3) for h in coefficients)
        a = h2+sp.Rational(2*(length-1), 3)*sp.eye(3**length)
        b0 = active_basis(length)
        b1 = sp.zeros(3**length, 2**(length-1))
        for column, word in enumerate(product((1, 2), repeat=length-1)):
            for p in range(length):
                b1[word_index(word[:p]+(0,)+word[p:], 3), column] = (-1)**p
        projector = b0*b0.T+b1*b1.T/length
        zero(a*projector, 'open leading ground space')
        if a.rank() != 3**length-3*2**(length-1):
            raise AssertionError('open ground-space dimension')
        zero(projector*h1*projector, 'vanishing first-order splitting')
        inverse = (a+projector).inv()-projector
        effective = h0-h1*inverse*h1
        zero(b0.T*effective*b0-xxz(length), 'open all-active block')
        n = length-1
        expected = sp.Rational(10*n, 3*(n+1))*sp.eye(2**n)+sp.Rational(n, n+1)*xxz(n)
        zero(b1.T*effective*b1/length-expected, 'open one-spectator block')
        zero(b0.T*effective*b1, 'open inter-block mixing')
        print(f'PASS exact open-chain effective blocks at L={length}', flush=True)

    for length in (3, 4):
        h0, h1, h2 = (chain(h, length, 3, True) for h in coefficients)
        b0 = active_basis(length)
        positions = [i for i, word in enumerate(product(range(3), repeat=length))
                     if word.count(0) == 1]
        a = (h2+sp.Rational(2*length, 3)*sp.eye(3**length)).extract(positions, positions)
        null = a.nullspace()
        projector = sp.zeros(a.rows)
        if null:
            basis = sp.Matrix.hstack(*null)
            projector = basis*(basis.T*basis).inv()*basis.T
        inverse = (a+projector).inv()-projector
        source = (h1*b0).extract(positions, range(b0.cols))
        zero(projector*source, 'periodic source orthogonal to zero modes')
        effective = b0.T*h0*b0-source.T*inverse*source
        correction = sp.Rational(2, length-1)*supercharge_square(length-1)
        k = xxz(length, True)
        zero(effective-k-correction, 'periodic all-active supercharge correction')
        zero(k*correction-correction*k, 'periodic commutation')
        print(f'PASS exact periodic all-active block and commutation at L={length}', flush=True)

        n = length-1
        signed = signed_supercharge(n)
        zero(k*signed-signed*(xxz(n, True)+sp.Rational(5, 3)*sp.eye(2**n)),
             'adjacent-length XXZ intertwining')
        shift = translation(n)
        momentum = sum(((-1)**((n+1)*j)*shift**j for j in range(n)), sp.zeros(2**n))/n
        insertion = sp.zeros(3**length, 2**n)
        for column, word in enumerate(product((1, 2), repeat=n)):
            for position in range(length):
                insertion[word_index(word[:position]+(0,)+word[position:], 3), column] = (-1)**position
        embedded = insertion*momentum
        leading = h2+sp.Rational(2*length, 3)*sp.eye(3**length)
        zero(leading*embedded, 'periodic spectator ground-space embedding')
        zero(b0.T*h1*embedded, 'vanishing periodic spectator annihilation')
        positions2 = [i for i, word in enumerate(product(range(3), repeat=length))
                      if word.count(0) == 2]
        leading2 = leading.extract(positions2, positions2)
        source2 = (h1*embedded).extract(positions2, range(2**n))
        block1 = (embedded.T*h0*embedded-source2.T*leading2.inv()*source2)/length
        lower = (sp.Rational(10, 3)*momentum
                 +sp.Rational(n-1, n)*momentum*xxz(n, True)*momentum)
        if (block1-lower).is_positive_semidefinite is not True:
            raise AssertionError('periodic spectator operator lower bound')
        print(f'PASS adjacent-length relation and spectator operator bound at L={length}',
              flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--small-l', action='store_true', help='also check finite effective blocks')
    arguments = parser.parse_args()
    check_r()
    check_real_gauge()
    if arguments.small_l:
        check_small_l()
    print('All requested exact checks passed.')
