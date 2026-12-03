# Qutrit Energy Transport

Exact symbolic verification for *Exact ballistic energy transport and emergent XXZ dynamics in an integrable three-state chain* by Hanbing Liang and Fujun Liu.

## Installation and verification

The checks were run with Python 3.12.3 and SymPy 1.14.0. From the repository root, create a virtual environment and install the dependency.

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
```

Run the two main checks and the optional finite-chain calculations.

```sh
python verify_symbolic.py
python verify_transport.py
python verify_symbolic.py --small-l
```

Each command exits with status zero when its checks pass.

## What the programs verify

### Spectral matrix and current conservation

`verify_symbolic.py` checks the charge blocks of Sec. II and the polynomial spectral matrix of Appendix A. It checks regularity at `z = 1`, the trace-normalized additive derivative that recovers the bond Hamiltonian, and the second derivative and two-site operator that enter the local current-conservation identity. It verifies the 243 charge-compatible Yang–Baxter components by reducing their coefficients modulo the cyclotomic relation. The other 486 components vanish by charge conservation. It also checks the scalar unitarity identity on the positive real `z` axis, the site-dependent real-gauge transformation of Eq. (7) linking the charge-sector and real-gauge bonds, and the closing-bond `Z_3^L` twist of Sec. V.

### Energy transport

`verify_transport.py` constructs the real-gauge bond independently and checks the local energy and current contractions in Sec. III and Appendix B. It verifies the susceptibilities, the leading high-temperature thermal Drude coefficient, the constant and quadratic terms of the energy-correlation second moment, the positivity decomposition, the maximum in Fig. 1, and the clock-point normalization.

### Finite-chain effective Hamiltonians

The `--small-l` option checks the leading ground spaces, the first-order cancellation, and the two open-chain effective blocks for lengths 2, 3, and 4. For uniform real-gauge rings of lengths 3 and 4 it checks the all-active block, the supercharge correction and adjacent-length relation, and the real one-spectator bound. It also verifies the local three-site XXZ spectrum and the length-3 rank-one splitting.

## Scope

Appendix E describes the computational methods. The scripts check exact polynomial and finite-matrix identities. The article supplies the derivations for the thermodynamic and high-temperature limits and the effective-Hamiltonian arguments for general chain length in Appendices C and D.

## License and citation

The verification code is available under the [MIT License](LICENSE). Citation metadata is in [CITATION.cff](CITATION.cff).

## AI Use Disclosure

The authors directed this work. OpenAI Codex assisted with verification code, algebra and proofs, and manuscript preparation; Google Gemini assisted with revision review and manuscript editing. The authors are responsible for the code and the accompanying article.
