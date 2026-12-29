---
name: lattice-cryptanalysis
description: "General lattice-reduction workflows for CTF cryptography using fpylll and sympy (no SageMath): HNP/Kannan embedding, simultaneous Diophantine approximation (BKZ), orthogonal lattices, and univariate Coppersmith."
metadata:
  category: "crypto"
  keywords: "[\"lattice\", \"LLL\", \"BKZ\", \"fpylll\", \"HNP\", \"Hidden Number Problem\", \"Kannan embedding\", \"biased nonce\", \"truncated LCG\", \"simultaneous Diophantine approximation\", \"orthogonal lattice\", \"Coppersmith\", \"Howgrave-Graham\", \"small roots\", \"implicit factorization\", \"perturbed semiprime\", \"quadratic form\", \"lattice cryptanalysis\", \"lattice reduction\", \"simultaneous approximation\", \"biased random numbers\"]"
  source: "{\"type\":\"curated_writeup\",\"reference\":\"General CTF lattice-cryptanalysis patterns (fpylll + sympy)\"}"
  resources: "[\"references/fpylll-patterns.md\"]"
---

# Lattice Cryptanalysis (fpylll + SymPy)

## Prerequisites

- Sandbox pre-installs Python 3 with `fpylll`, `cysignals`, `sympy`, `gmpy2`, and `pycryptodome` (**no SageMath**).
- Always model the exact algebraic relation first and verify bit-length margins (Gaussian heuristic vs target vector norm) before running large reductions.
- Keep all post-reduction algebra (rounding, linear solving, gcd, polynomial factoring) in exact integer or rational arithmetic (`int`, `Fraction`, `sympy.QQ`/`ZZ`).

## Workflow

### 1. Pick the right lattice primitive

| Observed structure | Recommended primitive | Notes |
| --- | --- | --- |
| Linear modular relations with small unknown(s), e.g. biased ECDSA/DSA nonces ($k_i < B$), truncated LCG states, or $a_i x + b_i \equiv e_i \pmod q$ | **HNP / Kannan Embedding** (`LLL`) | Scale columns to balance residual $\sim B$ with modulus $q$; clear denominators into an integer matrix (`IntegerMatrix`). |
| Many public numbers $T_i$ that are noisy low-rank linear combinations of hidden small integers (e.g. $N_i=(p+r_i)(q+s_i)$ with both $p,q$ perturbed, or Approximate GCD) | **Simultaneous Diophantine Approximation (SDA + `BKZ`)** | Prefer SDA + `BKZ` over high-dimensional orthogonal-lattice nullspaces in pure Python: directly extracts independent integer coordinates $(Z_i, W_i)$ without slow 100×100 rational kernels or Coppersmith. |
| Small-to-moderate dimension ($m \le 40$) linear subspace hidden inside noisy vectors | **Orthogonal Lattice** (`LLL`) | Add a heavily weighted $\sum u_i = 0$ column when offsets are non-negative (implicit de-meaning). For $m \gtrsim 60$, **never** call dense `sympy.Matrix.nullspace()` (times out); prefer SDA/BKZ or modular/DomainMatrix elimination. |
| Univariate polynomial $f(x) \equiv 0 \pmod{p}$ with unknown divisor $p \mid n$ ($p \ge n^\beta$) and small root $|x_0| < X < n^{\beta^2}$ | **Univariate Coppersmith / Howgrave-Graham** (`LLL`) | For balanced primes where the smaller prime can dip slightly below $n^{0.5}$, use $\beta \approx 0.45$ instead of $0.5$. |

### 2. Boost signal-to-noise before reducing

- **Sample selection**: When thousands of positive-offset samples are available near the asymptotic threshold (e.g. $k \approx b/3$), sort by smallest magnitude ($\Delta_i = N_i - n$) and take the smallest $m \approx 80\text{–}100$ samples. Keeping fraction $f = m/M$ shrinks effective offset width by $\sim \frac{1}{2}\log_2(1/f)$ bits.
- **Quadratic bias subtraction (for SDA)**: When $\Delta_i = q r_i + p s_i + r_i s_i$ with $r_i, s_i \ge 0$, subtract the expected quadratic term $T_i = \Delta_i - \lfloor \Delta_i^2 / (6n) \rfloor$ **only** when building the approximation lattice; always fit and verify final equations against the exact original $\Delta_i$.
- **Exact balancing**: Scale every coordinate block to comparable bit-length so neither the multiplier column nor the residual columns dominate the Euclidean norm.

### 3. Reduction & extraction discipline

1. Use `fpylll.IntegerMatrix` with `LLL.reduction(B)` first; if default `double` precision overflows on large (>64-bit) entries or stalls, pass `float_type="mpfr", precision=192` (or `256`–`512`).
2. For harder lattices (dimension $\ge 60$ or tight margins), follow LLL with `BKZ.reduction(B, BKZ.Param(block_size=22, max_loops=5), float_type="mpfr", precision=192)` and step block size up (22 → 28 → 32) only if needed.
3. Rank candidate short rows by **actual problem metric** (e.g., exact rounding distance $\max_i |h T_i / T_0 - \mathrm{round}(h T_i / T_0)| < 0.5$ or exact residual), not blindly by raw row index.
4. Load `references/fpylll-patterns.md` when you need concrete Python templates for HNP, SDA+BKZ, exact `QQ` fitting, bivariate factoring, or univariate Coppersmith.

## Verification & Failure Handling

- **Mandatory exact checks**: Never trust a lattice row without verifying the underlying algebraic identity on **all** selected (and held-out) samples with **zero error**, verifying `1 < p < n and n % p == 0`, and checking RSA re-encryption `pow(m, e, n) == c` or the challenge's fingerprint/oracle.
- **Common failure modes**:
  - `sympy.Matrix.nullspace()` hangs on large (~100×100) integer matrices → switch to SDA+BKZ (small 5×5 solve) or `sympy.polys.matrices.DomainMatrix` / modular elimination.
  - Standard 1-factor May-Ritzenthaler implicit factorization returns no factors → check whether **both** primes are perturbed ($N_i = (p+r_i)(q+s_i)$); if so, read case `perturbed-semiprime-lattice`.
  - `fpylll` precision errors (`InfiniteLoop` / `MathError`) → retry with `float_type="mpfr"` and higher `precision`, or rescale rows so entry bit-lengths are balanced.
  - Always save the final working solver to `/work/solve.py` and run `python3 /work/solve.py` standalone once verified.
