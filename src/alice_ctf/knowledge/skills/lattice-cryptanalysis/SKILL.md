---
name: lattice-cryptanalysis
description: "General lattice-reduction workflows for CTF cryptography using fpylll, flatter, python-flint, and SageMath: HNP/Kannan embedding, simultaneous Diophantine approximation (BKZ), orthogonal lattices, and univariate/multivariate Coppersmith."
metadata:
  category: "crypto"
  keywords: "[\"lattice\", \"LLL\", \"BKZ\", \"fpylll\", \"flatter\", \"HNP\", \"Hidden Number Problem\", \"Kannan embedding\", \"biased nonce\", \"truncated LCG\", \"nested LCG\", \"cascaded LCG\", \"truncated LFSR\", \"linear recurrence\", \"unknown modulus\", \"resultant\", \"self-XOR LCG\", \"rotated LCG\", \"2-adic lifting\", \"simultaneous Diophantine approximation\", \"orthogonal lattice\", \"Coppersmith\", \"conjugate Coppersmith\", \"ap+bq\", \"Howgrave-Graham\", \"small roots\", \"implicit factorization\", \"perturbed semiprime\", \"quadratic form\", \"lattice cryptanalysis\", \"lattice reduction\", \"simultaneous approximation\", \"biased random numbers\"]"
  source: "{\"type\":\"curated_writeup\",\"reference\":\"General CTF lattice-cryptanalysis patterns (fpylll + flatter + python-flint + SageMath)\"}"
  resources: "[\"references/fpylll-patterns.md\", \"references/truncated-recurrence.md\", \"references/lcg-2adic-lattice.md\", \"references/multivariate-coppersmith-flatter.md\"]"
---

# Lattice Cryptanalysis (`fpylll` + `flatter` + `python-flint` + `sage`)

## Prerequisites

- The `crypto` sandbox pre-installs Python 3 with `fpylll`, `cysignals`, `sympy`, `numpy`, `python-flint`, `gmpy2`, `pycryptodome`, the **`flatter`** CLI (`/usr/local/bin/flatter`) for fast large-dimension lattice reduction, **`msolve`**, and **`sage`** (SageMath 10.x, with **`cuso`** for automated multivariate Coppersmith, plus `pwntools`, `pycryptodome`, `z3`, `python-flint`). Note: invoke Sage scripts via `sage script.py` / `sage -c '...'` or `/opt/sage/envs/sage/bin/python` (Sage 10.10 does not have a `sage -python` flag).
- Use `flatter` / `fpylll` / `python-flint` when pure speed and low startup overhead matter (e.g., high-dimensional LLL/BKZ or fast modular linear algebra), and use `sage` / `cuso` when built-in algebra (`cuso.find_small_roots`, `small_roots`, `GF(p^k)`, elliptic curves, number fields, Gröbner bases) saves implementation time.
- Always model the exact algebraic relation first and verify bit-length margins (Gaussian heuristic vs target vector norm) before running large reductions.
- Keep all post-reduction algebra (rounding, linear solving, gcd, polynomial factoring) in exact integer or rational arithmetic (`int`, `Fraction`, `sympy.QQ`/`ZZ`).

## Workflow

### 1. Pick the right lattice primitive

| Observed structure | Recommended primitive | Notes |
| --- | --- | --- |
| Linear modular relations with small unknown(s), e.g. biased ECDSA/DSA nonces ($k_i < B$), truncated LCG states, or $a_i x + b_i \equiv e_i \pmod q$ | **HNP / Kannan Embedding** (`LLL`) — OR **Exact Interval Shrinking** if multipliers $a_i$ are attacker-chosen! | When you control the multipliers $m_i$ in a noisy oracle $z_i = m_i \delta + e_i \pmod q$ (even behind a filter like $|m_i| \ge q/8$), smuggle odd $c_i = 4^i + 1$ via $m_i = (q+c_i)/2$ and shrink intervals in milliseconds instead of running BKZ (see case `noisy-linear-oracle-interval-shrinking`). |
| Truncated elliptic-curve walk coordinates $x(P_0 + iG) - r_i$ ($|r_i| \le \Delta$) | **Symmetric EC Addition XHS22 Lattice + `flatter` + 2-adic Beam Search** | Read case `ec-truncated-lcg-xhs22-beam`: pair $P_{c \pm m}$ around center $P_c$ so $n$ equations have only $n+1$ unknowns $(r_c, y_1 \dots y_n)$. |
| Many public numbers $T_i$ that are noisy low-rank linear combinations of hidden small integers (e.g. $N_i=(p+r_i)(q+s_i)$ with both $p,q$ perturbed, or Approximate GCD) | **Simultaneous Diophantine Approximation (SDA + `BKZ`)** | Prefer SDA + `BKZ` over high-dimensional orthogonal-lattice nullspaces in pure Python: directly extracts independent integer coordinates $(Z_i, W_i)$ without slow 100×100 rational kernels or Coppersmith. |
| Small-to-moderate dimension ($m \le 40$) linear subspace hidden inside noisy vectors | **Orthogonal Lattice** (`LLL`) | Add a heavily weighted $\sum u_i = 0$ column when offsets are non-negative (implicit de-meaning). For $m \gtrsim 60$, **never** call dense `sympy.Matrix.nullspace()` (times out); prefer SDA/BKZ or modular/DomainMatrix elimination. |
| Univariate polynomial $f(x) \equiv 0 \pmod{p}$ with unknown divisor $p \mid n$ ($p \ge n^\beta$) and small root $|x_0| < X < n^{\beta^2}$, OR distinct-exponent RSA broadcast $m^{e_i} \equiv c_i \pmod{n_i}$ | **Univariate Coppersmith / Howgrave-Graham** (`flatter` + `flint.fmpz_poly.gcd`) | For distinct small RSA exponents, lift to monic degree-$\max e_i$ CRT polynomial mod $\prod n_i$, reduce with `flatter`, and extract $(x-m)$ by pairwise GCD of top ~12 rows (see case `rsa-mixed-exponent-crt-coppersmith`). For balanced primes where the smaller prime can dip slightly below $n^{0.5}$, use $\beta \approx 0.45$. |
| Ring-LWE over reducible modulus $x^{k \cdot r} + 1$ (odd $r > 1$) with ternary secret & auxiliary mod-$P$ equations | **Quotient Projection mod $(x^k + 1)$ + Kannan BKZ + RREF-Sparse Lifting** | Read case `reducible-ring-lwe-projection-rref`: always project mod $x^k + 1$ to cut dimension by $r$ and RREF auxiliary mod-$P$ constraints in `flint.nmod_mat`. |
| RSA modulus $n=pq$ with $k \ge 3$ linear hints $h_i = a_i p + b_i q$ ($0 \le a_i, b_i < B$, up to $B \lesssim n^{0.305}$) | **Conjugate Parity-Symmetric Coppersmith + `flatter` + FLINT 1D Nullspace** | Load `references/multivariate-coppersmith-flatter.md`. Introduce conjugates $u_i = a_i p - b_i q$, drop the constant term to avoid Gröbner bases, reduce with `flatter`, and extract $(u_2/h_2)^2$ from `flint.fmpz_mat.nullspace()`. |
| Truncated linear recurrence / Fibonacci LFSR over $\mathbb{Z}/m\mathbb{Z}$ with unknown modulus $m$, OR nested/cascaded LCGs with two unknown prime moduli ($P$ outer, $p$ inner) | **Multi-Window / Hankel Block Lattices + Resultant/Modular GCD + Rational Recon + Kannan HNP** (`flint` + `fpylll`) | Load `references/truncated-recurrence.md`. Avoid `cuso`/SageMath: short-relation resultant GCD recovers the hidden prime modulus in milliseconds, followed by modular poly GCD and balanced Kannan HNP. |
| Power-of-2 LCG with self-XOR halves or state-dependent bit-rotated outputs (`s_{i+1} = a s_i + b mod 2^W`) | **2-adic LLL Annihilating-Vector Lifting** (`fpylll`) | Load `references/lcg-2adic-lattice.md`. Never throw 256-bit modular LCGs into Z3/Boolector; peel rotations mod $2^k$, then lift 4-bit/8-bit layers using short vectors $\sum w_j a^j \equiv 0 \pmod{2^{W/2+t}}$. |
| Positive-definite integral quadratic form signature forgery $x^\top Q x = t$ (high-dim Gram matrix $Q$ hidden by unimodular congruence) | **Sage `Q.LLL_gram()` + Orthogonal Index-$p$ Binary Descent + Cornacchia Lifting** (`sage` + `flatter`) | Read case `quadratic-form-gram-lll-representation-forgery`: cache `L = Q.LLL_gram()` to disk once (~2-3m for dim 144), peel $Q$-orthogonal 2D subforms via `right_kernel_LLL` (`algorithm="flatter"`), descend mod $p_1, p_2$ to $p_1 p_2 \operatorname{diag}(r, 1)$, and solve $x^\top Q x = t$ directly without factoring $\det Q$. |
| CSIDH / Montgomery-curve MSB-leak oracle (CI-HNP, known bits $> \frac{13}{24}\log_2 p$) | **4-Isogeny Commutativity + Box-Monomial `ideal^m` HNF + `flatter` + Modular GB/CRT** (`sage` + `flatter` / `cuso`) | Read case `csidh-4-isogeny-hnp-coppersmith`: query $A, A_1, A_2$ for 3 bilinear mod-$p$ equations, HNF + `flatter` at $m=3$ (or `cuso.find_small_roots`), and extract roots in $<1\text{s}$ via 30-bit prime Gröbner bases + centered CRT. |
| Chosen-input truncated modular rational oracle $z(t) = v / (u + t) \pmod p$ (high bits leaked) | **Consecutive Finite Differences + `cuso.find_small_roots`** (`sage` + `cuso` + `flatter`) | Read case `truncated-modular-rational-finite-difference-coppersmith`: query $t = 0 \dots m-1$, form alternating binomial differences $S_j$ to eliminate $v$ into $(m-1-j) S_{j+1} \equiv (x-j) S_j \pmod p$, and solve with `cuso.find_small_roots(..., use_graph_optimization=False, allow_partial_solutions=True)`. |
| Truncated modular rational oracle $z(t) = v/(u+t) \pmod p$ with chosen inputs and top bits leaked | **Consecutive Finite-Difference Elimination + `cuso` Multivariate Coppersmith** (`sage` + `cuso`) | Read case `rational-inverse-finite-difference-coppersmith`: query $t = 0..m-1$ so binomial differences eliminate $v$ into $(m-1-j)S_{j+1} \equiv (x-j)S_j \pmod p$, then call `cuso.find_small_roots(..., use_graph_optimization=False, allow_partial_solutions=True)`. |

### 2. Boost signal-to-noise before reducing

- **Sample selection**: When thousands of positive-offset samples are available near the asymptotic threshold (e.g. $k \approx b/3$), sort by smallest magnitude ($\Delta_i = N_i - n$) and take the smallest $m \approx 80\text{–}100$ samples. Keeping fraction $f = m/M$ shrinks effective offset width by $\sim \frac{1}{2}\log_2(1/f)$ bits.
- **Quadratic bias subtraction (for SDA)**: When $\Delta_i = q r_i + p s_i + r_i s_i$ with $r_i, s_i \ge 0$, subtract the expected quadratic term $T_i = \Delta_i - \lfloor \Delta_i^2 / (6n) \rfloor$ **only** when building the approximation lattice; always fit and verify final equations against the exact original $\Delta_i$.
- **Exact balancing**: Scale every coordinate block to comparable bit-length so neither the multiplier column nor the residual columns dominate the Euclidean norm.

### 3. Reduction & extraction discipline

1. Use `fpylll.IntegerMatrix` with `LLL.reduction(B)` first; if default `double` precision overflows on large (>64-bit) entries or stalls, pass `float_type="mpfr", precision=192` (or `256`–`512`).
2. For harder lattices (dimension $\ge 60$ or tight margins, such as dim ~120–150 LWE / rounded inner-product Kannan embeddings), **never stop at `flatter`/LLL alone**: use `flatter` or `LLL` only as fast pre-reduction, then immediately follow with `BKZ.reduction(B, BKZ.Param(block_size=18, max_loops=3))` → `block_size=24` → `28` → `32` (use `float_type="mpfr", precision=192` if double precision overflows; see case `rounded-inner-product-lwe-kannan-bkz`).
3. Rank candidate short rows by **actual problem metric** (e.g., exact rounding distance $\max_i |h T_i / T_0 - \mathrm{round}(h T_i / T_0)| < 0.5$ or exact residual), not blindly by raw row index.
4. Load on-demand references as needed: `references/fpylll-patterns.md` (HNP, SDA+BKZ, exact `QQ` fitting, Coppersmith), `references/truncated-recurrence.md` (truncated $\mathbb{Z}/m\mathbb{Z}$-LFSR with unknown modulus/coefficients), or `references/lcg-2adic-lattice.md` (2-adic LLL lifting for self-XOR / bit-rotated power-of-2 LCGs).

## Verification & Failure Handling

- **Mandatory exact checks**: Never trust a lattice row without verifying the underlying algebraic identity on **all** selected (and held-out) samples with **zero error**, verifying `1 < p < n and n % p == 0`, and checking RSA re-encryption `pow(m, e, n) == c` or the challenge's fingerprint/oracle.
- **Common failure modes**:
  - `sympy.Matrix.nullspace()` hangs on large (~100×100) integer matrices → switch to SDA+BKZ (small 5×5 solve) or `sympy.polys.matrices.DomainMatrix` / modular elimination.
  - Standard 1-factor May-Ritzenthaler implicit factorization returns no factors → check whether **both** primes are perturbed ($N_i = (p+r_i)(q+s_i)$); if so, read case `perturbed-semiprime-lattice`.
  - `fpylll` precision errors (`InfiniteLoop` / `MathError`) → retry with `float_type="mpfr"` and higher `precision`, or rescale rows so entry bit-lengths are balanced.
  - Always save the final working solver to `/work/solve.py` and run `python3 /work/solve.py` standalone once verified.
