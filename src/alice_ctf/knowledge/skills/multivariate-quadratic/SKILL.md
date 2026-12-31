---
name: multivariate-quadratic
description: "General workflows for multivariate quadratic (MQ) cryptanalysis, UOV oil-subspace recovery, and fast extension-field GF(p^w) algebra with python-flint, msolve, and SageMath."
metadata:
  category: "crypto"
  keywords: "[\"multivariate quadratic\", \"UOV\", \"HFE\", \"HFERP\", \"oil and vinegar\", \"totally isotropic subspace\", \"isotropic subspace\", \"quadratic form\", \"symmetric matrix\", \"bilinear form\", \"Kipnis-Shamir\", \"pencil determinant\", \"singular locus\", \"Plucker\", \"GF(p^w)\", \"extension field\", \"python-flint\", \"fq_default_ctx\", \"MinRank\", \"Support-Minors\", \"msolve\", \"Groebner basis\"]"
  source: "{\"type\":\"curated_writeup\",\"reference\":\"General UOV / HFERP / MinRank / GF(p^w) algebra patterns (python-flint + msolve + SageMath)\"}"
  resources: "[]"
---

# Multivariate Quadratic, UOV & HFERP Cryptanalysis (`python-flint` + `msolve` + `sage`)

## Prerequisites

- The `crypto` sandbox pre-installs **`python-flint`** (fast C-level $\mathbb{F}_q$ matrix algebra `nmod_mat`, finite extension fields `fq_default_ctx`, polynomial GCD & roots), **`msolve`** (`/usr/local/bin/msolve`, ultra-fast C Gröbner basis & rational parametrization solver over $\mathbb{F}_p$ and $\mathbb{Q}$), and **`sage`** (SageMath 10.x, including Singular/M4RI for multivariate polynomial ideals and finite-field linear algebra).
- Prefer `python-flint` + `msolve` for heavy MinRank / Support-Minors linear algebra and fast $\mathbb{F}_p$ Gröbner bases (orders of magnitude faster than naive pure-Python), and use `sage` when convenient for extension-field / polynomial-ring manipulation or verification.

## Fast $\mathbb{F}_{p^w}$ Setup in `python-flint`

Given prime $p$ and irreducible modulus polynomial $g(X) = \sum_{i=0}^{w} g_i X^i \in \mathbb{F}_p[X]$:

```python
from flint import fmpz_mod_poly_ctx, fq_default_ctx, fq_default_poly_ctx

mod_poly = fmpz_mod_poly_ctx(p)(mod_coeffs)   # ascending coefficients [g_0, ..., g_w]
Ctx = fq_default_ctx(modulus=mod_poly, fq_type="FQ_NMOD")
Pctx = fq_default_poly_ctx(Ctx)
Z, O = Ctx(0), Ctx(1)

# Conversion between base-p integer encoding and field element:
def int_to_fq(a: int, p: int, w: int):
    digits = []
    for _ in range(w):
        digits.append(a % p)
        a //= p
    return Ctx(digits)

def fq_to_int(x, p: int, w: int) -> int:
    dg = x.to_list()
    dg = dg + [0] * (w - len(dg))
    val = 0
    for d in reversed(dg[:w]):
        val = val * p + int(d)
    return val
```

- Always double-check how the challenge encodes field elements (base-$p$ digits, little- vs big-endian, packed upper-triangular coefficients with $1/2$ factor on off-diagonals in odd characteristic). Test round-trip conversion against the challenge's own field class before building matrices.

## Workflow: Recovering a Hidden Totally Isotropic ("Oil") Subspace $V$

Suppose you are given $M$ quadratic forms $Q_k(x) = x^\top T_k x$ over $\mathbb{F}_q^N$ (with symmetric matrices $T_k$ and polar bilinear forms $B_k = T_k + T_k^\top$) that vanish identically on a secret $o$-dimensional subspace $V \subset \mathbb{F}_q^N$ ($v^\top T_k v = 0$ and $v^\top B_k w = 0$ for all $v, w \in V$).

### Branch A: Balanced UOV ($N = 2o$, Kipnis–Shamir Attack)
1. Pick two invertible polar matrices $B_i, B_j$ (or random linear combinations of $B_k$).
2. Every matrix $W = B_i^{-1} B_j$ leaves $V$ invariant ($W(V) = V$).
3. Factor the characteristic polynomial of $W$ in `Pctx`; invariant eigenspaces / invariant factors immediately expose vectors in $V$.

### Branch B: Small-$M$ Unbalanced UOV ($N > 2o$, Pencil Singular-Locus Attack — No Gröbner Basis Needed)
When $N$ is small (e.g. $N \le 14$) and $M$ is small (e.g. $M = 3, 4$), recover oil vectors in seconds without any Gröbner basis engine:

1. **Pencil determinant polynomial**:
   Compute the homogeneous degree-$N$ polynomial
   $$f(\lambda_0, \dots, \lambda_{M-1}) = \det\!\left(\sum_{k=0}^{M-1} \lambda_k T_k\right)$$
   over $\mathbb{F}_q$ using bitmask DP over subsets of columns in $O(N \cdot 2^N)$ steps (fast for $N \le 12$).
2. **Singular locus (rank drop $\ge 2$)**:
   Compute the formal partial derivatives $D_k = \partial f / \partial \lambda_k$ (multiply exponent by $e_k \bmod p$; terms with $p \mid e_k$ vanish). Any pencil $\sum \lambda_k T_k$ whose kernel intersects $V$ non-trivially with rank drop $\ge 2$ satisfies $D_0(\lambda) = \dots = D_{M-1}(\lambda) = 0$.
3. **Random 2-plane slice + univariate resultant interpolation**:
   - Sample a random projective 2-plane $\lambda(s, t) = u + s v + t w$ ($u, v, w \in \mathbb{F}_q^M$ linearly independent) and substitute into each $D_k$ to get bivariate polynomials $P_k(s, t)$.
   - Compute the univariate resultant $R(s) = \operatorname{Res}_t(P_0(s, t), P_1(s, t))$ by evaluating the Sylvester determinant at $K = \deg_t P_1 \cdot \deg_s P_0 + \deg_t P_0 \cdot \deg_s P_1 + 1$ distinct points $s_i \in \mathbb{F}_q$ and recovering $R(s)$ via Newton interpolation.
   - Find all roots `Pctx(R).roots()`. For each root $s_0$, take the cumulative GCD $g(t) = \gcd_k(P_k(s_0, t))$ in `Pctx` and find `g.roots()` to recover $(s_0, t_0)$ and $\lambda = u + s_0 v + t_0 w$.
4. **Extract oil vectors**:
   Compute $\ker(\sum_k \lambda_k T_k)$. Keep every kernel vector $x$ satisfying $x^\top T_k x = 0$ for all $k = 0 \dots M-1$.

### Branch C: Instant Tangent-Kernel Completion (Always Run Once 1–2 Oil Vectors Are Found!)
- Do **not** keep running expensive plane slices until you collect all $o$ basis vectors!
- Because $B_k V \subseteq \operatorname{ann}(V)$ for every $k$ and $\dim \operatorname{ann}(V) = N - o$, as soon as you have just **2** linearly independent oil vectors $x_1, x_2 \in V$ (often from the very first plane slice!), stack the $2M$ row vectors $\{B_k x_1, B_k x_2\}_{k=0}^{M-1}$ into a $(2M) \times N$ matrix $A$.
- Whenever $\operatorname{rank}(A) = N - o$, its right kernel **equals the entire oil subspace $V$** immediately:
  $$V = \ker\!\left(\operatorname{stack}_{k=0}^{M-1}(B_k x_1,\; B_k x_2)\right).$$
- Verify that every basis vector $q_i$ of $V$ satisfies $q_i^\top T_k q_i = 0$ and $q_i^\top B_k q_j = 0$ for all $k, i, j$.

### Post-Recovery: Signing / Solving $Q_k(x) = y_k$ & Canonical Invariants
- Once $V$ is known (canonical RREF basis $Q$ with pivot columns $\mathcal{P}$ and free columns $\mathcal{F}$), fixing the free ("vinegar") coordinates $w$ turns $(w + c Q)^\top T_k (w + c Q) = y_k$ into a **linear** $M \times o$ system $L c = (y_k - w^\top T_k w)_k$ where $L_{k,i} = w^\top B_k q_i$.
- Basis-independent invariants such as normalized Plücker coordinates (all $\binom{N}{o}$ maximal $o \times o$ minors of $Q$, divided by the first nonzero minor) depend only on $V$, not on the chosen basis.

## Verification & Common Pitfalls
- **Characteristic $p$ derivatives**: Always reduce exponents modulo $p$ when differentiating (`ek = e[k] % p`); forgetting `% p` over $\mathbb{F}_3$ or $\mathbb{F}_2$ produces wrong derivatives.
- **Bilinear vs quadratic form**: In odd characteristic, $B_k = T_k + T_k^\top = 2 T_k$ (for symmetric $T_k$). Check whether the challenge defines off-diagonal entries with or without the factor of $2$.
- **Exact end-to-end check**: Verify $q_i^\top T_k q_j = 0$ for all $i, j, k$, verify $Q_k(s^*) == y_k$, and verify re-sealing/decryption before submitting.


---

## Workflow 2: HFE / HFERP Support-Minors MinRank Attack (`flint.nmod_mat` + `msolve`)

When $m$ public quadratic forms $P_0, \dots, P_{m-1} \in \mathbb{F}_q^{n \times n}$ hide a low-rank extension-field polynomial (e.g. HFE/HFERP where $d$ equations encode $a_0 X^2 + a_1 X^{q+1} + b_0 X + b_1 X^q + c$ over $K = \mathbb{F}_{q^d}$, mixed with $o+r$ UOV equations and $s$ random "plus" equations, scrambled by invertible $U, T$):

1. **Recover the hidden HFE equation subspace & oil subspace in ~1 second (Linearized Support-Minors)**:
   - Over $K = \mathbb{F}_{q^d}$, the hidden quadratic part $Q = \sum_{k=0}^{m-1} y_k P_k$ has rowspace $\operatorname{span}_K(u, u^q)$ of **rank $\le 2$**.
   - Select $R$ rows (typically $R = 7\text{–}8$ so $n \binom{R}{3} > m \binom{R}{2}$). For every row triple $(r_0 < r_1 < r_2)$ and every column $j \in [0, n)$, write the bilinear Support-Minors equation:
     $$c_{r_1, r_2} Q[r_0, j] - c_{r_0, r_2} Q[r_1, j] + c_{r_0, r_1} Q[r_2, j] = 0.$$
   - Linearize $z_{k,(a,b)} = y_k c_{a,b}$ into an $(n \binom{R}{3}) \times (m \binom{R}{2})$ matrix over $\mathbb{F}_q$ using `flint.nmod_mat(..., q)` and call `.nullspace()`.
   - Project any $c_{a,b}$-block of the right kernel onto the $m$ coordinates $y_0, \dots, y_{m-1}$: its rowspace has dimension $d$ and equals the **exact HFE equation space** $T_A \in \mathbb{F}_q^{d \times m}$!
   - Stack the $d$ combined HFE matrices $H_i = \sum_k (T_A)_{i,k} P_k$ vertically and call `.nullspace()`: their common right kernel has dimension $o$ and equals the **exact oil space** $O \in \mathbb{F}_q^{o \times n}$!
2. **Recover the exact rank-2 extension-field combination using `msolve`**:
   - Dehomogenize one $y$-variable (e.g. $y_{m-1} = 1$, or restrict $y$ to the $d$-dim HFE space $T_A$ first so there are only $d - 1$ free $y$-variables — **much faster**!) and one Plücker variable ($c_{0,1} = 1$).
   - Write the bilinear Support-Minors polynomial system in `.ms` format:
     - Line 1: comma-separated variable names (e.g. `y0, y1, ..., c02, c03, ...`)
     - Line 2: prime characteristic `q` (e.g. `3`)
     - Remaining lines: polynomial equations separated by commas (no trailing comma on last line).
   - Run `msolve -f support.ms -o support.out -t 2` (takes **< 0.5 seconds** when restricted to the $d$-dim HFE space `Hred` on $R=4\text{–}6$ non-oil rows!).
   - Exact `flint.nmod_mat` + `msolve` parsing snippet (note: `flint.nmod_mat(rows, q).nullspace()` returns `(ns_mat, nullity)` where entries are `nmod` — convert with `int(ns_mat[r, c])`; never apply `% q` directly to an `nmod` object):
     ```python
     import ast
     from flint import fmpz_mod_poly_ctx, fq_default_ctx, fq_default_poly_ctx

     data = ast.literal_eval(open("support.out").read().strip().rstrip(":"))[1]
     _char, _nv, _dim, _names, _lin, payload = data
     _one, (elim, den, params) = payload
     # elim = [deg, coeffs_asc], den = [deg, coeffs_asc], params[i][0] = [deg, coeffs_asc]
     mod_poly = fmpz_mod_poly_ctx(q)(elim[1])
     K = fq_default_ctx(modulus=mod_poly, fq_type="FQ_NMOD")
     Pctx = fq_default_poly_ctx(K)
     z = K([0, 1])  # generator of GF(q^d)
     def eval_p(coeffs):
         acc, zp = K(0), K(1)
         for c in coeffs:
             if c % q:
                 acc += K(c % q) * zp
             zp *= z
         return acc
     den_val = eval_p(den[1])
     vals = [(-eval_p(entry[0][1])) * den_val.inverse() for entry in params]
     # vals[:d-1] + [K(1)] are the HFE combination coefficients y_0..y_{d-1} in K!
     ```
3. **Recover the linear form $u \in K^n$ via Frobenius invariance**:
   - Form $Q = \sum y_k P_k \in K^{n \times n}$ (verify $\operatorname{rank}(Q) = 2$) and extract its 2D rowspace basis $(r_0, r_1)$.
   - Since $u \in \operatorname{span}_K(r_0, r_1)$ satisfies $u^q \in \operatorname{span}_K(r_0, r_1)$, write $u = r_0 + t r_1$; then $(r_0 + t r_1)^q = r_0^q + s r_1^q \in \operatorname{span}_K(r_0, r_1)$ is a **linear** system over $K$ in $(s, \alpha, \beta)$ where $s = t^q$! Solve it, invert Frobenius via $t = s^{q^{d-1}}$, and obtain $u = r_0 + t r_1$.
   - Solve small 2-variable linear systems over $K$ for $(a_0, a_1)$ from $Q = a_0 u^\top u + \frac{a_1}{2}(u^\top u^q + (u^q)^\top u)$ and $(b_0, b_1)$ from $\ell = b_0 u + b_1 u^q$.
4. **Recover UOV equations and invert ciphertexts**:
   - Form the $m \times \binom{o+1}{2}$ matrix $D$ whose row $k$ lists the upper-triangular entries of $O P_k O^\top$; its left kernel (dimension $d + o + r$) modulo $T_A$ yields the $o + r$ UOV output combinations (which have no oil-times-oil terms!).
   - For each ciphertext block $ct$: evaluate target $T_{\text{hfe}} = \sum y_k ct_k \in K$, find all roots of $a_1 X^{q+1} + b_1 X^q + a_0 X^2 + b_0 X + c - T_{\text{hfe}} = 0$ via `Pctx(poly).roots()`, pick a base-field preimage $x_0$ of $u \cdot x_0 = X$, solve the linear system in the $o$ oil coordinates using the UOV combinations, and verify against all $m$ public equations!
