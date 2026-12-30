---
name: multivariate-quadratic
description: "General workflows for multivariate quadratic (MQ) cryptanalysis, UOV oil-subspace recovery, and fast extension-field GF(p^w) algebra in pure Python with python-flint (no SageMath)."
metadata:
  category: "crypto"
  keywords: "[\"multivariate quadratic\", \"UOV\", \"oil and vinegar\", \"totally isotropic subspace\", \"isotropic subspace\", \"quadratic form\", \"symmetric matrix\", \"bilinear form\", \"Kipnis-Shamir\", \"pencil determinant\", \"singular locus\", \"Plucker\", \"GF(p^w)\", \"extension field\", \"python-flint\", \"fq_default_ctx\", \"MinRank\"]"
  source: "{\"type\":\"curated_writeup\",\"reference\":\"General UOV / totally isotropic subspace & GF(p^w) algebra patterns (python-flint)\"}"
  resources: "[]"
---

# Multivariate Quadratic & UOV Cryptanalysis (`python-flint`, No SageMath)

## Prerequisites

- The sandbox does **not** have SageMath or Macaulay2, but pre-installs **`python-flint`** with fast C-level finite extension field (`fq_default_ctx`) arithmetic, polynomial GCD, and polynomial root-finding over $\mathbb{F}_{p^w}$ for arbitrary prime power $p^w$.
- Never waste turns probing for SageMath or implementing slow pure-Python polynomial arithmetic when `python-flint` handles $\mathbb{F}_{p^w}$ natively.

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
