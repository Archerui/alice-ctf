# Truncated Linear Recurrences / Fibonacci LFSR over Z/mZ (Unknown Modulus & Coefficients)

Pure Python reference using `fpylll` and `python-flint` (no SageMath or `cuso` required).

## Problem Model

An order-$n$ linear recurrence (Fibonacci LFSR) over $\mathbb{Z}/m\mathbb{Z}$:
$$x_{k+n} \equiv \sum_{j=0}^{n-1} c_j x_{k+j} \pmod m$$
Only the top $\alpha$ bits of each $B$-bit state are observed: $a_k = \lfloor x_k / 2^\beta \rfloor$, where $B = \alpha + \beta \approx \lceil \log_2 m \rceil$ and the hidden low bits satisfy $0 \le l_k < 2^\beta$ with $x_k = 2^\beta a_k + l_k$. Both the modulus $m$ and the feedback coefficients $c_0, \dots, c_{n-1}$ may be unknown.

## Parameter Sizing

Choose block dimensions $r, t$ satisfying the Stern / truncated-LFSR margin (IACR 2025/2323):
$$\frac{1}{r} + \frac{1}{t} \le \frac{\alpha}{n \log_2 m}$$
Setting $r = t$, pick $r = t = \lceil 1.15 \cdot \frac{2 n \log_2 m}{\alpha} \rceil$ and collect $N = r + t - 1$ consecutive truncated outputs $a_0, \dots, a_{N-1}$.
Form the $r \times t$ Hankel matrix $Y$ with $Y_{i,j} = a_{i+j}$ ($0 \le i < r,\; 0 \le j < t$).

## Stage 1 — Recover Unknown Modulus `m` (Hankel Block Lattice + Resultant GCD)

**Important scale precondition**: Any integer polynomial $F(z) = \sum_{i=0}^{r-1} v_i z^i$ divisible by the characteristic polynomial $f(z) = z^n - \sum_{j=0}^{n-1} c_j z^j$ modulo $m$ satisfies $\sum_i v_i a_{i+j} = k_j (m / 2^\beta) + O(\|\mathbf{v}\|_1)$. To cancel $k_j (m / 2^\beta)$ with integer multiples of a diagonal scale $S$, you need $S \approx m / 2^\beta$:
- When $m$ is a near-power-of-two prime ($m = 2^{\alpha+\beta} - \delta$ with small $\delta$), $S = 2^\alpha$ matches $m / 2^\beta$ directly.
- For an arbitrary unknown $m$, estimating $S \approx \max(a_k)$ only works if $m/2^\beta - S$ is tiny; otherwise `2^alpha` will produce `good = 0`! Always check $\max(a_k)$ vs $2^\alpha$ first.

Build the $(t + r) \times (t + r)$ row-basis lattice:
$$M_1 = \begin{pmatrix} S I_t & 0 \\ Y & I_r \end{pmatrix}$$
Reduce $M_1$ with `fpylll` LLL followed by `BKZ` (`block_size=20`). Note: in `fpylll` 0.6.x, `LLL.reduction(M)` does **not** accept a `float_type` keyword; use `LLL.reduction(M)` directly (or `M_gso = GSO.Mat(M, float_type="mpfr"); LLL.Reduction(M_gso)()` for high precision), and pass `BKZ.Param(block_size=20, max_loops=6)` to `BKZ.reduction(M, param)`.

```python
import math
import flint
from fpylll import IntegerMatrix, LLL, BKZ, FPLLL

def recover_modulus(hints: list[int], alpha: int, r: int, t: int, bkz_beta: int = 20) -> int:
    dim = t + r
    M = IntegerMatrix(dim, dim)
    scale = 1 << alpha
    for i in range(t):
        M[i, i] = scale
    for i in range(r):
        for j in range(t):
            M[t + i, j] = hints[i + j]
        M[t + i, t + i] = 1

    FPLLL.set_precision(192)
    LLL.reduction(M)
    if bkz_beta >= 2:
        BKZ.reduction(M, BKZ.Param(block_size=bkz_beta, max_loops=6))

    polys = []
    for row_idx in range(min(30, dim)):
        coeffs = [int(M[row_idx, t + k]) for k in range(r)]
        while coeffs and coeffs[-1] == 0:
            coeffs.pop()
        if len(coeffs) > 1:
            polys.append(flint.fmpz_poly(coeffs))
        if len(polys) >= 5:
            break

    g = 0
    for i in range(len(polys)):
        for j in range(i + 1, len(polys)):
            res = int(polys[i].resultant(polys[j]))
            if res != 0:
                g = math.gcd(g, abs(res))
    # Because F_i share the degree-n characteristic polynomial mod m, their
    # pairwise resultant is divisible by m^n (not just m). Strip small prime
    # factors and check gmpy2.iroot(g, n) (or divisors of n) to extract m directly.
    return g
```

Verify candidate prime factor $m$ has the expected bit length (e.g., $\max(a_k) \cdot 2^\beta < m < 2^{\alpha+\beta}$). If `double` GSO loses precision on large dimensions, use `FPLLL.set_precision(192)` with `GSO.Mat(M, float_type="mpfr")` and `LLL.Reduction(M_gso)()` (never pass `float_type=` directly to `LLL.reduction`).

## Stage 2 — Recover Unknown Coefficients `c_0..c_{n-1}` Modulo `m`

Let $K = 2^\beta$. Build the $(t + r) \times (t + r)$ lattice:
$$M_2 = \begin{pmatrix} m I_t & 0 \\ K Y & K I_r \end{pmatrix}$$
Reduce with LLL / BKZ (`block_size=20`). For each short vector $v$, extract $c_k = v_{t+k} / K \in \mathbb{Z}$, cast into `flint.fmpz_mod_poly(coeffs, ctx)` over $\mathbb{F}_m[x]$, and take cumulative polynomial GCD across the first 8–15 short vectors of degree $\ge n$. The GCD collapses to the monic degree-$n$ characteristic polynomial:
$$f(x) = x^n - \sum_{j=0}^{n-1} c_j x^j \pmod m$$
so `C = [(-int(f[j])) % m for j in range(n)]`.

```python
def recover_characteristic_poly(hints: list[int], m: int, beta: int, n: int, r: int, t: int, bkz_beta: int = 20) -> list[int]:
    dim = t + r
    K = 1 << beta
    M = IntegerMatrix(dim, dim)
    for i in range(t):
        M[i, i] = m
    for i in range(r):
        for j in range(t):
            M[t + i, j] = K * hints[i + j]
        M[t + i, t + i] = K

    FPLLL.set_precision(192)
    LLL.reduction(M)
    if bkz_beta >= 2:
        BKZ.reduction(M, BKZ.Param(block_size=bkz_beta, max_loops=6))

    ctx = flint.fmpz_mod_poly_ctx(m)
    g = None
    found = 0
    for row_idx in range(dim):
        vec = [int(M[row_idx, t + k]) for k in range(r)]
        if not any(vec) or any(v % K != 0 for v in vec):
            continue
        coeffs = [(v // K) % m for v in vec]
        poly = ctx(coeffs)
        if poly.degree() < n:
            continue
        g = poly if g is None else g.gcd(poly)
        found += 1
        if g.degree() == n and found >= 4:
            break
    assert g is not None and g.degree() == n, f"Unexpected GCD degree: {None if g is None else g.degree()}"
    g = g.monic()
    return [(-int(g[j])) % m for j in range(n)]
```

## Stage 3 — Recover Unknown Low Bits `l_i` via Direct Linear Kannan Lattice (No Coppersmith Needed)

Because $x_k = 2^\beta a_k + l_k$, each recurrence step gives an **exact linear modular equation** in the unknown small integers $l_0, \dots, l_{M-1} \in [0, 2^\beta)$:
$$l_{i+n} - \sum_{j=0}^{n-1} c_j l_{i+j} \equiv \left(\sum_{j=0}^{n-1} c_j a_{i+j} - a_{i+n}\right) \cdot 2^\beta \pmod m$$
With $E$ equations ($E \approx n$ to $2n$, total variables $V = n + E$), the system $A \mathbf{l} \equiv \mathbf{b} \pmod m$ is over-constrained in bit budget as soon as $E \cdot \log_2 m > V \cdot \beta$ (i.e. $E > \frac{n \beta}{\alpha}$).

Use a centered Kannan embedding lattice (shifting $u_k = l_k - 2^{\beta-1} \in [-2^{\beta-1}, 2^{\beta-1}]$ so the target vector is centered around 0):
- Let $R_i = \left(\sum_{j=0}^{n-1} c_j (2^\beta a_{i+j} + 2^{\beta-1}) - (2^\beta a_{i+n} + 2^{\beta-1})\right) \bmod m$.
- We want small $u_0, \dots, u_{V-1}$ with $|u_k| \le H = 2^{\beta-1}$ satisfying $u_{i+n} - \sum_{j=0}^{n-1} c_j u_{i+j} \equiv R_i \pmod m$ for $i = 0, \dots, E-1$.
- Notice $u_n, \dots, u_{V-1}$ are determined modulo $m$ by $u_0, \dots, u_{n-1}$!
  Even simpler: express every $u_{n+i}$ linearly in terms of $u_0, \dots, u_{n-1}$ and the constant shift $R_i$ by iterating the recurrence symbolically modulo $m$:
  $$u_k \equiv \sum_{j=0}^{n-1} P_{k,j} u_j + q_k \pmod m \quad (k = 0, \dots, V-1)$$
- Build the $(V + 1) \times (V + 1)$ Kannan lattice whose rows generate $(u_0, \dots, u_{V-1}, H)$:
  - First $n$ rows: $(P_{0,j}, P_{1,j}, \dots, P_{V-1,j}, 0)$ for $j = 0 \dots n-1$ (note first $n$ columns are $I_n$!)
  - Next $E$ rows: $(0, \dots, 0, m \text{ at col } n+i, 0, \dots, 0)$ for $i = 0 \dots E-1$
  - Last row (embedding row): $(q_0, q_1, \dots, q_{V-1}, H)$
- Reduce with `LLL` (or `BKZ(block_size=20)`). The unique short vector with last coordinate $\pm H$ directly yields $(u_0, \dots, u_{V-1})$ (flip sign if last coordinate is $-H$), hence $l_k = u_k + 2^{\beta-1}$ and $x_k = 2^\beta a_k + l_k$!

### Verification & Rewinding

1. Verify `0 <= l_k < (1 << beta)` for all $k < V$.
2. Step the recovered state forward across **all** remaining collected hints `hints[V:]` and check `(x_k >> beta) == hints[k]` with **zero** mismatches.
3. If the challenge asks for the initial state before the first output (e.g. `s_{-n}, ..., s_{-1}`), rewind backward step-by-step using `c_0^{-1} mod m`:
   `prev = ((state[-1] - sum(C[j+1] * state[j] for j in range(n - 1))) * pow(C[0], -1, m)) % m`
   `state = [prev] + state[:-1]`.
