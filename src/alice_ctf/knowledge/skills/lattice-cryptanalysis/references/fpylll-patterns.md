# Reusable `fpylll` + `sympy` Lattice Patterns

Pure Python 3 patterns for the sandbox (`fpylll`, `cysignals`, `sympy`; no SageMath).

## 1. Precision-Safe LLL / BKZ Helpers

```python
from fpylll import BKZ, FPLLL, IntegerMatrix, LLL


def reduce_lll(B: IntegerMatrix, precision: int = 256) -> None:
    try:
        LLL.reduction(B)
    except Exception:
        FPLLL.set_precision(precision)
        LLL.reduction(B, float_type="mpfr", precision=precision)


def reduce_bkz(B: IntegerMatrix, block_size: int = 22, max_loops: int = 5, precision: int = 192) -> None:
    reduce_lll(B, precision=precision)
    FPLLL.set_precision(precision)
    BKZ.reduction(
        B,
        BKZ.Param(block_size=block_size, max_loops=max_loops),
        float_type="mpfr",
        precision=precision,
    )
```

## 2. Exact Overdetermined Rational Solve & Primitive Polynomial Helper

```python
from math import gcd
import sympy as sp


def ilcm(a: int, b: int) -> int:
    return a // gcd(a, b) * b


def exact_solve_qq(rows_data: list[list[int]], rhs: list[int], ncols: int) -> list[sp.Rational]:
    """Select ncols linearly independent rows, solve over QQ, and verify all rows exactly."""
    A = sp.Matrix(rows_data)
    chosen, rank = [], 0
    for i in range(A.rows):
        if A[chosen + [i], :].rank() > rank:
            chosen.append(i)
            rank += 1
            if rank == ncols:
                break
    if rank < ncols:
        raise ValueError("design matrix is rank deficient")
    x = A[chosen, :].LUsolve(sp.Matrix([rhs[i] for i in chosen]))
    for i in range(A.rows):
        val = sum(A[i, j] * x[j] for j in range(ncols))
        if sp.cancel(val - rhs[i]) != 0:
            raise ValueError(f"inconsistent exact system at row {i}")
    return [sp.cancel(v) for v in x]


def primitive_integer_poly(expr, *gens) -> sp.Poly:
    P = sp.Poly(sp.expand(expr), *gens, domain=sp.QQ)
    den = 1
    for c in P.coeffs():
        den = ilcm(den, int(sp.fraction(sp.cancel(c))[1]))
    Pi = sp.Poly(sp.expand(P.as_expr() * den), *gens, domain=sp.ZZ)
    return Pi.primitive()[1]
```

## 3. Kannan Embedding for HNP (Biased Nonces / Modular Linear Relations)

Given $k_i \equiv u_i + t_i d \pmod q$ with $0 \le k_i < B$ for $M$ samples:

```python
def solve_hnp_kannan(q: int, t_vals: list[int], u_vals: list[int], B: int) -> list[int]:
    """Scale by q so all entries are integers; return candidate secrets d mod q."""
    M = len(t_vals)
    mat = IntegerMatrix(M + 2, M + 2)
    for i in range(M):
        mat[i, i] = q * q
        mat[M, i] = (t_vals[i] % q) * q
        mat[M + 1, i] = (u_vals[i] % q) * q
    mat[M, M] = B
    mat[M + 1, M + 1] = B * q
    reduce_lll(mat, precision=256)

    candidates = []
    for r in range(M + 2):
        if abs(mat[r, M + 1]) == B * q:
            sign = 1 if mat[r, M + 1] == B * q else -1
            if mat[r, M] % B == 0:
                candidates.append((sign * (mat[r, M] // B)) % q)
    return candidates
```

## 4. Simultaneous Diophantine Approximation (BKZ) + Bivariate Factoring

Given $T_0 \ge T_1 \ge \dots \ge T_{m-1} > 0$ (e.g. $T_i = \Delta_i - \lfloor \Delta_i^2 / (6n) \rfloor$) and original $\Delta_i$:

```python
def sda_bkz_factor_bivariate(
    n: int,
    deltas_desc: list[int],
    T: list[int],
    *,
    scale_bits: int | None = None,
    block_size: int = 22,
    precision: int = 192,
) -> tuple[int, int]:
    m = len(T)
    pivot = T[0]
    if scale_bits is None:
        scale_bits = (pivot.bit_length() + 1) // 2 + 5
    S = 1 << scale_bits

    B = IntegerMatrix(m, m)
    B[0, 0] = pivot
    for j in range(1, m):
        B[0, j] = S * T[j]
        B[j, j] = S * pivot

    reduce_bkz(B, block_size=block_size, max_loops=5, precision=precision)

    # Extract distinct nonzero multipliers ranked by exact max simultaneous rounding error.
    ranked = []
    seen = set()
    for i in range(m):
        h0 = int(B[i, 0])
        if h0 == 0 or h0 % pivot != 0:
            continue
        h = abs(h0 // pivot)
        if h == 0 or h in seen:
            continue
        seen.add(h)
        rounded = [(2 * h * t + pivot) // (2 * pivot) for t in T]
        max_err_num = max(abs(h * t - z * pivot) for t, z in zip(T, rounded))
        if 2 * max_err_num < pivot:
            ranked.append((max_err_num, h, rounded))
    ranked.sort(key=lambda item: item[0])

    for i in range(min(10, len(ranked))):
        for j in range(i + 1, min(10, len(ranked))):
            Zc, Wc = ranked[i][2], ranked[j][2]
            rows = [[Zc[k], Wc[k], Zc[k] ** 2, Zc[k] * Wc[k], Wc[k] ** 2] for k in range(m)]
            try:
                A, Bc, C, D, E = exact_solve_qq(rows, deltas_desc, 5)
            except ValueError:
                continue
            z, w = sp.symbols("z w")
            F = sp.expand(n + A * z + Bc * w + C * z**2 + D * z * w + E * w**2)
            for fac, _ in sp.factor_list(F, z, w)[1]:
                P = sp.Poly(fac, z, w, domain=sp.QQ)
                if P.total_degree() != 1:
                    continue
                const = int(primitive_integer_poly(fac, z, w).coeff_monomial(1))
                p = gcd(abs(const), n)
                if 1 < p < n:
                    return p, n // p
    raise ValueError("SDA BKZ did not recover a nontrivial factor")
```

## 5. Univariate Howgrave-Graham Coppersmith (`f(x) = x - g mod p | n`)

```python
def coppersmith_univariate_divisor(n: int, g: int, X: int, beta: float = 0.45) -> int | None:
    x = sp.Symbol("x")
    gamma = X.bit_length() / n.bit_length()
    eps = beta * beta - gamma
    if eps <= 0:
        raise ValueError("X exceeds beta^2 bound")
    m = max(1, int(sp.ceiling(beta * beta / eps)))
    t = max(1, int(m * (1.0 / beta - 1.0)))

    f = x - g
    polys = [sp.expand(n ** (m - i) * f**i) for i in range(m)]
    fm = sp.expand(f**m)
    polys += [sp.expand(x**i * fm) for i in range(t)]
    w = len(polys)

    B = IntegerMatrix(w, w)
    for r, poly in enumerate(polys):
        P = sp.Poly(poly, x, domain=sp.ZZ)
        for d in range(w):
            c = int(P.coeff_monomial(x**d))
            if c:
                B[r, d] = c * (X**d)
    reduce_lll(B, precision=512)

    roots = set()
    for r in range(w):
        coeffs = []
        ok = True
        for d in range(w):
            xd = X**d
            if int(B[r, d]) % xd != 0:
                ok = False
                break
            coeffs.append(int(B[r, d]) // xd)
        if not ok:
            continue
        P = sp.Poly(sum(sp.Integer(coeffs[d]) * x**d for d in range(w)), x, domain=sp.ZZ)
        if P.is_zero:
            continue
        for fac, _ in P.factor_list()[1]:
            if fac.degree() == 1:
                a, b = fac.all_coeffs()
                if a != 0 and (-b) % a == 0:
                    roots.add(int(-b // a))
    for r in sorted(roots, key=abs):
        if abs(r) < X:
            p = g - r
            if 1 < p < n and n % p == 0:
                return p
    return None
```
