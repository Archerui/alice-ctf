# Multivariate Coppersmith with `flatter` & Conjugate-Variable RSA Hints

## When to Use `flatter`

For high-dimension Coppersmith or HNP lattices ($d \gtrsim 80$, especially with multi-thousand-bit entries up to $30\text{k}+$ bits), standard `fpylll` LLL and `flint.fmpz_mat.lll()` can stall, lose floating-point precision, or exceed time limits. The sandbox installs **`flatter`** (`/usr/local/bin/flatter`), an iterated-compression lattice reducer that reduces 100–250 dimensional Coppersmith matrices orders of magnitude faster.

### Calling `flatter` from Python

- **Always call `sys.set_int_max_str_digits(0)`** before serializing or parsing matrices with $>4300$-digit integers.
- **Pre-reduce triangular bases first**: Coppersmith shift matrices ordered by increasing `(total_degree, lex_monomial)` are strictly lower triangular. A 10-line centered size-reduction pass over earlier diagonal pivots shrinks entry bit-lengths by 30–50% in seconds before piping to `flatter`.
- **FPLLL format**: `[[a00 a01 ...]\n[a10 a11 ...]\n]\n` on stdin; parse reduced rows from stdout with `re.findall(r"-?\d+", line)`.

```python
import re, subprocess, sys
sys.set_int_max_str_digits(0)

def run_flatter(rows: list[list[int]], extra_args: list[str] = ()) -> list[list[int]]:
    lat_str = "[" + "\n".join("[" + " ".join(map(str, r)) + "]" for r in rows) + "\n]\n"
    proc = subprocess.run(
        ["flatter", *extra_args],
        input=lat_str, text=True, capture_output=True, check=True,
    )
    out = []
    for line in proc.stdout.splitlines():
        nums = re.findall(r"-?\d+", line)
        if nums:
            out.append([int(x) for x in nums])
    return out
```

---

## Conjugate-Variable Parity-Symmetric Coppersmith for $h_i = a_i p + b_i q$

### Problem Pattern
Given RSA modulus $n = p q$ and $k \ge 3$ linear hints:
$$h_i = a_i p + b_i q, \qquad 0 \le a_i, b_i < B,$$
where $B$ is too large for simple orthogonal-lattice or 2-hint attacks (up to $B \lesssim n^{1/3}$, e.g. $B \approx 2^{624}$ for 2048-bit $n$).

### Key Algebraic Trick: Conjugates
Introduce the unknown **conjugate** values:
$$u_i = a_i p - b_i q.$$
Observe two exact facts:
1. **Tight bounds**: $|u_i| \le h_i$ (since $a_i, b_i \ge 0$).
2. **Modular identities modulo $n = pq$**:
   - $h_2 u_0 - h_0 u_2 = 2(a_0 b_2 - a_2 b_0) pq \equiv 0 \pmod{n}$
   - $h_2 u_1 - h_1 u_2 = 2(a_1 b_2 - a_2 b_1) pq \equiv 0 \pmod{n}$
   - $u_2^2 - h_2^2 = -4 a_2 b_2 pq \equiv 0 \pmod{n}$

Define the monic trivariate system modulo $n$ (using $r_0 = h_0 h_2^{-1} \bmod n$, $r_1 = h_1 h_2^{-1} \bmod n$):
$$f_0(X, Y, Z) = X - r_0 Z, \qquad f_1(X, Y, Z) = Y - r_1 Z, \qquad f_2(X, Y, Z) = Z^2 - h_2^2.$$
Both $\pm(h_0, h_1, h_2)$ and $\pm(u_0, u_1, u_2)$ are small roots of $(f_0, f_1, f_2) \equiv 0 \pmod{n}$ with bounds $(h_0, h_1, h_2)$.

### Parity-Symmetric Shift Lattice & Gröbner-Free Kernel Extraction
1. **Even-degree shifts**: For even total degrees $d = 2, 4, \dots, D$ (e.g. $D=6$ gives dim $49$, $D=8$ gives dim $94$, $D=10$ gives dim $160$):
   for every triple $(x, y, z)$ with $x + y + z = d$, form
   $$g_{x,y,z}(X, Y, Z) = f_0^x \, f_1^y \, f_2^{\lfloor z/2 \rfloor} \, Z^{z \bmod 2},$$
   which vanishes modulo $n^{k}$ at both $\pm(h_0, h_1, h_2)$ and $\pm(u_0, u_1, u_2)$, where $k = x + y + \lfloor z/2 \rfloor$.
2. **Eliminate the trivial root $(h_0, h_1, h_2)$**:
   Every shift $g_{x,y,z}$ is an **even** polynomial (only even-degree monomials appear). Evaluating at $(h_0, h_1, h_2)$ and $(u_0, u_1, u_2)$ creates a 2-dimensional kernel over $\mathbb{Q}$. **Drop the constant term** (subtract $g(0, 0, 0)$) from every polynomial; the matrix becomes square ($N \times N$, e.g. $160 \times 160$ for $D=10$), and the difference vector
   $$v_{(i,j,l)} = \left(\frac{u_0}{h_0}\right)^i \left(\frac{u_1}{h_1}\right)^j \left(\frac{u_2}{h_2}\right)^l - 1$$
   spans the **unique 1-dimensional right kernel** of the reduced short rows!
3. **Exact integer scaling**:
   - Multiply row $(x, y, z)$ by $n^{D - k}$ (clearing denominators so every row represents $g / n^k$ scaled by $n^D$).
   - Multiply column $(i, j, l)$ by the exact weight $W_{(i,j,l)} = h_0^i h_1^j h_2^l$.
   - Order both rows and columns by increasing `(d, x, y)` so the matrix is strictly lower triangular, apply centered triangular size reduction, and pipe to `flatter`.
4. **No Gröbner basis required**:
   - Take the first $N - 1$ reduced rows (the last row is the non-vanishing outlier) and compute their exact 1D integer right kernel with `python-flint`:
     ```python
     import flint, math
     sub = flint.fmpz_mat(red_rows[:N - 1])
     ns_mat, rank = sub.nullspace()
     v = [int(ns_mat[i, 0]) for i in range(N)]
     ```
   - Read off the degree-2 and degree-4 pure-$Z$ coordinates:
     $$v_{(0,0,2)} \propto \left(\frac{u_2}{h_2}\right)^2 - 1, \qquad v_{(0,0,4)} \propto \left(\frac{u_2}{h_2}\right)^4 - 1 = \left(\left(\frac{u_2}{h_2}\right)^2 - 1\right)\left(\left(\frac{u_2}{h_2}\right)^2 + 1\right).$$
   - Therefore the exact rational number
     $$\frac{v_{(0,0,4)} - v_{(0,0,2)}}{v_{(0,0,2)}} = \left(\frac{u_2}{h_2}\right)^2 = \frac{s^2}{d^2}$$
     is a **perfect square** in $\mathbb{Q}$! Take `math.isqrt` of the reduced numerator and denominator to obtain $|u_2|/h_2 = s/d$, then factor $n$ immediately via:
     $$p = \gcd(n,\; h_2 \cdot d + h_2 \cdot s) \quad (\text{since } h_2 + u_2 = 2 a_2 p).$$

### Degree Selection & Timing Guide
- Start by testing the theoretical Coppersmith bound for even $D$: for $B \approx n^\gamma$ ($\gamma = \log_n B$), check $\gamma < 0.305$ at $D=10$ (dim 160, ~2 min with `flatter`), $\gamma < 0.29$ at $D=8$ (dim 94, ~22 s), $\gamma < 0.26$ at $D=6$ (dim 49, ~4 s).
- Always verify `sn * sn == num and sd * sd == den`, `1 < p < n`, `n % p == 0`, and re-encrypt the decrypted plaintext to confirm `pow(m, e, n) == c`.
