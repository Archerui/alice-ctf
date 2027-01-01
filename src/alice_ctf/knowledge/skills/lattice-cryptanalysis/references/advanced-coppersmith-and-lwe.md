# Advanced Coppersmith, LWE, and Quadratic-Form Lattice Patterns

General, challenge-independent primitives for the `crypto` sandbox (`sage`, `cuso`, `flatter`, `fpylll`, `python-flint`, `msolve`, `z3-solver`). Always verify preconditions against the current challenge source before applying any template below.

---

## 1. Distinct-Exponent RSA Broadcast via CRT Coppersmith

**When to apply**: Multiple moduli $n_1, \dots, n_k$ encrypt the same message $m$ (or known affine transforms $a_i m + b_i$) under distinct small public exponents $e_i$ (e.g. $e_i \in \{3, 5, 7\}$) where plain Håstad ($e$ identical) does not apply directly.

**When NOT to apply**: Random per-ciphertext padding (OAEP/PKCS#1 v1.5) or large exponents $e_i$ where $\sum 1/e_i \ll 1$.

**Method**:
1. Let $d = \max_i e_i$ and $N = \prod_i n_i$. For each ciphertext, lift $f_i(x) = x^{e_i} - c_i$ (or $x^{d - e_i}(x^{e_i} - c_i)$) to degree $d$, and combine via CRT mod $N$ into a single monic degree-$d$ polynomial $F(x) \equiv 0 \pmod N$ with root $m < N^{1/d}$.
2. Build the Howgrave-Graham shift lattice for $F(x)$ modulo $N^s$, reduce with `flatter`, and extract $(x - m)$ via pairwise polynomial GCD (`flint.fmpz_poly.gcd` or Sage `gcd`) across the top ~12 shortest reduced rows (never rely only on row 0).
3. Verify `pow(m, e_i, n_i) == c_i` for every modulus.

---

## 2. Balanced Kannan Embedding + BKZ Escalation for LWE / Rounded Inner Products

**When to apply**: Linearized modular leaks $A s + q z - y = e$ with small secret $s \in [-B_s, B_s]^n$ and bounded/rounded error $e \in [-B_e, B_e]^m$ (such as quotient leaks $h_i = (\langle r_i, u_i \rangle \bmod q) // b$ where $v_i = u_i + c_i s$), with $m \ge n$ samples under the **same** secret $s$.

**When NOT to apply**: Samples drawn from different ephemeral keys (verify whether each download/request mints a fresh secret), or dimensions/noise levels where the Gaussian heuristic exceeds the target norm even at BKZ-40+.

**Method**:
1. Center the interval error: for $b h_i \le (B_i - A_i \cdot s) \bmod q < b(h_i + 1)$, set $y_i = (B_i - b h_i - b//2) \bmod q$ so $|e_i| \le b/2$.
2. Compute standard deviations $\sigma_e \approx b / \sqrt{12}$ and $\sigma_s \approx \sqrt{B_s(B_s+1)/3}$. Set weight $W = \operatorname{round}(\sigma_e / \sigma_s)$ and embedding constant $M = \operatorname{round}(\sigma_e)$.
3. Build the $(n + m + 1) \times (n + m + 1)$ Kannan matrix `[[W*I_n, A^T, 0], [0, q*I_m, 0], [0, y, M]]`.
4. **Never stop at `flatter` / LLL alone on dim ~100–160**: use `LLL` or `flatter` only as fast pre-reduction, then immediately run `fpylll` `BKZ.reduction(L, BKZ.Param(block_size=18, max_loops=3))` → `block_size=24` → `28` → `32`.
5. Check every reduced row with $|r_{-1}| = M$ by extracting $s_j = \operatorname{round}(-\operatorname{sgn}(r_{-1}) r_j / W)$, checking $|s_j| \le B_s$, all $m$ inequalities, and any independent MAC/tag.

---

## 3. Reducible Cyclotomic Ring-LWE Quotient Projection + RREF Lifting

**When to apply**: Negacyclic Ring-LWE $B \equiv a \cdot s + e \pmod{Q, x^N + 1}$ where $N = k \cdot r$ has an odd divisor $r > 1$ (so $x^k + 1 \mid x^N + 1$ over $\mathbb{Z}$), especially when paired with auxiliary exact modular linear constraints $M s \equiv u \pmod P$.

**When NOT to apply**: Power-of-two cyclotomic rings $N = 2^t$ ($x^{2^t} + 1$ is irreducible over $\mathbb{Q}$).

**Method**:
1. Project $a, B$ modulo $x^k + 1$: $a'[i] = \sum_{m=0}^{r-1} (-1)^m a[i + m k] \bmod Q$, $B'[i] = \sum_{m=0}^{r-1} (-1)^m B[i + m k] \bmod Q$. This collapses the secret to $k$ coordinates $t_i = \sum_{m=0}^{r-1} (-1)^m s_{i+mk} \in [-r B_s, r B_s]$ and shrinks the Kannan dimension from $2N+1$ to $2k+1$.
2. Compute RREF of $[M \mid u]$ over $\mathbb{F}_P$ (`flint.nmod_mat(aug, P).rref()`) to expose sparse/disjoint variable blocks.
3. Recover $t$ on the smaller $2k+1$ Kannan lattice (`flatter` + BKZ), then lift $t$ back to $s$ using the RREF-sparse mod-$P$ constraints in Z3/backtracking.

---

## 4. Exact Interval Shrinking for Chosen-Multiplier Noisy Linear Oracles

**When to apply**: Interactive noisy linear oracle $z_i = m_i \delta + e_i \pmod q$ ($|e_i| \le E$) where the attacker controls the multipliers $m_i$ (even behind a magnitude filter such as $|m_i| \ge q/8$).

**When NOT to apply**: Fixed/random non-attacker-chosen multipliers $m_i$ (use standard HNP Kannan embedding instead).

**Method**:
- Do **not** run slow BKZ when you can choose $m_i$: track an exact interval $\delta \in [L, U]$.
- At each step pick a multiplier $c$ roughly $\lfloor q / (2 (U - L)) \rfloor$ so $c \cdot [L, U]$ spans a known sub-interval of $\mathbb{Z}_q$ without wrap ambiguity, and shrink $[L, U]$ by factor $\sim q / (2E)$ per query (recovering $\delta$ in milliseconds).
- If the oracle enforces a filter $|m_i| \ge B$, smuggle a small odd effective multiplier $c$ via $m = (q + c)/2 \pmod q$ (so $2 m \delta \equiv c \delta \pmod q$ up to one half-$q$ bit, resolved from the current interval).

---

## 5. Consecutive Finite-Difference Elimination + `cuso` Multivariate Coppersmith

**When to apply**: Chosen-input truncated modular rational oracle $z(t) = v \cdot (u + t)^{-1} \pmod p$ returning top $k$ bits per query ($m \ge 6$–$8$ queries), where naive linearization creates unsolvable bilinear terms $u \cdot e_i$.

**When NOT to apply**: Random/uncontrollable inputs $t_i$, or known numerator $v$ (known $v$ is already linear in $u$).

**Method**:
1. Query consecutive inputs $t_i = i$ ($i = 0 \dots m-1$) in one live session and center $C_i = h_i B + B//2$ ($B = 2^{n-k}$).
2. Take alternating binomial finite differences $S_j = \sum_{i=j}^{m-1} (-1)^{m-1-i} \binom{m-1-j}{i-j} z_i \pmod p$ for $j = 0 \dots m-1$. Numerator $v$ cancels completely, leaving the sparse recurrence:
   $$(m - 1 - j) S_{j+1} \equiv (x - j) S_j \pmod p \qquad (x = -u \bmod p).$$
3. Write $S_j = A_j + d_j$ with $|d_j| \le (\sum_i |\text{co}_{j,i}|)(B//2) + 1$ and call `cuso.find_small_roots(rels, bounds, modulus=p, use_graph_optimization=False, allow_partial_solutions=True)` with `bounds[x] = (0, p)`.
4. Reconstruct $S_j = A_j + d_j$, then $x = (m-1) S_1 S_0^{-1} \bmod p$, $u = -x \bmod p$, $v = S_{m-1}(u + m - 1) \bmod p$, and verify all $m$ high-bit prefixes before submitting.

---

## 6. Fast Multivariate Coppersmith Root Extraction: Modular Gröbner + Centered CRT

**When to apply**: Any multivariate Coppersmith lattice (`flatter` / `LLL`) yielding $\ge 3$ short integer polynomials $g_1, \dots, g_r \in \mathbb{Z}[x_1, \dots, x_d]$ that vanish at a small root $(x_1^*, \dots, x_d^*)$ with $|x_i^*| \le X$, where `Ideal(...).groebner_basis()` over $\mathbb{Q}$ or nested `resultant()` over $\mathbb{Z}$ hangs due to coefficient blowup.

**Method**:
1. Loop over 30-bit primes $q_i = \text{next\_prime}(2^{30})$ (Singular/Sage Gröbner bases over $\mathbb{F}_{q_i}$ for $q_i < 2^{31}$ take milliseconds!).
2. In `Rp = PolynomialRing(GF(q_i), ...)`, compute `G = Rp.ideal([Rp(g) for g in short_polys[:12]]).groebner_basis()`.
3. When `G` is linear (`[x_1 - r_1, ..., x_d - r_d]`), record residues $(r_1, \dots, r_d) \bmod q_i$ until $\prod q_i > 4 X$.
4. Combine residues via centered CRT into exact signed integers and verify against the original modular relations.

---

## 7. Symmetric EC Addition XHS22 Lattice + 2-adic Beam Search

**When to apply**: Truncated elliptic-curve LCG / walk coordinates $x(P_0 + i G) - r_i$ with $|r_i| \le \Delta$.

**Method**:
- Pair symmetric points $P_{c \pm m}$ around a center $P_c$ using the symmetric EC addition identities so $n$ equations introduce only $n+1$ unknowns $(r_c, y_1, \dots, y_n)$ instead of $2n$.
- Reduce the resulting Coppersmith/linearization lattice with `flatter`, and if a low-bit branch remains (e.g. mod $2^k$ lifting), use a bounded 2-adic beam search filtered by curve membership.

---

## 8. Positive-Definite Integral Quadratic Form Forgery (`Q.LLL_gram()`)

**When to apply**: Forging an integer vector $x$ satisfying $x^\top Q x = t$ for a high-dimensional positive-definite integral Gram matrix $Q$ obfuscated by unimodular congruence $U^\top Q_0 U$.

**When NOT to apply**: Indefinite quadratic forms or small dimensions ($n \le 4$) where direct enumeration / Cornacchia applies.

**Method**:
1. Use Sage's native `L = Q.LLL_gram(); Q_red = L.T * Q * L` (never waste turns fighting `fpylll` `GSO.Mat(gram=True)`). For $n \approx 144$, run `LLL_gram()` **once** and cache `(L, Q_red)` to disk (`~2–3m`).
2. Maintain a $Q_{\text{red}}$-orthogonal complement via `right_kernel_LLL(V * Q_red)` using `algorithm="flatter"` (`~2.5s`). **Never re-run full $n \times n$ `LLL_gram()` on every orthogonal complement**—the `flatter` kernel basis already has short norms; if needed, run `LLL_gram()` only on the 20–30 shortest rows (`<0.2s`).
3. Apply index-$p$ binary sublattice descent ($a + 2bd + cd^2 \equiv 0 \pmod p \implies D_p = \begin{pmatrix}1 & d \\ 0 & p\end{pmatrix}$, $M' = \frac{1}{p} D_p M D_p^\top$) twice to construct a small scaled diagonal subform $p_1 p_2 \operatorname{diag}(r, 1)$, then solve $x^\top Q x = t$ via congruence lifting + prime Cornacchia descent and verify `x * Q * x == t` exactly over $\mathbb{Z}$.
