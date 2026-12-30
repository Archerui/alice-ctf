# 2-adic LLL Annihilating-Vector Lifting for Truncated / Self-XOR Power-of-2 LCGs

Pure Python reference using `fpylll` (no SageMath required).

## Problem Model

A power-of-2 LCG with modulus $2^W$ (commonly $W = 256$ or $128$):
$$s_{i+1} = (a \cdot s_i + b) \bmod 2^W$$
where the output leaks a nonlinear / bit-folded function of $s_i$, such as:
- **Self-XOR half output**: $z_i = (s_i \gg (W/2)) \oplus (s_i \bmod 2^{W/2})$
- **State-dependent bit rotation**: $y_i = \mathrm{ror}(z_i, r_i, W)$ where $r_i$ depends on a few low bits of $s_i$ (e.g. $r_i = (s_i \gg c) \bmod W$)

**Why direct SAT/SMT fails**: Encoding 50+ steps of 256-bit modular multiplication `(a * s + b) mod 2^256` directly into Z3 or Boolector creates massive multiplier circuits that time out. Instead, exploit the 2-adic / algebraic structure.

## Stage 1 — Peel Off State-Dependent Bit Rotations (If Present)

When $y_i = \mathrm{ror}(z_i, r_i, W)$ and $z_i$ fits in $W/2$ bits (top $W/2$ bits are zero):
1. For each output $y_i$, build the candidate rotation set:
   $$R_i = \{ r \in [0, W) \mid (\mathrm{rol}(y_i, r, W) \gg (W/2)) == 0 \}$$
   In practice $|R_i|$ is tiny (typically 1–10).
2. If $r_i = (s_i \gg c) \bmod W$ depends only on the lowest $k = c + \log_2 W$ bits of $s_i$, then $x_i = s_i \bmod 2^k$ itself obeys a tiny LCG modulo $2^k$:
   $$x_{i+1} = (a \cdot x_i + b) \bmod 2^k$$
3. Pick an anchor index $i_0$ where $|R_{i_0}| \cdot |R_{i_0+1}|$ is smallest. Enumerate $(r_{i_0}, r_{i_0+1}) \in R_{i_0} \times R_{i_0+1}$ and the $c$ missing bottom bits of $x_{i_0}$ and $x_{i_0+1}$ ($2^{2c}$ choices). Each pair uniquely fixes $b \bmod 2^k = (x_{i_0+1} - a x_{i_0}) \bmod 2^k$.
4. Propagate forward and backward across all $N$ outputs and require $((x_i \gg c) \bmod W) \in R_i$ for every $i$. This narrows the rotation sequence to 1–2 candidates in milliseconds and gives:
   - Unrotated self-XOR observations $z_i = \mathrm{rol}(y_i, r_i, W)$
   - Exact low-bit seed/increment constraints $(s_1 \bmod 2^k, b \bmod 2^k)$!

## Stage 2 — 2-adic LLL Annihilating-Vector Lifting for `(lo(s_1), b mod 2^(W/2))`

Let $h = W/2$ (e.g. $h = 128$), $x_i = s_i \bmod 2^h$, and $u_i = s_i \gg h$.
Because $z_i = u_i \oplus x_i$, knowing a candidate $(x_1, b_{\text{lo}}) \bmod 2^t$ fixes $x_i \bmod 2^t$ for all $i = 1, \dots, N$, and therefore fixes the bottom $t$ bits of the upper half:
$$u_i \bmod 2^t = (z_i \oplus x_i) \bmod 2^t$$
Meanwhile, the exact LCG recurrence on full $W$-bit states implies that the upper halves satisfy an almost-linear recurrence with tiny 1-bit/bounded carries:
$$u_{i+1} \approx a u_i + \text{carry}_i \pmod{2^h}$$
More precisely, on the full $W$-bit states, for any integer weight vector $\mathbf{w} = (w_0, \dots, w_{N-2})$ such that:
$$\sum_{j=0}^{N-2} w_j a^j \equiv 0 \pmod{2^{h + t}}$$
multiplying consecutive differences $d_j = s_{j+2} - s_{j+1} = a^j (s_2 - s_1) \pmod{2^W}$ by $w_j$ yields:
$$\sum_{j=0}^{N-2} w_j d_j \equiv 0 \pmod{2^{h+t}}$$
Splitting $s_j = 2^h u_j + x_j$:
$$2^h \sum_{j=0}^{N-2} w_j (u_{j+2} - u_{j+1}) + \sum_{j=0}^{N-2} w_j (x_{j+2} - x_{j+1}) \equiv 0 \pmod{2^{h+t}}$$
Dividing by $2^h$ (note the second sum is bounded in magnitude by $\|\mathbf{w}\|_1 \cdot 2^h$, so its quotient by $2^h$ is bounded by $\|\mathbf{w}\|_1$!):
$$\left| \left(\sum_{j=0}^{N-2} w_j (u_{j+2} - u_{j+1}) + \left\lfloor \frac{\sum w_j (x_{j+2} - x_{j+1})}{2^h} \right\rfloor\right) \bmod^{\pm} 2^t \right| \le \text{small bound } O(\|\mathbf{w}\|_1)$$
When only the bottom $t$ bits of $(x_1, b_{\text{lo}})$ are known:
- For the **true** $(x_1 \bmod 2^t, b_{\text{lo}} \bmod 2^t)$, the expression $\sum_j w_j (u_{j+2} - u_{j+1}) \bmod^{\pm} 2^t$ stays **very small** (bounded by $\sum |w_j| \ll 2^t$ because the contribution of the unknown upper bits of $x_j$ after dividing by $2^h$ is at most $\|\mathbf{w}\|_1$)!
- For a **wrong** guess, $u_j = z_j \oplus x_j$ gets scrambled at bit positions $< t$, so the sum behaves uniformly random modulo $2^t$ and fails the small-residual filter!

### Finding Short Annihilating Weight Vectors with `fpylll`

To find a pack of short vectors $\mathbf{w} \in \mathbb{Z}^m$ ($m = N - 1$) satisfying $\sum_{j=0}^{m-1} w_j a^j \equiv 0 \pmod{2^{h+t}}$:

```python
from fpylll import IntegerMatrix, LLL, FPLLL

def find_annihilating_vectors(a: int, m: int, mod_bits: int, max_vecs: int = 4) -> list[list[int]]:
    """Find short integer vectors w of length m with sum(w[j] * a^j) == 0 (mod 2^mod_bits)."""
    M_mod = 1 << mod_bits
    # (m + 1) x (m + 1) lattice: col 0 is scaled congruence residue, cols 1..m are w[0..m-1]
    scale = 1 << (mod_bits // 2 + 16)
    B = IntegerMatrix(m + 1, m + 1)
    B[0, 0] = M_mod * scale
    pow_a = 1
    for j in range(m):
        B[j + 1, 0] = pow_a * scale
        B[j + 1, j + 1] = 1
        pow_a = (pow_a * a) % M_mod

    FPLLL.set_precision(max(192, mod_bits + 64))
    LLL.reduction(B, float_type="mpfr", precision=max(192, mod_bits + 64))

    vecs = []
    for i in range(m + 1):
        if int(B[i, 0]) != 0:
            continue
        w = [int(B[i, j + 1]) for j in range(m)]
        if any(w):
            # Verify exact congruence
            if sum(w[j] * pow(a, j, M_mod) for j in range(m)) % M_mod == 0:
                vecs.append(w)
        if len(vecs) >= max_vecs:
            break
    return vecs
```

### Bit-Chunk Lifting Loop (Small-$N$ Friendly)

1. Start from $t_0 = \max(16, k)$ (lift any known low $k$ bits from Stage 1 up to $t_0$ and filter immediately with a pack of 3–4 short vectors at `mod_bits = h + t_0`).
2. Step $t \to t + \Delta$ with chunk size $\Delta = 4$ (when $N \le 64$) or $\Delta = 8$ (when $N \ge 80$), all the way up to $t = h$:
   - Precompute 3–6 short annihilating vectors $\mathbf{w}$ at modulus $2^{h + t}$ (note: reuse/precompute once per layer!).
   - Expand each surviving $(x_1, b_{\text{lo}}) \bmod 2^{t - \Delta}$ by $2^\Delta \times 2^\Delta$ choices of the next $\Delta$ bits of $x_1$ and $b_{\text{lo}}$.
   - For each candidate, compute $x_i = (a x_{i-1} + b_{\text{lo}}) \bmod 2^t$, $u_i = (z_i \oplus x_i) \bmod 2^t$, and check for EVERY vector $\mathbf{w}$ in the pack:
     $$\left|\left(\sum_{j=0}^{m-1} w_j (u_{j+2} - u_{j+1})\right) \bmod^{\pm} 2^t\right| \le \sum_{j=0}^{m-1} |w_j|$$
     (With $x_j \in [0, 2^h)$, the term $\sum w_j (x_{j+2} - x_{j+1}) / 2^h$ is strictly bounded by $\sum |w_j|$!)
   - Because each independent vector eliminates $\sim 1 - 2\|\mathbf{w}\|_1 / 2^t$ of wrong candidates, 3–6 vectors keep the survivor list tiny (tens to hundreds) at every layer.

## Stage 3 — Recover Full `(b, seed)` & Verify

Once $t = h$, each surviving $(x_1, b_{\text{lo}})$ directly determines the full $W$-bit states:
- $s_1 = ((z_1 \oplus x_1) \ll h) \mid x_1$
- $x_2 = (a x_1 + b_{\text{lo}}) \bmod 2^h$, $s_2 = ((z_2 \oplus x_2) \ll h) \mid x_2$
- $b = (s_2 - a s_1) \bmod 2^W$
- Replay the full $W$-bit LCG from $s_1$ across all $N$ outputs and check exact match on every $y_i$.
- Invert $s_1 \equiv a \cdot \text{seed} + b \pmod{2^W}$ (handle even $a$ by dividing out $g = \gcd(a, 2^W)$ and testing all $g$ preimages) and verify against the challenge hash / ciphertext / oracle!
