# ECC Signature, Threshold MPC, and CSIDH Isogeny Attack Primitives

## 1. ECDSA Polynomial Nonce Recurrence (Kudelski Polynonce)

Distinguish **index polynomial** ($k_i = P(i)$) from **nonce recurrence** ($k_{i+1} = f(k_i) \pmod n$).

- Express each nonce as a linear polynomial in the unknown private key $d$ over $R = \mathbb{F}_n[d]$:
  $$k_i(d) = s_i^{-1} (z_i + r_i d) \in \mathbb{F}_n[d].$$
- For candidate recurrence degree $D \in \{1, 2, 3, 4\}$ (requiring $\ge D + 3$ signatures), any $D + 2$ consecutive transitions $(k_i, k_{i+1})$ lie on $y = \sum_{j=0}^D c_j x^j$, making the $(D+2)\times(D+2)$ matrix
  $$M(d) = \begin{bmatrix} 1 & k_i(d) & \cdots & k_i(d)^D & k_{i+1}(d) \end{bmatrix}_{i=0}^{D+1}$$
  singular.
- Compute `poly = matrix(R, rows).det()` in Sage and iterate over `root, _ in poly.roots()` (`< 0.1s`). Verify `int(root) * G == Q` and confirm Lagrange interpolation of $(k_i, k_{i+1})$ holds for all remaining transitions.
- If signatures may have low-$s$ normalization, test raw $s_i$ first, then sign flips $n - s_i$ on the first $D+3$ signatures.

---

## 2. Concurrent Blind Schnorr Polynomial-Time ROS Attack (Eurocrypt 2021)

When a blind Schnorr oracle over an order-$n$ group ($\ell = \lceil \log_2 n \rceil$, e.g. 256 for secp256k1) allows $\ge \ell$ simultaneously open sessions, forge $\ell + 1$ valid signatures on distinct messages in seconds (never attempt exponential Wagner $k$-tree when $\ell$ concurrent sessions are allowed):

1. Open $\ell$ concurrent sessions (pipeline commands if possible) to obtain commitments $R_0, \dots, R_{\ell-1}$.
2. For each $i \in [0, \ell)$, pick two distinct messages $(m_{i,0}, m_{i,1})$ and hash $c_{i,0} = H(R_i, m_{i,0}) \bmod n$, $c_{i,1} = H(R_i, m_{i,1}) \bmod n$ (re-roll if equal).
3. Build the affine bit-selector:
   $$a_i = 2^i \cdot (c_{i,1} - c_{i,0})^{-1} \bmod n, \qquad k = -\sum_{i=0}^{\ell-1} a_i c_{i,0} \bmod n.$$
4. For verification equation $s G = R + H(R, m) X$, form the forged commitment **before** selecting any bits:
   $$R_f = \sum_{i=0}^{\ell-1} a_i R_i + k G - k X$$
   (if verification uses $s G = R - c X$, flip signs accordingly).
5. Pick a fresh message $m_f$ distinct from all $m_{i, b}$, compute $c_f = H(R_f, m_f) \bmod n$, read bits $b_i = (c_f \gg i) \& 1$, send challenge $c_{i, b_i}$ to session $i$ to obtain $s_i$, and combine:
   $$s_f = \left(k + \sum_{i=0}^{\ell-1} a_i s_i\right) \bmod n.$$
6. Locally verify `s_f * G == R_f + c_f * X` and all $\ell$ individual signatures before calling `submit`.

---

## 3. Threshold ECDSA / Paillier MPC Smooth-Modulus CRT Leakage

In Paillier-based threshold signing (e.g. CGGMP21 Aff-G / MtA) where a peer submits its own Paillier modulus $N$ and the verifier skips or weakens the no-small-factors / Blum-integer proof:
- Supply a malicious Paillier modulus $N$ containing small smooth prime factors $p_1, p_2, \dots$ whose discrete logs / Fiat-Shamir checks are controllable, or extract secret share residues $x \bmod p_j$ from protocol responses across sessions.
- Combine exact residues via CRT (or combine partial modular residues with Kannan HNP if bounded error remains) to reconstruct the secret share $x$, verifying $x G$ against the public share commitment.

---

## 4. CSIDH 4-Isogeny Commutativity (CI-HNP, ePrint 2023/1409)

For supersingular Montgomery curve $E_A: y^2 = x^3 + A x^2 + x$ over $\mathbb{F}_p$ ($p \equiv 3 \pmod 4$), its two rational 4-isogenous Montgomery curves are:
$$A_1 = 2 \frac{A + 6}{2 - A} \bmod p, \qquad A_2 = 2 \frac{A - 6}{A + 2} \bmod p.$$
Because 4-isogenies commute with the odd-degree CSIDH class-group action:
1. Query the MSB-leak oracle on $(A, B)$, $(A_1, B)$, and $(A_2, B)$ to obtain high bits $H_1, H_2, H_3$ (leaving $k$ unknown LSBs, centered by adding `half = 1 << (k - 1)` so $|x|, |y|, |z| \le \text{half}$).
2. The three centered unknowns satisfy three bilinear relations mod $p$:
   - $f_1 = (H_1+x)(H_2+y) + 2(H_1+x) - 2(H_2+y) + 12 \equiv 0 \pmod p$
   - $f_2 = (H_3+z)(H_2+y) + 2(H_2+y) - 2(H_3+z) + 12 \equiv 0 \pmod p$
   - $f_3 = (H_1+x)(H_3+z) - 2(H_1+x) + 2(H_3+z) + 12 \equiv 0 \pmod p$
3. Solve either with `cuso.find_small_roots([f1, f2, f3], bounds, modulus=p)` OR via box-monomial `ideal^3` HNF (`0 <= e1, e2, e3 <= 3`, 64 monomials) + `flatter` + 30-bit prime modular Gröbner bases + centered CRT (see `lattice-cryptanalysis` `references/advanced-coppersmith-and-lwe.md`). Verify all three congruences mod $p$ and reconstruct $A_{\text{shared}} = H_1 + x_0$.
