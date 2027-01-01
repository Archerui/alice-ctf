---
name: symmetric-and-algebraic-crypto
description: "General attacks on symmetric ciphers, AEAD modes, custom S-boxes, and reduced-round permutations: AES-GCM nonce reuse with partial-tag/length-shift leaks, weak/affine custom S-box collapse, and reduced-round Keccak cube sums / Reed-Muller Schur-square duality."
metadata:
  category: "crypto"
  keywords: "[\"AES-GCM\", \"GCM\", \"GHASH\", \"nonce reuse\", \"partial tag\", \"GF(2)\", \"UTF-8\", \"custom S-box\", \"affine S-box\", \"Keccak\", \"sponge\", \"cube sum\", \"Reed-Muller\", \"Schur square\", \"HSSP\", \"16-byte nonce\"]"
  source: "{\"type\":\"curated_writeup\",\"reference\":\"General symmetric AEAD, custom S-box algebraic collapse, and Reed-Muller/cube-sum cryptanalysis patterns\"}"
  resources: "[]"
---

# Symmetric AEAD, Custom S-Box & Algebraic Permutation Cryptanalysis

## Prerequisites

- Use when a challenge involves AES-GCM nonce reuse (including partial tag leaks or non-12-byte nonces), custom AES S-boxes / modified block ciphers, or reduced-round low-degree permutations (Keccak / sponge / Boolean-polynomial leaks).
- Always verify bit-reflection / endianness conventions (`GF(2^128)` polynomial $x^{128}+x^7+x^2+x+1$, MSB-first in GCM) on a local synthetic test before querying any remote oracle.

## Workflow

### 1. AES-GCM Nonce Reuse (Full or Partial Tag Leaks)
- **Standard full-tag nonce reuse**: XORing two tags of equal-length ciphertexts cancels $E_K(J_0)$ and yields a univariate polynomial in $H = E_K(0^{128})$ over $\mathbb{F}_{2^{128}}$; factor in Sage (`GF(2^128)['x'].roots()`) to recover $H$ and forge arbitrary tags.
- **Partial-tag leaks (e.g. half-tags / alternating nibbles)**: Multiplication by a known field delta $\Delta$ is **$\mathbb{F}_2$-linear** on the 128 bits of $H^k$. Two independent equal-length tag differences give 128 linear equations over $\mathbb{F}_2$ for $X = H^k$; invert the $k$-th power in $\mathbb{F}_{2^{128}}$ (e.g. $H = X^{2^{126}}$ for $k=4$).
- **Shifted adjacent-length queries (e.g. Unicode/UTF-8 prefix length control)**: Shifting a repeated secret suffix by 1 byte cancels almost all reused CTR keystream bytes, leaving only 1 fresh CTR byte per pair and linear $\mathbb{F}_2$ equations on the secret.
- **Sparse-bit enumeration over $\mathbb{F}_2$ affine spaces**: When a $\mathbb{F}_2$ linear system leaves a ~40–50 dimensional affine space constrained by a small alphabet (such as lowercase hex ASCII), **do not throw it into Z3/SAT/BDD**—identify a sparse indicator bit (e.g. bit 3 = 1 only for `'8'`/`'9'`, prob $1/8$), put those bits last in RREF column order (if 1–2 become pivots, enforce them as extra constraints rather than aborting!), enumerate low Hamming weights ($w = 0..5$) with bitmask Gaussian elimination, and filter candidates via $E_K(0) = H$.
- **Non-12-byte GCM nonce**: For a 16-byte nonce $N$, PyCryptodome computes $J_0 = \operatorname{GHASH}_H(N \parallel 0^{64} \parallel \text{len}(128)) = N H^2 \oplus 128 H$, so once $J_0$ and $H$ are known, $N = (J_0 \oplus 128 H) H^{-2}$.

### 2. Custom / Modified Block Ciphers & S-Boxes
- Before building generic differential/linear attacks, **always inspect custom S-boxes and round functions algebraically**:
  - Check whether the S-box is affine over $\mathbb{F}_2^8$, low algebraic degree, involutive, or has small cycle structure; an affine S-box collapses multi-round AES into a single $\mathbb{F}_2$-linear map recoverable from 128 chosen plaintexts.
  - Check if key-schedule / PRNG seeding (e.g. MT19937 `init_by_array`) leaks or allows seed synthesis.

### 3. Low-Degree Permutations (Reduced-Round Keccak) & Reed-Muller Structure
- **Cube sums**: Because Keccak's $\chi$ layer has algebraic degree 2, $r$ rounds have degree $\le 2^r$ (e.g. 3 rounds $\le 8$). Summing (XORing) outputs over an affine $(2^r - 1)$-dimensional cube annihilates higher-degree terms and yields $\mathbb{F}_2$-linear equations in the internal state bits.
- **Reed-Muller Schur-square duality**: Random evaluations of degree-$<d$ Boolean monomials form $\operatorname{RM}(d-1, m)$ codewords, which remain invariant under unknown byte/label permutations. Taking componentwise (Schur) products climbs degree ($\operatorname{RM}(r, m)^2 = \operatorname{RM}(2r, m)$), and taking the dual ($\operatorname{RM}(m-2, m)^\perp = \operatorname{RM}(1, m)$) recovers affine coordinates of shuffled labels up to an invertible linear map.

## Verification & Failure Handling
- Self-test every $\mathbb{F}_{2^{128}}$ / GCM / cipher primitive locally against known keys before contacting a remote service.
- Do **not** blindly apply sparse-bit enumeration if the secret bytes are uniformly random binary (not constrained to a small ASCII alphabet).
