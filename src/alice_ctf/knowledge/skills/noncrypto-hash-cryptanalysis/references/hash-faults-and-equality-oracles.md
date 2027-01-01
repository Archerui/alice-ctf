# SHA-256 Fault Bridges & Equality-Oracle Carry Automata

Reusable sub-primitives for hash fault-injection and equality-only oracle challenges. Verify exact challenge structure before applying.

---

## 1. Single-Block SHA-256 8-Round Bridge & Linear $\sigma_0$ Inversion

**When to apply**: A single-block ($\le 55$-byte) SHA-256 secret is queried under faults that expose two internal states separated by **8 rounds** (for example, a 24-round early-stop fault giving `state24` plus a schedule-zeroing fault where $W[16..63] = 0$, allowing 48 exact backward rounds from the final digest to recover `state16`).

**When NOT to apply**: Multi-block secrets with unknown intermediate chaining state, or faults separated by $> 8$ rounds without known schedule words.

**Method**:
1. Undo the final feed-forward (`state[i] = (digest[i] - IV[i]) mod 2^32`).
2. Rewind any trailing rounds whose schedule words $W[t]$ are known (e.g. $W[16..63] = 0$) using the exact inverse SHA-256 step.
3. Across an 8-round gap (`state_t` $\to$ `state_{t+8}`), every register shifts through once, so each injected schedule word $W[t..t+7]$ is **uniquely determined in closed form** by rearranging $T_1 = e_{\text{new}} - d_{\text{old}} \pmod{2^{32}}$ (do **not** use Z3/SAT!).
4. Run the message schedule backward:
   $$W[t-16] = W[t] - \sigma_1(W[t-2]) - W[t-7] - \sigma_0(W[t-15]) \pmod{2^{32}}.$$
   Whenever a missing word appears only inside $\sigma_0(x) = \operatorname{ROTR}(x,7) \oplus \operatorname{ROTR}(x,18) \oplus (x \gg 3)$, build the $32 \times 32$ $\mathbb{F}_2$ matrix of $\sigma_0$ and invert it to recover $x$ in milliseconds.
5. Verify the recovered message against every queried (and unfaulted) digest.

---

## 2. Carry-Automaton Reduction for Modular Equality-Only Oracles

**When to apply**: An equality-only oracle (`H(m1) == H(m2)`) on a keyed hash with additive/subtractive secret words (`C[2i] + seed`, `C[2i+1] - seed`) allows crafting balanced message pairs whose raw additive terms cancel, reducing the equality bit to testing $G(\text{guess}) = G(\text{seed})$ where $G(s) = \operatorname{low32}(C_1 \pm s) \oplus \operatorname{low32}(C_2 \pm s)$.

**When NOT to apply**: Direct digest outputs are available (use differential carry-interval collision attack in `references/xxh3-128-internals-and-attack.md` instead, which needs far fewer queries).

**Method**:
1. Notice $x \oplus (x + D)$ or $x \oplus (T - x)$ depends bit-by-bit only on a **1-bit carry/borrow state** (a 2-state finite automaton over bits $0..31$).
2. Pick the constant pair with the smallest image size of $G$, use the 2-state carry automaton to enumerate one representative per equivalence class, batch-query the equality oracle to identify the matching bucket, and intersect with a second carry map to recover `seed mod 2^32`.
3. Propagate exact carries from `seed mod 2^32` into the upper 32 bits and repeat for `seed >> 32`, disambiguating final candidates against any known digest.
4. For XXH3-128 preimage synthesis once `seed` is known, prefer keeping **3 free fold64 pairs** so the 2-second pure-CPU 2D Gauss/Babai + MITM solver (`references/xxh3-128-internals-and-attack.md`) avoids any $2^{32}$ claw search.
