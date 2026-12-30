# XXH3-128 Long-Input Internals & Pure-Python Cryptanalysis Recipes

## 1. Public XXH3-128 Specification (Long Mode, `len > 240`)

```python
SECRET_DEFAULT = [
    0xb8, 0xfe, 0x6c, 0x39, 0x23, 0xa4, 0x4b, 0xbe, 0x7c, 0x01, 0x81, 0x2c, 0xf7, 0x21, 0xad, 0x1c,
    0xde, 0xd4, 0x6d, 0xe9, 0x83, 0x90, 0x97, 0xdb, 0x72, 0x40, 0xa4, 0xa4, 0xb7, 0xb3, 0x67, 0x1f,
    0xcb, 0x79, 0xe6, 0x4e, 0xcc, 0xc0, 0xe5, 0x78, 0x82, 0x5a, 0xd0, 0x7d, 0xcc, 0xff, 0x72, 0x21,
    0xb8, 0x08, 0x46, 0x74, 0xf7, 0x43, 0x24, 0x8e, 0xe0, 0x35, 0x90, 0xe6, 0x81, 0x3a, 0x26, 0x4c,
    0x3c, 0x28, 0x52, 0xbb, 0x91, 0xc3, 0x00, 0xcb, 0x88, 0xd0, 0x65, 0x8b, 0x1b, 0x53, 0x2e, 0xa3,
    0x71, 0x64, 0x48, 0x97, 0xa2, 0x0d, 0xf9, 0x4e, 0x38, 0x19, 0xef, 0x46, 0xa9, 0xde, 0xac, 0xd8,
    0xa8, 0xfa, 0x76, 0x3f, 0xe3, 0x9c, 0x34, 0x3f, 0xf9, 0xdc, 0xbb, 0xc7, 0xc7, 0x0b, 0x4f, 0x1d,
    0x8a, 0x51, 0xe0, 0x4b, 0xcd, 0xb4, 0x59, 0x31, 0xc8, 0x9f, 0x7e, 0xc9, 0xd9, 0x78, 0x73, 0x64,
    0xea, 0xc5, 0xac, 0x83, 0x34, 0xd3, 0xeb, 0xc3, 0xc5, 0x81, 0xa0, 0xff, 0xfa, 0x13, 0x63, 0xeb,
    0x17, 0x0d, 0xdd, 0x51, 0xb7, 0xf0, 0xda, 0x49, 0xd3, 0x16, 0x55, 0x26, 0x29, 0xd4, 0x68, 0x9e,
    0x2b, 0x16, 0xbe, 0x58, 0x7d, 0x47, 0xa1, 0xfc, 0x8f, 0xf8, 0xb8, 0xd1, 0x7a, 0xd0, 0x31, 0xce,
    0x45, 0xcb, 0x3a, 0x8f, 0x95, 0x16, 0x04, 0x28, 0xaf, 0xd7, 0xfb, 0xca, 0xbb, 0x4b, 0x40, 0x7e,
]
PRIME32_1, PRIME32_2, PRIME32_3 = 0x9E3779B1, 0x85EBCA77, 0xC2B2AE3D
PRIME64_1 = 0x9E3779B185EBCA87
PRIME64_2 = 0xC2B2AE3D27D4EB4F
PRIME64_3 = 0x165667B19E3779F9
PRIME64_4 = 0x85EBCA77C2B2AE63
PRIME64_5 = 0x27D4EB2F165667C5
PRIME_MX1 = 0x165667919E3779F9
M64 = (1 << 64) - 1

def u64(buf, off=0):
    return int.from_bytes(buf[off:off+8], "little")

def derive_secret(seed: int) -> bytearray:
    out = bytearray()
    for i in range(12):
        even = (u64(bytes(SECRET_DEFAULT), 16*i) + seed) & M64
        odd  = (u64(bytes(SECRET_DEFAULT), 16*i + 8) - seed) & M64
        out += even.to_bytes(8, "little") + odd.to_bytes(8, "little")
    return out

def acc_512(acc, stripe, sec):
    for i in range(8):
        inp = u64(stripe, 8*i)
        acc[i ^ 1] = (acc[i ^ 1] + inp) & M64
        x = inp ^ u64(sec, 8*i)
        acc[i] = (acc[i] + (x >> 32) * (x & 0xFFFFFFFF)) & M64

def avalanche(h):
    h ^= h >> 37
    h = (h * PRIME_MX1) & M64
    h ^= h >> 32
    return h

def merge_accs(acc, key, start):
    res = start & M64
    for i in range(4):
        p = (acc[2*i] ^ u64(key, 16*i)) * (acc[2*i+1] ^ u64(key, 16*i+8))
        res = (res + ((p >> 64) ^ p)) & M64
    return avalanche(res)

def xxh3_128_1024(data: bytes, secret: bytes) -> bytes:
    assert len(data) == 1024  # nb_blocks=0, nb_stripes=15, no scramble_acc
    acc = [PRIME32_3, PRIME64_1, PRIME64_2, PRIME64_3,
           PRIME64_4, PRIME32_2, PRIME64_5, PRIME32_1]
    for s in range(15):
        acc_512(acc, data[64*s:64*s+64], secret[8*s:])
    acc_512(acc, data[-64:], secret[-71:])
    lo = merge_accs(acc, secret[11:], (len(data) * PRIME64_1) & M64)
    hi = merge_accs(acc, secret[-75:], (~(len(data) * PRIME64_2)) & M64)
    return (lo | (hi << 64)).to_bytes(16, "big")
```

## 2. Saturated Short Right-Kernel Basis (Pure Python + `flint`, No SageMath)

To find short integer vectors `v` of length `n = 15` orthogonal to `[1, -1, 1, -1, ...]` and `s_lo_adjusted[:15]`:
- **Never** use raw `flint.fmpz_mat.nullspace()` directly (its columns are not short and may have common factors).
- Instead, build an `(n x (n+2))` orthogonal-constraint lattice with large weight `W = 2**64` and run `flint.fmpz_mat.lll()`:

```python
import flint

def short_kernel_vectors(s_lo_adj_15: list[int], bound: int = 16) -> list[list[int]]:
    n = 15
    W = 1 << 64
    M = flint.fmpz_mat(n, n + 2)
    for i in range(n):
        M[i, i] = 1
        M[i, n] = (1 if i % 2 == 0 else -1) * W
        M[i, n + 1] = s_lo_adj_15[i] * W
    L = M.lll()
    vecs = []
    for r in range(n):
        if int(L[r, n]) == 0 and int(L[r, n + 1]) == 0:
            v = [int(L[r, j]) for j in range(n)]
            if any(v) and max(abs(x) for x in v) < bound:
                vecs.append(v)
    return vecs
```

## 3. Differential Carry-Interval Seed Recovery (Stage 1)

Use the self-contained Stage 1 routine below directly (the `u = (1 << (k+1)) // 3` bit-extension test has zero same-prefix false positives; do not waste turns re-proving it — wire it straight to the oracle and verify the recovered 64-bit seed on one fresh query):

```python
import random

def try_find_collision(v, s_nib, bound=16):
    if max(abs(x) for x in v) >= bound:
        return None
    nz = [i for i, x in enumerate(v) if x != 0]
    split = nz[len(nz) // 2]
    left_map = {}
    for _ in range(256):
        s, t = 0, []
        for i in range(split):
            lo, hi = max(0, -v[i]), min(bound - 1, bound - 1 - v[i])
            u = random.randint(lo, hi)
            t.append(u)
            s += ((u + v[i]) ^ s_nib[i]) - (u ^ s_nib[i])
        left_map[s] = t
    for _ in range(256):
        s, t = 0, []
        for i in range(split, 15):
            lo, hi = max(0, -v[i]), min(bound - 1, bound - 1 - v[i])
            u = random.randint(lo, hi)
            t.append(u)
            s += ((u + v[i]) ^ s_nib[i]) - (u ^ s_nib[i])
        if -s in left_map:
            return left_map[-s] + t
    return None

def crack_xxh3_seed(oracle_fn) -> int:
    sec_u64 = [u64(bytes(SECRET_DEFAULT), 8 * i) for i in range(24)]
    pts = sorted(
        [0, (1 << 32) - 1]
        + [(1 << 32) - (sec_u64[2 * i] & 0xFFFFFFFF) for i in range(8)]
        + [sec_u64[2 * i + 1] & 0xFFFFFFFF for i in range(8)]
    )

    def secret_nibs(seed_tmp, shift):
        out = []
        for i in range(12):
            out.append(((sec_u64[2 * i] + seed_tmp) >> shift) & 0xF)
            out.append(((sec_u64[2 * i + 1] - seed_tmp) >> shift) & 0xF)
        return out[:15]

    def check_hi(t, v, s_nib, offset):
        p1 = b"".join((((u ^ s_nib[i]) << (32 + offset)) & M64).to_bytes(8, "little") + b"\x00" * 56 for i, u in enumerate(t)) + b"\x00" * 64
        p2 = b"".join(((((u + v[i]) ^ s_nib[i]) << (32 + offset)) & M64).to_bytes(8, "little") + b"\x00" * 56 for i, u in enumerate(t)) + b"\x00" * 64
        return p1 != p2 and oracle_fn(p1) == oracle_fn(p2)

    for ridx in range(len(pts) - 1):
        seed_lo_mid = (pts[ridx] + pts[ridx + 1]) // 2
        s_adj = []
        for i in range(12):
            e_lo = sec_u64[2 * i] & 0xFFFFFFFF
            s_adj.append(e_lo - (1 << 32) if e_lo + seed_lo_mid >= (1 << 32) else e_lo)
            o_lo = sec_u64[2 * i + 1] & 0xFFFFFFFF
            s_adj.append(o_lo + (1 << 32) if o_lo - seed_lo_mid < 0 else o_lo)
        vecs = short_kernel_vectors(s_adj[:15], bound=16)

        for hi_lo4 in range(16):
            s_nib = secret_nibs(seed_lo_mid + (hi_lo4 << 32), 32)
            ok = True
            for v in vecs:
                t = try_find_collision(v, s_nib)
                if t is not None and not check_hi(t, v, s_nib, 0):
                    ok = False
                    break
            if not ok:
                continue
            seed_hi, k = hi_lo4, 4
            while k < 32:
                found_bit = None
                for nb in (0, 1):
                    s_nib_k = secret_nibs(seed_lo_mid + ((seed_hi | (nb << k)) << 32), 32 + k - 3)
                    good = True
                    for v in vecs:
                        t = try_find_collision(v, s_nib_k)
                        if t is not None and not check_hi(t, v, s_nib_k, k - 3):
                            good = False
                            break
                    if good:
                        found_bit = nb
                        break
                if found_bit is None:
                    break
                seed_hi |= found_bit << k
                k += 1
            if k < 32:
                continue

            # Stage 1b: recover seed_lo bit-by-bit
            seed_tmp = seed_lo_mid + (seed_hi << 32)
            s_hi = []
            for i in range(4):
                s_hi.append(((sec_u64[2 * i] + seed_tmp) >> 32) & 0xFFFFFFFF)
                s_hi.append(((sec_u64[2 * i + 1] - seed_tmp) >> 32) & 0xFFFFFFFF)

            def make_lo_msg(ls):
                ls = list(ls) + [0] * (4 - len(ls))
                u_hi = [s_hi[0], s_hi[1] ^ 1, s_hi[2] ^ 3, s_hi[3]]
                body = b"".join(((u_hi[i] << 32) | ls[i]).to_bytes(8, "little") + b"\x00" * 56 for i in range(4))
                return body + b"\x00" * (1024 - len(body))

            def check_lo(l1, l2):
                d = sum(l1) - sum(l2)
                if abs(d) < (1 << 32):
                    m1, m2 = (make_lo_msg([0] + l1), make_lo_msg([d] + l2)) if d > 0 else (make_lo_msg([-d] + l1), make_lo_msg([0] + l2))
                else:
                    lim = (1 << 32) - 1
                    m1, m2 = (make_lo_msg([0] + l1 + [0]), make_lo_msg([lim] + l2 + [d - lim])) if d > 0 else (make_lo_msg([lim] + l1 + [-d - lim]), make_lo_msg([0] + l2 + [0]))
                return m1 != m2 and oracle_fn(m1) == oracle_fn(m2)

            for bit0 in (0, 1):
                cand, kb = bit0, 1
                while kb < 32:
                    u = (1 << (kb + 1)) // 3
                    mask = (1 << (kb + 1)) - 1
                    found_b = None
                    for nb in (0, 1):
                        st = cand | (nb << kb)
                        s1 = (sec_u64[1] - st) & mask
                        s2 = (sec_u64[2] + st) & mask
                        if check_lo([s1 ^ (3 * u), s2], [s1, s2 ^ u]):
                            found_b = nb
                            break
                    if found_b is None:
                        break
                    cand |= found_b << kb
                    kb += 1
                if kb == 32:
                    return (seed_hi << 32) | cand
    raise RuntimeError("seed recovery failed")
```

## 4. Pure-Python 2D Gauss Reduction + Babai + MITM Folded-Product Solver (Stage 2)

```python
import random

def rshift_inv(val: int, shift: int) -> int:
    res = 0
    for i in range(64):
        bit = (val >> (63 - i)) & 1
        h = bit << (63 - i)
        res |= h
        val ^= h ^ (h >> shift)
    return res

def avalanche_inv(h: int) -> int:
    h = rshift_inv(h, 32)
    h = (h * pow(PRIME_MX1, -1, 1 << 64)) & M64
    return rshift_inv(h, 37)

def gauss_2d(v1, v2):
    # Exact 2D Lagrange/Gauss lattice reduction (no SageMath needed)
    a, b = list(v1), list(v2)
    while True:
        na = a[0]*a[0] + a[1]*a[1]
        nb = b[0]*b[0] + b[1]*b[1]
        if nb < na:
            a, b = b, a
            na, nb = nb, na
        dot = a[0]*b[0] + a[1]*b[1]
        mu = (2 * dot + na) // (2 * na) if dot >= 0 else -((-2 * dot + na) // (2 * na))
        if mu == 0:
            return a, b
        b = [b[0] - mu * a[0], b[1] - mu * a[1]]

def babai_2d(b0, b1, target):
    # Exact rational Gram-Schmidt + Babai nearest plane in 2D
    n0 = b0[0]*b0[0] + b0[1]*b0[1]
    dot01 = b0[0]*b1[0] + b0[1]*b1[1]
    # g1 = b1 - (dot01/n0)*b0; multiply by n0 to stay integer
    g1x = b1[0]*n0 - dot01*b0[0]
    g1y = b1[1]*n0 - dot01*b0[1]
    ng1 = g1x*g1x + g1y*g1y
    sx, sy = target[0], target[1]
    num1 = (sx*g1x + sy*g1y) * n0
    c1 = (2*num1 + ng1) // (2*ng1) if num1 >= 0 else -((-2*num1 + ng1) // (2*ng1))
    sx -= c1 * b1[0]; sy -= c1 * b1[1]
    num0 = sx*b0[0] + sy*b0[1]
    c0 = (2*num0 + n0) // (2*n0) if num0 >= 0 else -((-2*num0 + n0) // (2*n0))
    sx -= c0 * b0[0]; sy -= c0 * b0[1]
    return [target[0] - sx, target[1] - sy]

def solve_fold_sum(m1, m2, m3, target_t):
    TWO64 = 1 << 64
    def gen_table(m):
        b0, b1 = gauss_2d([-TWO64, 1], [m, 0])
        v = b0 if b0[0]*b0[1] >= 0 else b1
        if v[0] < 0:
            v = [-v[0], -v[1]]
        dk = (v[0] + v[1] * TWO64) // m
        res = {}
        bits = 11
        for i in range(1 << bits):
            c = [(1 << (61 - bits)) * i + (1 << 34)] * 2
            cc = babai_2d(b0, b1, c)
            kk = (cc[0] + cc[1] * TWO64) // m
            for _ in range(1 << 11):
                if 0 <= cc[0] < TWO64 and 0 <= cc[1] < TWO64:
                    res[cc[0] ^ cc[1]] = kk
                cc[0] += v[0]; cc[1] += v[1]; kk += dk
        return res

    t1 = gen_table(m1)
    t2 = gen_table(m2)
    mean = 2 * (sum(t1) + sum(t2)) // (len(t1) + len(t2))
    b0, b1 = gauss_2d([-TWO64, 1], [m3, 0])
    for _ in range(200):
        tx = (1 << 61) ^ ((target_t - mean - random.randint(-(1 << 36), 1 << 36)) & M64)
        ty = (1 << 61) + random.randint(1 << 32, 1 << 33)
        cc = babai_2d(b0, b1, [tx, ty])
        if not (0 <= cc[0] < TWO64 and 0 <= cc[1] < TWO64):
            continue
        t0 = (target_t - (cc[0] ^ cc[1])) & M64
        for u, k1 in t1.items():
            rem = (t0 - u) & M64
            if rem in t2:
                k3 = (cc[0] + cc[1] * TWO64) // m3
                return k1, t2[rem], k3
    raise RuntimeError("retry solve_fold_sum")
```

## 5. Two-Stripe Accumulator Preimage Synthesis

1. Compute target 8-lane `acc` from `merge_accs` inversion (`acc[0]=k1[0]^1`, `acc[1]=((t1-start1)&M64)^k1[1]`, `acc[2]=k1[2]`, `acc[4]=k1[4]`, `acc[6]=k1[6]`, and `acc[3,5,7]` from `solve_fold_sum` against `target2`).
2. Fix tail bytes `fake = bytearray(b"a" * 1024)`. Invert the final stripe (`secret[-71:]`, `fake[-64:]`) and stripes `14, 13, ..., 2` backward (`acc[i^1] -= inp`, `acc[i] -= hi32(inp^sec)*lo32(inp^sec)`).
3. Initialize `guess = bytearray(secret[:64] + secret[8:72])`: zero the lower 4 bytes of every 8-byte lane in stripe 0 (`guess[8*i:8*i+4] = b"\x00"*4`) and the upper 4 bytes of every 8-byte lane in stripe 1 (`guess[64+8*i+4:64+8*i+8] = b"\x00"*4`).
4. Run 2 stripes on `guess` from initial `acc0`, compute `diff[j] = (target_acc[j] - acc0[j]) & M64`, write `diff[i^1] & 0xFFFFFFFF` into stripe 0 lower 32 bits (`8*i`) and `diff[i^1] >> 32` into stripe 1 upper 32 bits (`64+8*i+4`).
5. Replace `fake[:128] = guess`, verify `xxh3_128_1024(bytes(fake), secret) == target_digest`, and submit!
