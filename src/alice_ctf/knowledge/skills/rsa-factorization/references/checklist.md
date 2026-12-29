# Source Checklist

Source: `src/alice_ctf/prompts/skills/crypto.md`; full source file SHA-256: `5071cdb2ea828c613f46c3482fd48fe4087a0a7959b6d42a5b7458308833d777`.

The passages below come from existing project documents and are for on-demand reference. Evidence from the current challenge and the executor constraints in SKILL.md take precedence.

## Original lines 25–71

RSA checklist:
- Parse key material: `openssl rsa -pubin -in key.pub -text -noout` when present.
- Print bit lengths for `n`, `e`, and ciphertext.
- Online first: if `n`, `e`, and `c` are available, query FactorDB before
  spending time on local factorization. Prefer the built-in helper so long
  integers are parsed from files instead of copied by hand:
  `rsa_factordb --file chall.py`.
  If the values are spread across multiple files, assign them once in
  `/work/solve.py` by parsing source text or pasting carefully, then run
  `rsa_factordb --n "$n" --e "$e" --c "$c"`.
  If the helper prints `decrypt_status: ok`, inspect `plaintext_utf8`,
  `plaintext_repr`, and any `flag:` line, then submit the flag.
- Do not manually retype large RSA constants into multiple commands. Extract
  them from files with regex or keep them in one script to avoid transcription
  mistakes.
- Direct API fallback, only if `rsa_factordb` is missing or unsuitable:
  `curl -sG --data-urlencode "query=$n" https://factordb.com/api | jq .`.
  Status `FF` with numeric factors is enough to compute phi and decrypt.
- Estimate difficulty before burning steps. A product of two random 256-bit
  primes is a 512-bit semiprime; pure Pollard rho/Fermat/trial division is not a
  realistic path unless there is a weakness.
- Check installed tools in this order: `python3 -c 'import sympy, gmpy2'`,
  `which ecm`, `which QuadraticSieve`.
- Use `sympy.factorint(n)` for small/special factors and as a quick oracle.
- Use `ecm` for medium-sized factors or smoothness; it is not a general NFS
  replacement for balanced random semiprimes.
- Ubuntu's `flintqs` package exposes the command `QuadraticSieve`; try it for
  quadratic-sieve attempts on medium composites. Keep it under the command
  timeout and report if it cannot finish or crashes on the input.
- If the modulus is a balanced random semiprime and no NFS/FactorDB/Sage/CADO
  path is available, say that the available local tools are insufficient rather
  than looping on Pollard rho.
- Command templates:
  - `timeout 20 python3 - <<'PY' ... import sympy; print(sympy.factorint(n, limit=1000000)) ... PY`
  - `printf '%s\n' "$n" | timeout 30 ecm -pm1 1000000`
  - `printf '%s\n' "$n" | timeout 30 ecm -c 20 1000000`
  - `printf '%s\n' "$n" | timeout 30 QuadraticSieve`
  - If these fail on a balanced 512-bit semiprime, finish with a clear limitation.
- Try small `n` factorization with Python/sympy if available.
- Try `e=3` low-exponent cube root when `m^e < n`.
- Try common modulus if multiple ciphertexts share `n`.
- Try Hastad broadcast for same plaintext under multiple moduli.
- Try Fermat when primes are close.
- Try Wiener when `d` may be small.
- Try shared primes by computing GCD across moduli.
- If `dp`, `dq`, `qinv`, `phi`, or leaked prime bits appear, derive the private key.
- If no library exists, implement with `pow(c, d, n)` and integer root helpers.

