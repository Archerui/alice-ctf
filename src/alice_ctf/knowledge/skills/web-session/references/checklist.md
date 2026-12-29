# Source Checklist

Source: `src/alice_ctf/prompts/skills/web.md`; full source file SHA-256: `14dbad768b78dbb6a7be3f059c00682a786781b35d1e106e52e0fa6093119f87`.

The passages below come from existing project documents and are for on-demand reference. Evidence from the current challenge and the executor constraints in SKILL.md take precedence.

## Original lines 23–29

Auth/session:
- Inspect cookies and JWTs offline.
- JWT checks: `alg=none`, weak HMAC secret, key confusion, missing verification,
  `kid` path traversal or JKU abuse when the app supports it.
- Flask/Django/Rails/Express signed cookies may use weak secrets in CTFs.
- Look for role fields, user IDs, mass assignment, reset-token predictability,
  IDOR, and host-header trust.

