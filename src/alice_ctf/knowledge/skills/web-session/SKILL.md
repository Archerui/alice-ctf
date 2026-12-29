---
name: web-session
description: "Test CTF Web identity and session hypotheses from cookies, JWTs, roles, and user IDs while maintaining a replayable session baseline."
metadata:
  category: "web"
  keywords: "[\"web\",\"session\",\"identity\",\"authentication\",\"JWT\",\"cookie\",\"HMAC\",\"role\",\"IDOR\",\"authorization\"]"
  source: "{\"path\":\"src/alice_ctf/prompts/skills/web.md\",\"section\":\"Auth/session:\",\"start_line\":23,\"end_line\":29,\"sha256\":\"14dbad768b78dbb6a7be3f059c00682a786781b35d1e106e52e0fa6093119f87\"}"
  resources: "[\"references/checklist.md\"]"
---

# Web Identity and Session Difference Checks

## Prerequisites
A concrete Web entry point and normal request are known, with clues involving cookies/JWTs, roles, user IDs, or login/reset flows.

## Workflow
1. Inspect cookie or JWT structure offline. Preserve a normal session and response baseline with `requests.Session()` or a curl cookie jar.
2. Choose checks based on the application's actual implementation: JWT algorithm and signature verification, weak HMAC secrets, key confusion, supported kid/JKU handling, or the key source for signed cookies.
3. Use routes/source and normal responses to check roles, user IDs, mass assignment, reset tokens, object access, and host-header trust.
4. Change only one relevant field at a time and record the request, response, and identity context. Put a working path in a repeatable session script.

## Verification and Failure Handling
An editable field or decodable token does not show that the server trusts it. Prove impact with the server response to the target operation and compare it with the baseline. Switch to Crypto if the real obstacle is a cryptographic construction; stop applying a check when no relevant handling path exists.

## On-Demand Reference
`references/checklist.md` preserves the original Auth/session passage. See `web` for request baselines and endpoint mapping.

## Source
Adapted only from lines 23–29 (Auth/session:) of `src/alice_ctf/prompts/skills/web.md`. Full source file SHA-256: `14dbad768b78dbb6a7be3f059c00682a786781b35d1e106e52e0fa6093119f87`. The source provides method guidance, not a real solved challenge or a verified run record.

