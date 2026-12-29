---
name: web
description: "Triage HTTP/API Web CTF challenges with minimal checks of routes, sessions, inputs, uploads, templates, and browser clues."
metadata:
  category: "web"
  keywords: "[\"web\",\"HTTP\",\"API\",\"website\",\"SSRF\",\"SQL\",\"SSTI\",\"XSS\",\"cookie\",\"upload\"]"
  source: "{\"path\":\"src/alice_ctf/prompts/skills/web.md\",\"section\":\"# Web Skill\",\"start_line\":1,\"end_line\":76,\"sha256\":\"14dbad768b78dbb6a7be3f059c00682a786781b35d1e106e52e0fa6093119f87\"}"
  resources: "[\"references/checklist.md\"]"
---

# Web Entry Points and Evidence Checks

## Prerequisites
Use when the challenge entry point is HTTP, an API, frontend code, identity logic, templates, file upload, or an explicitly described admin bot.

## Workflow
1. Request the entry point named by the challenge. Save response headers, status, and a short body excerpt. Keep the session with a cookie jar or `requests.Session()`.
2. Map known endpoints from HTML forms, JS fetch calls, links, source code, and API docs. Save a normal-request baseline and identify the framework and parameter-handling path.
3. Load `web-session` when identity, cookies, or JWTs are key clues. For other branches, use evidence to choose SQL/NoSQL, file path/upload, template/code, SSRF, or client-side checks.
4. Use targeted checks from the reference to reproduce one input/response difference first. Put requests, session state, parsing, and final retrieval in a replayable script.
5. Interact with the service specified by the challenge. If a site only distributes a binary or pcap, download it and route to the appropriate category.

## Verification and Failure Handling
Compare normal and test responses in the same session, preserving response content and environment details. Flag-shaped text on a page is not verification; identify the endpoint and trigger conditions. After failure, revisit source code and request differences instead of expanding scans without a purpose.

## On-Demand Reference
`references/checklist.md` preserves the original Web branches; identity and session details live in `web-session`.

## Source
Adapted only from lines 1–76 (# Web Skill) of `src/alice_ctf/prompts/skills/web.md`. Full source file SHA-256: `14dbad768b78dbb6a7be3f059c00682a786781b35d1e106e52e0fa6093119f87`. The source provides method guidance, not a real solved challenge or a verified run record.

