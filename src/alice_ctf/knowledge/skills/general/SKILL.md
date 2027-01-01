---
name: general
description: "General CTF workflow for inspecting attachments, recording evidence, performing minimal verification, and bounded synchronous execution."
metadata:
  category: "general"
  keywords: "[\"CTF\",\"triage\",\"attachments\",\"evidence\",\"verification\",\"remote\",\"workflow\"]"
  source: "{\"path\":\"src/alice_ctf/prompts/skills/general.md\",\"section\":\"# General CTF Skill\",\"start_line\":1,\"end_line\":94,\"sha256\":\"22cc3e43853b1b4ea10e3e8dfa2f13ae8bf49ea7871133bcc9a50150944ee6f7\"}"
  resources: "[\"references/checklist.md\"]"
---

# General CTF Workflow

## Prerequisites
Use when starting a challenge, replanning, or looking for a stable solution path. Start with the challenge metadata and attachments. Targets, credentials, flags, and run results from earlier runs or examples are not facts about the current challenge.

## Workflow
1. Use `list_files`, `read_file`, and `search_files` to inspect attachments, the prompt, and README. Use `file`, `xxd`, or `strings` through `run_command` when format identification is needed. List archives before extracting them.
2. State one hypothesis and the evidence it needs, then run one interpretable check. For long output, inspect the relevant range of a saved artifact instead of printing the entire source again.
3. Put reusable logic in `/work/solve.py` or `/work/helper.py`, label intermediate output, place extracted files in named directories, and preserve the original attachments.
4. Infer HTTP/TCP, host, and port from remote connection text and make one minimal probe. Preserve cookies for HTTP. For interactive protocols, use a deterministic script to record raw traffic and keep reading asynchronous messages after a prompt or ACK.
5. Use `LOCAL_TEST_VALUE` for local placeholders to avoid contaminating candidate detection. Verify candidates with a small check before submission, and preserve passive Web discoveries with their context.
6. After two failed attempts with no new evidence, revisit the prompt, ruled-out hypotheses, and category clues; move to `unknown` or the appropriate specialized Skill.

## Executor Constraints
Each command currently runs in a separate temporary Docker container. Do not rely on a background PID, persistent process, or TCP session across tool calls. Put interactions that require one connection in a single synchronous script with a timeout. This corrects the background-task advice in lines 20–22 of the old source; no background-task tool has been implemented. When outbound network access is enabled, keep external lookups to general techniques, papers, and tool docs rather than searching for original challenge repositories or writeups; when running offline (`--network none` or an internal network), rely exclusively on local analysis and pre-installed tools without retrying external hosts.

## Verification and Failure Handling
Save inputs, exact commands, stdout/stderr artifacts, and the basis for verification. A successful script exit only means the script completed; neither its exit status nor a model's judgment verifies a flag. Check available tools and state concrete limits when dependencies are missing. Recollect environment-dependent evidence after remote state changes.

## On-Demand Reference
`references/checklist.md` preserves other checks from the old text, including encodings, file discipline, PoW, and remote service handling. Load it only when the current task needs those details.

## Source
Adapted only from lines 1–94 (# General CTF Skill) of `src/alice_ctf/prompts/skills/general.md`. Full source file SHA-256: `22cc3e43853b1b4ea10e3e8dfa2f13ae8bf49ea7871133bcc9a50150944ee6f7`. The source provides method guidance, not a real solved challenge or a verified run record.

