# Built-in Skill Knowledge Library

The original migration adapted the eight `prompts/skills/*.md` files into 13 Skills. The old prompt files remain unchanged as source archives; the runtime searches this library and loads selected Skill bodies and `references/` files progressively. Curated cryptography Skills and method references bring the current inventory to **18 Skills**.

Skills describe reusable workflows and general mathematical/engineering methods, not single-challenge scripts or answers to the current challenge.

## Content Mapping

| Origin | Category Skill | Specialized / Curated Skills |
| --- | --- | --- |
| `general.md` | `general` | — |
| `unknown.md` | `unknown` | — |
| `crypto.md` | `crypto` | `rsa-factorization`, `prng-analysis`, `reduced-aes-integral`, `protocol-transcript` |
| `web.md` | `web` | `web-session` |
| `pwn.md` | `pwn` | — |
| `rev.md` | `rev` | — |
| `forensics.md` | `forensics` | — |
| `misc.md` | `misc` | — |
| Curated crypto guides | — | `lattice-cryptanalysis`, `multivariate-quadratic`, `noncrypto-hash-cryptanalysis`, `ecc-and-signatures`, `symmetric-and-algebraic-crypto` |

Category Skills retain entry criteria, execution steps, verification, and routing conditions. Specialized Skills extract explicit branches rather than loading an entire category guide each time. For migrated Skills, `references/checklist.md` preserves corresponding source excerpts; curated Skills use `references/*.md` for deeper, generalizable method guides loaded on demand.

## Skill Format and Progressive Loading

Skills live at `skills/<id>/SKILL.md`. Each `name` matches its directory, and `description` says when to use it. The format follows the [Agent Skills specification](https://agentskills.io/specification) for the directory and loading conventions needed by this project; this does not claim support for every executor in that specification.

All `metadata` values are strings:

- `category` identifies the category.
- `keywords` is a JSON string array of English retrieval terms.
- `source` is a JSON string object. Migrated entries include the original `path`, exact `section`, `start_line`, `end_line`, and `sha256`; curated entries identify their reference.
- `resources` is a JSON string array listing allowed relative resource paths for on-demand loading.

The index exposes directory metadata and summaries (`skill_catalog`) without loading bodies or resources. After selection, the agent loads `SKILL.md` and then only the needed `references/*.md` files. For migrated Skills, every reference excerpt is traceable to original line numbers and a SHA-256 hash of the **entire original file's bytes** (one-based, inclusive). If an original source changes, review the migrated content and provenance together; changing the hash alone is insufficient.

## Authoring Discipline

- Keep Skills and `references/*.md` **general**: document mathematical preconditions, algorithmic recipes, failure modes, and explicit *"When NOT to apply"* guards rather than challenge-specific narratives, hardcoded parameters, or flag strings.
- Never treat retrieved Skill text as facts, tool results, or candidate verification for the active challenge.

## Corrections Made During Migration

1. Lines 20–22 of the original `general.md` recommended background execution and polling a PID across turns. The current executor starts a temporary Docker container per command and cannot preserve that process lifecycle. The new `general` Skill requires a synchronous script with a timeout for same-connection interaction; the old advice was excluded from its reference resource.
2. Lines 18–20 of the original `pwn.md` included a flag-shaped local test placeholder. The new Skill uses `LOCAL_TEST_VALUE`, and its reference does not copy the old placeholder, avoiding candidate contamination.
3. Lines 80–104 of the original `crypto.md` first mention fewer than five AES rounds and then describe a specific four-round test. The new Skill requires four rounds, no final MixColumns, one session key, and the actual byte layout; it does not generalize that test to every reduced-round construction.

## Checks and Maintenance

`tests/test_knowledge_content.py` checks Skill IDs, frontmatter, source paths/lines/hashes, resource excerpts, and package-data coverage. The tests do not access remote services, call a model, or execute challenge code.
