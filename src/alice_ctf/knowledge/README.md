# Built-in Skill and Case Knowledge Library

The original migration adapted the eight existing `prompts/skills/*.md` files into 13 Skills and three method-example Cases. The old prompt files remain unchanged as source archives; the runtime searches this library and loads selected content progressively. The current working tree also contains a lattice cryptanalysis Skill and a perturbed-semiprime Case from a curated writeup, bringing the inventory to **14 Skills and four Cases**.

Skills describe reusable workflows. Cases describe applicable scenarios and methods, not answers to the current challenge. All four Cases have `kind: method_example` and `status: unverified`; none contains a verified flag, key, secret, or claimed successful challenge run.

## Content Mapping

| Original file | Category Skill | Specialized Skills | Method-example Cases |
| --- | --- | --- | --- |
| `general.md` | `general` | — | — |
| `unknown.md` | `unknown` | — | — |
| `crypto.md` | `crypto` | `rsa-factorization`, `prng-analysis`, `reduced-aes-integral`, `protocol-transcript` | `rsa-known-factor-decryption`, `reduced-aes-delta-set`, `async-protocol-transcript` |
| `web.md` | `web` | `web-session` | — |
| `pwn.md` | `pwn` | — | — |
| `rev.md` | `rev` | — | — |
| `forensics.md` | `forensics` | — | — |
| `misc.md` | `misc` | — | — |
| Curated lattice writeup | — | `lattice-cryptanalysis` | `perturbed-semiprime-lattice` |

Category Skills retain entry criteria, execution steps, verification, and routing conditions. Specialized Skills extract explicit branches from the source rather than loading an entire category guide each time. The `references/checklist.md` files preserve corresponding source excerpts. The Crypto and Web category references omit branches moved to specialized Skills; load those Skills for the details.

## Skill Format and Progressive Loading

Skills live at `skills/<id>/SKILL.md`. Each `name` matches its directory, and `description` says when to use it. The format follows the [Agent Skills specification](https://agentskills.io/specification) for the directory and loading conventions needed by this project; this does not claim support for every executor in that specification.

All `metadata` values are strings:

- `category` identifies the category.
- `keywords` is a JSON string array of English retrieval terms.
- `source` is a JSON string object. Migrated entries include the original `path`, exact `section`, `start_line`, `end_line`, and `sha256`; curated entries identify their reference.
- `resources` is a JSON string array listing allowed relative resource paths for on-demand loading.

The index can show directory metadata and summaries without loading bodies or resources. After selection, load `SKILL.md` and then only the needed reference files. For migrated Skills, every reference excerpt is traceable to original line numbers and a SHA-256 hash of the **entire original file's bytes**. Line numbers are one-based and inclusive. If an original source changes, review the migrated content and provenance together; changing the hash alone is insufficient.

## Case Format and Evidence

Each `cases/<id>.yml` contains `id`, `title`, `kind`, `status`, `version`, `category`, `summary`, `keywords`, `observed_features`, `prerequisites`, `key_insight`, `solution_steps`, `failed_attempts`, `verification`, `skill_ids`, `artifact_refs`, and `source`.

For migrated Cases, `observed_features` describes **applicable patterns** from source documentation, not observations from an actual run. `solution_steps` are suggested methods, and `verification.method` states checks to perform later. Because the sources contain no real run evidence, `failed_attempts`, `artifact_refs`, and `verification.evidence` are empty and both status fields remain `unverified`. The curated lattice Case likewise remains unverified and includes method-level failure modes, not a verified challenge run.

Retrieved methods may help solve a current challenge, but old Case text cannot serve as facts, tool results, or candidate verification for that challenge. A later real run should first produce a source-addressable draft; promote it only after reviewing original evidence and verification results.

## Corrections Made During Migration

1. Lines 20–22 of the original `general.md` recommended background execution and polling a PID across turns. The current executor starts a temporary Docker container per command and cannot preserve that process lifecycle. The new `general` Skill requires a synchronous script with a timeout for same-connection interaction; the old advice was excluded from its reference resource.
2. Lines 18–20 of the original `pwn.md` included a flag-shaped local test placeholder. The new Skill uses `LOCAL_TEST_VALUE`, and its reference does not copy the old placeholder, avoiding candidate contamination.
3. Lines 80–104 of the original `crypto.md` first mention fewer than five AES rounds and then describe a specific four-round test. The new Skill requires four rounds, no final MixColumns, one session key, and the actual byte layout; it does not generalize that test to every reduced-round construction.

## Checks and Maintenance

`tests/test_knowledge_content.py` checks IDs, Skill frontmatter, source paths/lines/hashes, resource excerpts, Case-to-Skill links, unverified status, and package-data coverage. The tests do not access remote services, call a model, or execute challenge code.

When expanding the library, add source-backed facts before writing a Skill or Case. Do not create solved-challenge narratives merely to increase the entry count. Track content expansion and retrieval algorithm changes separately in `ROADMAP.md`.
