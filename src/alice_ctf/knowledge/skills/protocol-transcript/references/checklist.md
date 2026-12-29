# Source Checklist

Source: `src/alice_ctf/prompts/skills/crypto.md`; full source file SHA-256: `5071cdb2ea828c613f46c3482fd48fe4087a0a7959b6d42a5b7458308833d777`.

The passages below come from existing project documents and are for on-demand reference. Evidence from the current challenge and the executor constraints in SKILL.md take precedence.

## Original lines 128–156

Protocol crypto / source-heavy services:
- Treat Rust/Go/Python service source as a protocol specification, not as a
  document to reread forever. After one focused pass over the message formats,
  state machines, sender checks, and final success condition, write a driver
  script that captures a raw transcript and tests one hypothesis.
- Preserve exact lines from the live service. For text protocols, parse and save
  channel names, usernames, nonces, identifiers, public parameters, shares,
  commitments, cookies, and acknowledgements. Continue reading after `ACK`;
  important data may arrive asynchronously.
- Distinguish "can send command" from "command has protocol authority". If a
  release, decrypt, sign, or reveal request depends on the sender identity, test
  the check with one command and then pivot to spoofing, reconnect, state-machine,
  or committee/role-change logic instead of repeating the same request.
- When the remote wrapper creates an already-connected player, do not try to
  run the bundled client blindly against the public host. Script the wrapped
  stdin/stdout protocol directly unless the source proves that a second external
  connection is possible.
- For Shamir/Feldman/committee protocols, first record `(identifier, q, g,
  commitments, participant list, own share)` from the transcript. Then inspect
  only the handlers for release/recommittee/recovery and test whether messages
  are authenticated by sender, key index, nonce, and channel.
- If a source pass has already revealed the final input is a recovered secret,
  keep the script open through the whole lifecycle: collect transcript, trigger
  the protocol transition, recover or verify the secret, send `GOODBYE` or the
  service's exit command, then submit the recovered secret at the final prompt.
- Good next actions for this class are `write /work/solve.py`, `run transcript
  probe`, `parse response`, `test one protocol hypothesis`, and `add verifier`.
  Bad loops are repeated `cat`, `sed`, or `grep` over the same source without a
  new line-number target.

