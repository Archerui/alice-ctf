# 来源检查表

来源：`src/alice_ctf/prompts/skills/web.md`；原文件 SHA-256：`14dbad768b78dbb6a7be3f059c00682a786781b35d1e106e52e0fa6093119f87`。

下列段落来自项目已有文档，仅按需参考；当前题目证据和 SKILL.md 中的执行器约束优先。

## 原文 23–29 行

Auth/session:
- Inspect cookies and JWTs offline.
- JWT checks: `alg=none`, weak HMAC secret, key confusion, missing verification,
  `kid` path traversal or JKU abuse when the app supports it.
- Flask/Django/Rails/Express signed cookies may use weak secrets in CTFs.
- Look for role fields, user IDs, mass assignment, reset-token predictability,
  IDOR, and host-header trust.

