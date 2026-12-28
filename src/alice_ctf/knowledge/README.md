# 内置 Skill 与 Case 知识库

本轮只整理项目已有的 8 份 `prompts/skills/*.md`。没有导入外部题库、比赛 writeup 或运行记录，也没有把通用方法包装成已经解出的真实题目。旧文件原样保留为来源档案；运行时通过新库检索、渐进加载。

当前内容为 **13 个 Skill、3 个 Case**。Skill 描述可复用流程；Case 描述具体的适用场景和方法。三个 Case 都是 `kind: method_example`、`status: unverified`，不存在已验证 flag、密钥、secret 或声称成功的比赛结果。

## 内容映射

| 原文件 | 类别 Skill | 拆出的专项 Skill | 方法示例 Case |
| --- | --- | --- | --- |
| `general.md` | `general` | — | — |
| `unknown.md` | `unknown` | — | — |
| `crypto.md` | `crypto` | `rsa-factorization`、`prng-analysis`、`reduced-aes-integral`、`protocol-transcript` | `rsa-known-factor-decryption`、`reduced-aes-delta-set`、`async-protocol-transcript` |
| `web.md` | `web` | `web-session` | — |
| `pwn.md` | `pwn` | — | — |
| `rev.md` | `rev` | — | — |
| `forensics.md` | `forensics` | — | — |
| `misc.md` | `misc` | — | — |

类别 Skill 保留入口判断、执行步骤、验证和转向条件。专项 Skill 从原文件明确的段落提取，避免把整个类别手册反复放进上下文。`references/checklist.md` 保存相应来源片段；Crypto/Web 的类别参考排除了已拆出的专项段落，因此需要那些细节时加载专项 Skill。

## Skill 格式与渐进加载

目录形式为 `skills/<id>/SKILL.md`。`name` 与目录名一致；`description` 描述何时使用。格式参考 [Agent Skills specification](https://agentskills.io/specification)，这里实现的是本项目所需的目录格式和加载约定，不宣称支持该规范之外的任意执行器。

`metadata` 的值均为字符串：

- `category`：类别。
- `keywords`：JSON 字符串数组，含已有内容的中文及英文检索词。
- `source`：JSON 字符串对象，含原文件 `path`、准确的 `section`、`start_line`、`end_line`、`sha256`。
- `resources`：JSON 字符串数组，显式列出允许按需读取的相对资源路径。

索引只需展示目录元数据和摘要；选中后加载 `SKILL.md` 正文，再按需加载参考文件。参考文件没有独立的外部来源，所有片段都能追溯到旧文件的行号和 SHA-256。SHA-256 针对**整个原文件的字节**，行号从 1 开始且包含结束行。更新原来源时需同步重审迁移内容及来源摘要，不应只改 hash 让校验通过。

## Case 格式与真实性

每个 `cases/<id>.yml` 包含 `id`、`title`、`kind`、`status`、`version`、`category`、`summary`、`keywords`、`observed_features`、`prerequisites`、`key_insight`、`solution_steps`、`failed_attempts`、`verification`、`skill_ids`、`artifact_refs` 和 `source`。

本轮 `observed_features` 表示来源文档所描述的**适用模式**，不是一次实际运行的观察。`solution_steps` 表示可尝试的方法，`verification.method` 表示将来需要执行的验证。由于来源没有真实运行证据，`failed_attempts`、`artifact_refs`、`verification.evidence` 都为空，两个 `status` 均为 `unverified`。

检索结果中的方法可以帮助当前解题，但旧案例文本不能当作当前题目的事实、工具结果或候选验证。后续真实解题产物应先形成有来源的草稿，只有审查原始证据与验证结果后才能晋升；本轮未扩充该类内容。

## 已明确的迁移修正

1. `general.md` 第 20–22 行原本建议后台运行、记录 PID 并跨轮次轮询。当前执行器逐命令创建临时 Docker 容器，不支持这样的进程生命周期；新的 `general` 明确要求有超时的同步脚本，同连接交互放在一次调用内。旧段落没有进入新参考资源。
2. `pwn.md` 第 18–20 行包含 flag 样式的本地测试占位。新 Skill 使用 `LOCAL_TEST_VALUE`，参考资源不复制该占位，避免污染候选检测。
3. 原 `crypto.md` 第 80–104 行先宽泛提到少于五轮 AES，随后描述具体四轮测试。新 Skill 将四轮、末轮无 MixColumns、同会话密钥和实际字节布局列为该流程前提，不将具体公式泛化到任意减少轮数的算法。

## 检查与维护

`tests/test_knowledge_content.py` 检查 ID、Skill frontmatter、来源路径/行号/hash、资源片段、Case 到 Skill 的引用、未验证状态，以及打包规则对资料文件的覆盖。运行测试不会访问远程服务、调用模型或执行题目代码。

后续扩充时，先补充有来源的事实再写 Skill/Case；不要为了条目数量创建缺少内容支持的题解。内容扩充和检索算法优化分别记录在项目 `ROADMAP.md`。
