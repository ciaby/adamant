# 社区基准自动合并与 /review

[English](../../ci/community-automerge.md)

两个 workflow（社区自动合并与 `/review` 评论）通过 `tools/llm_review.py`（urllib，无依赖）调用 OpenAI 兼容模型。

## 社区自动合并

`community.yml`（在 `pull_request` 上，无 secrets）持续校验表格。`community-review.yml`（在 `pull_request_target` 上）决定一个
触及 `docs/community/` 的 pull request 会发生什么。它只检出 base commit，并通过 API 把该 pull request 的运行文件当作数据读取；
head 的任何内容都不运行。

顺序，由 workflow 和 `llm_review.decide` 强制执行：

1. **关卡**（`tools/community_gate.py`，无 secrets）。任何失败都停在这里：不调用模型，打标签 `community-needs-changes`
   并附一条说明原因的评论。
   - 只有 `docs/community/runs/` 下的文件发生变化（`MODEL/ID.json`，每个一行），且每个是被新增、修改或删除。其他一切都是
     失败并给出原因，包括 `preset.json` 和 `docs/community/benchmarks.json`。被修改或新增的文件必须对 `check_benchmarks.py`
     有效：逐字节的自家格式，文件以其模型 slug 的文件夹和它设置的 id 命名，且没有其他文件带同样的设置（submitter、model、
     quant 和 hardware）。至多新增或修改 12 个文件。base 是分支开始的提交（merge base），从该提交的
     `docs/community/runs/` 读取。每种改动做什么：
     - 新增的文件是一行新的；
     - 修改的文件是一行更新，像新行一样检查；只有当 pull request 作者的登录名在修改前后都是该行的 `submitter` 时
       （不区分大小写）它才能自动合并，否则交给一个人（`community-needs-review`）；
     - 删除的文件总是交给一个人；
   - `preset` 是 `community-1`（`submitter` 是显示名，可能不同于 PR 作者；模型评审拒绝滥用的一个）；
   - 自由文本（submitter、notes、cpu、quant、GPU 名称、engine_args）没有链接、域名、`@`、标记字符或不可见/方向字符，
     保持在它的长度上限内，且从不说 LOSSY；
   - `engine_args` 只含 `--gpu`、`--gpu-mode`、`--gpu-share`、`--max-context` 和 `--kv`，且取值有效（预设自己的参数；
     `basalt-bench --community` 拒绝任何其他标志）；
   - `commit` 是 `origin/main` 的祖先，所以它是本仓库的一个构建；
   - 数字，对每个新增或修改的文件：`decode_tps` 与 `prefill_16k_tps` 在同一个模型更早的最低行与最高行之外的 2.5 倍以内，
     GPU 名称与 GPU 数量；decode 至多 2000、prefill 至多 40000 tok/s；`prefill_64k_tps / prefill_16k_tps` 在 0.3 到 6 之间。
     没有更早行的卡或模型没有可比的东西，所以不调用模型就交给一个人。
2. **模型评审**（只在关卡通过之后，`tools/llm_review.py`）。它看到新增与修改的行和检查结果，reasoning effort 为 `none`，
   temperature 为 0，行被声明为不受信任的数据。它回答 `{"verdict": "auto_merge" | "needs_human" | "reject", "reason": "..."}`；
   其他任何情况、超时、API 错误或缺少 key 都是 `needs_human`。它只能下调：那一次合并需要一个通过的关卡和一个 `auto_merge`。
3. **执行**（`community_apply.py`，job `act`）。
   - `auto_merge`：squash-merge，钉在评审过的 head commit 上（`--match-head-commit`），用 App token。
   - `needs_human`：打标签 `community-needs-review` 并向 jesdga95 发一个评审请求。
   - `reject`：打标签 `community-rejected` 和一条中性的评论。pull request 从不被关闭。

`COMMUNITY_AUTOMERGE`：只有确切的值 `live` 才合并。未设置、`shadow`、`test` 或拼写错误都是 shadow：只有标签、评审请求和评论
（一个本会合并的行得到 `community-auto-merge` 和一条评论；在 live 下它得到同样的标签并被合并）。shadow 评论以模式和为什么什么
都没合并结尾；live 评论没有模式说明。

安全模型：评审从 base 代码运行，secrets 只在那一个模型步骤里；fork 的 pull request 不能改变运行什么。job 有最小的
`permissions`（决定的 job 是只读的；执行的 job 没有 `contents: write`）；合并 token 是只在合并运行中铸造的 GitHub App token；
评论使用第二个只限定于 pull request 的 App token。模型输出只选择一个标签。评论中显示的原因被剥去链接、提及和标记。Actions 按
SHA 钉住。

### 设置（一次，在 GitHub 上）

1. Secret `LLM_API_KEY`（仓库 secrets）。变量 `LLM_BASE_URL`（API 根，如 `https://api.openai.com/v1`）、
   `CODE_REVIEW_MODEL`（社区评审、`/review` 和 `/ask`）与 `CODE_REVIEW_DEEP_MODEL`（`/review deep`）。
2. 变量 `COMMUNITY_AUTOMERGE` = `test`（shadow）。workflow 自己创建标签。
3. GitHub App（`basalt-code-review-bot`），它合并并也发布社区与 `/review` 评论（未配置时它们回退到 `github-actions`）：
   Settings、Developer settings、GitHub Apps、New。把它命名为如 `basalt-code-review-bot`，不设 webhook，仓库权限
   Contents：read and write、Pull requests：read and write，只能安装在这个账户上。生成一个私钥。只安装到
   `jesdga95/basalt`。
4. 仓库变量 `BASALT_REVIEW_APP_CLIENT_ID`（App 的 client ID）与 secret `BASALT_REVIEW_APP_PRIVATE_KEY`（整个 `.pem`）。
5. Ruleset `main`（Settings、Rules、Rulesets）：Bypass list、Add bypass、选择该 App、模式 "Always"。该 ruleset 要求
   pull request，否则合并 API 调用会失败；绕过让该 App 的 squash merge 通过，而其他所有人仍然需要 pull request。不要求任何
   status check。
6. 在环境中带 `LLM_API_KEY`、`LLM_BASE_URL` 和 `CODE_REVIEW_MODEL` 运行
   `python3 tools/community_calibrate.py --review` 并查看表格。
7. 在真实 pull request 上的 shadow 运行看起来正确之后，把 `COMMUNITY_AUTOMERGE` 设为 `live`。设为任何其他值都会再次关闭合并。

## /review

pull request 上以 `/review` 开头、由 `jesdga95` 以 OWNER 作者关联写下的评论运行 `review.yml`。该命令在焦点文本之前接受一个
可选模式：

```
/review                                         the model in CODE_REVIEW_MODEL
/review check the locking in cpu_experts.cpp
/review deep                                    the smarter model in CODE_REVIEW_DEEP_MODEL
/review deep check the locking in cpu_experts.cpp
```

`deep` 只作为第一个词计数。评论的其余部分（保留换行）是焦点。页脚注明模型。`/review`、`/review deep` 和 `/ask` 以 `medium`
reasoning effort 运行。它还批准该 pull request 等待维护者的 CI 运行（fork 的首批运行，其 head commit 上的
`action_required`），所以 `/review` 也是 "Approve and run workflows" 那次点击。workflow 在运行时用 👀 作出反应，用
`gh pr diff` 读取 diff（数据；不检出该 pull request），并发布一条评论。

`tools/code_review.py` 按文件拆分 diff，跳过生成的、数据和二进制文件（`data/`、`*.ids`、锁文件、图像、社区表格），给新文件的行
编号，把超过约 6k token 的文件在一个 hunk 处切分，在 40k token 预算内发送约 7k token 的块，并告诉模型 `AGENTS.md` 和
`CONTRIBUTING.md` 的规则。回复必须符合评审 schema（两三句话的纯文本摘要、一个 verdict 和发现）；评论以粗体的 verdict 开头
（**Merge**、**Merge with changes**、**Product decision** 或 **Needs additional review**；有多个部分时取最差的那个，一个失败的
部分使它成为 Needs additional review），然后是摘要、一行 **Product decision:** 注明任何改变的默认值、用户可见行为、移除的选项
或新依赖（即使代码正确也会标出），然后是从高到低排列、带 `file:line` 的经核实发现，或 `No findings.`。失败或被跳过的部分会被
点名。

## /ask

以 `/ask` 开头、来自与 `/review` 同一作者的评论，用一个问题代替评审运行同一个 `review.yml`。它使用 `CODE_REVIEW_MODEL` 中的
模型，没有模式：`/ask` 之后的一切都是问题（至多 1,500 字符）：

```
/ask what does the /v1/models row look like for a dense model?
/ask how does modelfile.py decide the quantization?
```

`tools/code_review.py --ask` 发起一次请求：问题、该 pull request 的标题和描述、diff（问题按路径或文件名点名的文件排在前面，
其余按顺序）以及完整的改动文件，控制在一次评审请求的大小内。模型用纯 markdown 回答，引用 `file:line`，在材料不能回答时说明缺
什么，没有 verdict 也没有发现。它不运行任何东西，所以示例输出（一个 payload、一行日志）由代码和测试构建并标为构造的。没放下的
文件在答案下被点名。答案以文本发布，链接、图像、HTML 和 `@` 提及被中和，在 8,000 字符处截断，放在标记
`<!-- basalt-code-ask -->` 下和一个注明模型的页脚下。与 `/review` 不同，`/ask` 不批准该 pull request 等待中的 CI 运行。每个
`/ask` 独立成立：更早的评论不给模型。

## 社区表格同步

`community-sync.yml` 在每次触及 `docs/community/runs/**` 或 `docs/community/preset.json` 的 `main` 推送上运行，也可手动运行
（`workflow_dispatch`）。它运行 `tools/community_sync.py`，重建落地页的 `/api/runs` 读取的 Cloudflare D1 表格：所有运行被删除，
每个运行文件被重新插入，所以表格永远不会与文件脱节。

- 设置（一次）：secret `CLOUDFLARE_D1_TOKEN`（可编辑 D1 的 token）、变量 `CLOUDFLARE_ACCOUNT_ID` 和 `COMMUNITY_D1_ID`
  （`basalt-community` 数据库）。缺少的值按名字让运行失败；没有回退。
- 表格，脚本在缺少时创建：`runs(gen, id, model, data)`，行的 JSON 在 `data` 中；`meta(key, value)` 持有预设和 live 的
  generation。行格式的改变不需要迁移。
- 没有半满的表格：新行写在下一个 generation 编号下，没有读取者选择它，一条 `UPDATE` 更新 `meta.gen` 使它们生效。REST 端点
  没有把它的多语句请求记载为事务，表的重命名也不能在一条语句里替换一个表，所以翻转改用单条语句。live 之前的 generation 由
  下一次运行删除。失败的运行让 live 表格保持原样。
- 限制，来自 D1 限制页：每个查询 100 个绑定参数（所以每条 INSERT 几行）、每条语句 100 KB、每个请求 30 秒。一个请求携带有限
  数量的语句和字节。
- 落地页的 Worker 用它读取：`SELECT data FROM runs WHERE gen = (SELECT CAST(value AS INTEGER) FROM meta WHERE key = 'gen')`。

## 测试

`tools/test_community_gate.py`（带 fixture 文件的关卡、模式规则、workflow 结构）、`tools/test_community_sync.py`（表格同步）和
`tools/test_llm_review.py`（对照本地 HTTP 服务器的客户端、verdict 解析、评审分块）在 CI lint job 中运行。