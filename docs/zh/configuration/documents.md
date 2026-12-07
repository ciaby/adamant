# 文档

[English](../../configuration/documents.md)

一条消息可以携带一个文档，如托管 API 那样：一个 PDF、一个 Office 文件或一个文本文件，在用户轮或工具结果里。每个模型、每个 API 上
模型都读取它。Claude Code 的 Read 工具以这种方式发送 PDF，所以让 Claude Code 读一篇论文、一份数据手册或一份规格，在 Basalt 上
也能工作。

| API | 部分 | 字节 |
|---|---|---|
| Anthropic Messages | `{"type": "document", "source": {...}, "title": "...", "context": "..."}` | `base64` 类型的 `source`（PDF 或文本）、`text`、`content` 或 `url` |
| Chat Completions | `{"type": "file", "file": {"filename": "...", "file_data": "data:application/pdf;base64,..."}}` | `file_data` |
| Responses | `{"type": "input_file", "filename": "...", "file_data": "data:application/pdf;base64,..."}` | `file_data` 或 `file_url` |

一个 `url` 来源或一个 `file_url` 是一个 `http(s)` URL、一个 `file:` URL 或一个路径，按与以此方式命名的图像相同的规则读取
（[图像来源](image-sources.md)）：来自本机的任何来源都可以，来自其他机器的只有服务器允许的主机和目录。同一台机器上的 harness
可以只写文件的名字，而不必在每一轮发送它的字节。

## 页码

Basalt 在文档的其他字段旁边加上 `"pages"`（Chat Completions 中是 `file.pages`）：页与范围，如 `"1-5,8"`。只有那些页被读取，
按它们自己的编号，帧会说明是哪些（`read="1-5,8"`）。有了路径，harness 可以把一份长手册的 40-55 页交给模型，而不必解析它。

## 模型看到什么

- PDF 的文本层，逐页，放在 `<document name="..." pages="N">` 里，每页前面有一行 `[page K]`，这样模型能说出页码。
  一个 `context`（Anthropic）放在最前，在 `<context>` 里。
- 没有文本、内容是图像的页（扫描件）就是那张图像，由视觉编码器像读取消息里的任何图像一样读取
  （`[page K: scanned, as an image]`）。文本少于 200 字符的页（幻灯片、盖章的扫描件）先给出它的文本，然后给出它最大的图像，
  当那张图像至少 512 x 512 像素时（`[page K, with its image]`）。图像需要 `--vision`；系统提示词不能携带图像。
  既没有文本也没有图像的页说 `[page K: no text]`。
- Word（`.docx`）文件是它的段落和表格（单元格以 ` | ` 分隔），PowerPoint（`.pptx`）文件是它的幻灯片文本，按放映顺序
  （`[slide K]`、`slides="N"`），Excel（`.xlsx`）文件是每个工作表的行（`[sheet NAME]`、`sheets="N"`）。
- 文本文档（`text/*`、JSON、YAML、XML）是它的文本。一个 `content` 文档（Anthropic）是它自己的文本和图像块。

同样的字节每次都给出同样的文本，且解析过的 PDF 会被保留，所以每一轮重发它文档的会话保持它已缓存的前缀，并且只解析一次。

## 拒绝

每一个都是一个指出该文档的 400：带密码或无法读取的 PDF、读取超过 600 页、超出末尾的页、文本文档上的 `pages`、超过 64 MiB、
PDF 或文本之外的媒体类型、非 UTF-8 的文本、图像规则拒绝的 URL 或路径。服务器不保留文件：`file_id` 或 `file` 来源被拒绝，
并给出应改发的字段。不产生引用。

## 示例

```sh
curl -s 127.0.0.1:8080/v1/messages -H 'content-type: application/json' -d @- <<EOF
{"model": "model.basalt", "max_tokens": 1024, "messages": [{"role": "user", "content": [
  {"type": "document", "title": "paper.pdf",
   "source": {"type": "base64", "media_type": "application/pdf", "data": "$(base64 -w0 paper.pdf)"}},
  {"type": "text", "text": "What does section 3 measure?"}]}]}
EOF
```