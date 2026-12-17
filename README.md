# mcp-headline-sentiment

A standalone MCP server that scores news headlines for financial sentiment with [FinBERT](https://huggingface.co/ProsusAI/finbert), through [ONNX Runtime](https://onnxruntime.ai/). On Windows it uses the GPU through DirectML (AMD, Intel or NVIDIA), and it falls back to the CPU when DirectML is not available. It works with any MCP client.

| Tool | Does |
| ---- | ---- |
| `score_headlines(headlines, model?)` | headlines → one `{label, positive, negative, neutral}` per headline, in input order |
| `model_info()` | execution provider, GPU name and VRAM (best effort), loaded models, batch size, versions |

`score_headlines`:

- `headlines`: a list of strings, at most 2000 per call. More is rejected with an error, so split large sets into several calls.
- `model`: `"ProsusAI/finbert"` (default) or `"yiyanghkust/finbert-tone"`.
- Each result is `{"label": "positive" | "negative" | "neutral", "positive": p, "negative": p, "neutral": p}`, where the three numbers are softmax probabilities that sum to 1. `label` is the most probable one. Each model's own label order is read from its `config.json` (`id2label`): ProsusAI/finbert uses positive, negative, neutral, and yiyanghkust/finbert-tone uses neutral, positive, negative.
- Each headline is truncated to 64 tokens. Headlines are run in batches (128 by default).
- Each model is downloaded and loaded on its first use, then kept loaded.

## Install and run

Needs Python 3.11 to 3.14 and [uv](https://docs.astral.sh/uv/).

```bash
uvx --from git+https://github.com/totszwai/mcp-headline-sentiment mcp-headline-sentiment      # run without installing
pip install git+https://github.com/totszwai/mcp-headline-sentiment && mcp-headline-sentiment  # or install it
```

`python -m headline_sentiment` does the same as `mcp-headline-sentiment`. It speaks MCP over stdio.

The first `score_headlines` call for a model downloads it from the Hugging Face Hub (about 440 MB per model) and keeps it in the Hugging Face cache. `yiyanghkust/finbert-tone` is then converted to ONNX once, and the result is kept in:

- Windows: `%LOCALAPPDATA%\headline-sentiment`
- Linux/macOS: `$XDG_CACHE_HOME/headline-sentiment`, else `~/.cache/headline-sentiment`

## Settings

| Environment variable | Default | Meaning |
| --- | --- | --- |
| `HEADLINE_SENTIMENT_BATCH_SIZE` | `128` | headlines per ONNX Runtime run |
| `HEADLINE_SENTIMENT_PROVIDER` | `auto` | `auto` uses DirectML when available, else the CPU; `cpu` forces the CPU; `directml` fails if DirectML is missing |
| `HEADLINE_SENTIMENT_CACHE` | see above | folder for converted ONNX models |

If a DirectML session fails to start, the model runs on the CPU instead, and `model_info` reports it under `fallbacks`.

## Models and conversion

Neither model ships ONNX weights in its own repository, and the server avoids PyTorch so that installing it stays small.

- **ProsusAI/finbert**: uses `onnx/model.onnx` from [Xenova/finbert](https://huggingface.co/Xenova/finbert), the transformers.js ONNX export of ProsusAI/finbert. Its weights are bit-identical to the original `model.safetensors`.
- **yiyanghkust/finbert-tone**: no full-precision ONNX export was found (only a small third-party quantized one). It has the same BERT architecture, so the server downloads its `pytorch_model.bin`, reads the tensors with a small reader that doesn't need torch, and copies them into the Xenova/finbert graph (Linear weights are stored transposed in that graph's `MatMul` inputs). The result is checked against the checkpoint: every tensor must be used.

Both run in fp32, which is plenty for a BERT-base model and avoids fp16 issues with DirectML. On the CPU, the probabilities match `transformers` to within 1e-6 for both models. Downloads are pinned to fixed revisions.

## Connect a client

**Generic MCP clients** (Claude Desktop, Cursor and others), in their MCP config JSON:

```json
{
  "mcpServers": {
    "headline-sentiment": {
      "command": "uvx",
      "args": ["--from", "git+https://github.com/totszwai/mcp-headline-sentiment", "mcp-headline-sentiment"]
    }
  }
}
```

**[mcpserve](https://github.com/totszwai/mcpserve)**, in its `config.toml`:

```toml
[[mcp]]
name = "sentiment"
command = "uvx"
args = ["--refresh-package", "mcp-headline-sentiment", "--from", "git+https://github.com/totszwai/mcp-headline-sentiment", "mcp-headline-sentiment"]
enabled = true
```

mcpserve serves all its servers on one Streamable HTTP endpoint, `http://127.0.0.1:39017/mcp` (or the host and port in mcpserve's `bind`, for example over a private network). There is no separate URL per server: tools are renamed `<name>__<tool>`, so with `name = "sentiment"` a client calls `sentiment__score_headlines` and `sentiment__model_info`. A client config looks like:

```json
{ "mcpServers": { "mcpserve": { "url": "http://127.0.0.1:39017/mcp" } } }
```

If mcpserve has a `token`, send `Authorization: Bearer <token>`.

## Tests

```
pip install -r requirements-dev.txt
python -m pytest                                  # unit tests with a fake model, no downloads
HEADLINE_SENTIMENT_REAL_TEST=1 python -m pytest    # also runs both real models (downloads about 900 MB)
```

## Releases

[release-please](https://github.com/googleapis/release-please) handles versions. After each merge to `main`, it opens or updates a release PR that bumps the version in `pyproject.toml` and updates `CHANGELOG.md`, based on the merged PR titles: `fix:` bumps the patch number, `feat:` bumps the minor number, and `feat!:` or a `BREAKING CHANGE:` footer bumps the major number. Merging that release PR creates the `vX.Y.Z` tag and the GitHub release. Because PRs are squash-merged, give each PR a conventional-commit title; the `pr-title` check flags titles that aren't.

## License

The server code is MIT, see [LICENSE](LICENSE). The models keep their own licenses: ProsusAI/finbert is **CC BY-NC-SA 4.0**, which does not allow commercial use. yiyanghkust/finbert-tone's model card states no license; its authors' [FinBERT GitHub repository](https://github.com/yya518/FinBERT) is Apache-2.0.
