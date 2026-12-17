"""MCP tools: score_headlines and model_info."""

from importlib.metadata import PackageNotFoundError, version

import anyio
from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError

from .models import DEFAULT_MODEL, MAX_HEADLINES, MODELS, ModelError, Scorer, batch_size, gpu_info

SERVER_NAME = "headline-sentiment"


def package_version() -> str:
    try:
        return version("mcp-headline-sentiment")
    except PackageNotFoundError:
        return "unknown"


def build_server(scorer: Scorer | None = None) -> MCPServer:
    scorer = scorer or Scorer()
    mcp = MCPServer(SERVER_NAME, version=package_version())
    mcp.scorer = scorer  # exposed for tests

    @mcp.tool()
    async def score_headlines(headlines: list[str], model: str = DEFAULT_MODEL) -> list[dict]:
        """Score news headlines for financial sentiment with FinBERT. model is "ProsusAI/finbert" (default) or
        "yiyanghkust/finbert-tone". Returns one item per headline, in input order:
        {"label": "positive" | "negative" | "neutral", "positive": p, "negative": p, "neutral": p} with softmax
        probabilities. At most 2000 headlines per call; each is truncated to 64 tokens. The first call for a model
        downloads it (about 440 MB) and loads it; later calls reuse the loaded model."""
        if not isinstance(headlines, list) or not all(isinstance(h, str) for h in headlines):
            raise ToolError("headlines must be a list of strings")
        if len(headlines) > MAX_HEADLINES:
            raise ToolError(f"too many headlines: {len(headlines)}; at most {MAX_HEADLINES} per call, split into "
                            "smaller calls")
        if model not in MODELS:
            raise ToolError(f"unknown model {model!r}; choose one of {', '.join(MODELS)}")
        try:
            return await anyio.to_thread.run_sync(scorer.score, headlines, model)
        except ModelError as err:
            raise ToolError(str(err)) from err

    @mcp.tool()
    def model_info() -> dict:
        """Report the execution provider in use (DirectML GPU or CPU), the available providers, the GPU name and
        VRAM if they can be read, which models are loaded, the batch size and the package version."""
        import onnxruntime as ort

        try:
            providers = scorer.providers
            batch = batch_size()
            error = None
        except ModelError as err:
            providers, batch, error = [], None, str(err)
        loaded = scorer.loaded
        active = providers[0] if providers else "unknown"
        for name in loaded:
            session = scorer._models[name][0]
            if hasattr(session, "get_providers"):
                active = session.get_providers()[0]
        info = {
            "provider": active,
            "device": "directml" if active == "DmlExecutionProvider" else "cpu",
            "available_providers": ort.get_available_providers(),
            **gpu_info(),
            "loaded_models": loaded,
            "supported_models": list(MODELS),
            "batch_size": batch,
            "max_headlines": MAX_HEADLINES,
            "onnxruntime_version": ort.__version__,
            "version": package_version(),
        }
        if scorer.fallbacks:
            info["fallbacks"] = dict(scorer.fallbacks)
        if error:
            info["error"] = error
        return info

    return mcp
