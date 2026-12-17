import json
import os
import sys
from pathlib import Path

import anyio
import numpy as np
import pytest
from mcp import Client

from headline_sentiment import models
from headline_sentiment.models import ModelError, Scorer
from headline_sentiment.server import build_server

HEADS = ["good news", "bad news", "a much longer neutral headline about a meeting on Tuesday", "ok"]


class FakeEncoding:
    def __init__(self, ids):
        self.ids = ids
        self.attention_mask = [1] * len(ids)


class FakeTokenizer:
    """Each text becomes [CLS] + one id per word + [SEP]; the id encodes the word's sentiment."""

    WORDS = {"good": 5, "bad": 6}

    def encode_batch(self, texts):
        return [FakeEncoding([1] + [self.WORDS.get(w, 7) for w in t.split()][:62] + [2]) for t in texts]


class FakeSession:
    def __init__(self, providers=("CPUExecutionProvider",)):
        self.batches = []
        self.providers = list(providers)

    def get_inputs(self):
        return [type("I", (), {"name": n})() for n in ("input_ids", "attention_mask", "token_type_ids")]

    def get_providers(self):
        return self.providers

    def run(self, _, feed):
        ids, mask = feed["input_ids"], feed["attention_mask"]
        assert ids.dtype == np.int64 and (feed["token_type_ids"] == 0).all()
        assert (mask.sum(1) == (ids != 0).sum(1)).all()
        self.batches.append(len(ids))
        logits = []
        for row in ids:
            # columns follow id2label of the fake model: 0 neutral, 1 positive, 2 negative
            logits.append([1.0, 3.0, 0.0] if 5 in row else [1.0, 0.0, 3.0] if 6 in row else [3.0, 1.0, 1.0])
        return [np.array(logits, dtype=np.float32)]


def fake_prepare(name):
    if name not in models.MODELS:
        raise ModelError(name)
    return Path("unused.onnx"), Path("unused-vocab"), {0: "neutral", 1: "positive", 2: "negative"}


@pytest.fixture
def scorer(monkeypatch):
    s = Scorer(session_factory=lambda path, providers: FakeSession(providers), prepare=fake_prepare)
    monkeypatch.setattr(models, "bert_tokenizer", lambda vocab: FakeTokenizer())
    monkeypatch.delenv("HEADLINE_SENTIMENT_BATCH_SIZE", raising=False)
    return s


def call(mcp, tool, **args):
    async def run():
        async with Client(mcp) as client:
            result = await client.call_tool(tool, args)
            texts = [c.text for c in result.content]
            if result.is_error:
                return {"error": " ".join(texts)}
            if result.structured_content is not None and "result" in result.structured_content:
                return result.structured_content["result"]
            return json.loads(texts[0])
    return anyio.run(run)


def test_labels_mapped_from_id2label_and_order_kept(scorer):
    out = scorer.score(HEADS, "ProsusAI/finbert")
    assert [o["label"] for o in out] == ["positive", "negative", "neutral", "neutral"]
    for o in out:
        assert set(o) == {"label", "positive", "negative", "neutral"}
        assert abs(o["positive"] + o["negative"] + o["neutral"] - 1) < 1e-6
    assert out[0]["positive"] > 0.8 and out[1]["negative"] > 0.8 and out[2]["neutral"] > 0.7


def test_batches_split_by_env(scorer, monkeypatch):
    monkeypatch.setenv("HEADLINE_SENTIMENT_BATCH_SIZE", "3")
    scorer.score(HEADS * 2, "ProsusAI/finbert")
    session = scorer._models["ProsusAI/finbert"][0]
    assert session.batches == [3, 3, 2]


def test_model_loaded_once(scorer):
    loads = []
    original = scorer._session_factory
    scorer._session_factory = lambda p, prov: loads.append(p) or original(p, prov)
    scorer.score(["good"], "ProsusAI/finbert")
    scorer.score(["bad"], "ProsusAI/finbert")
    assert len(loads) == 1 and scorer.loaded == ["ProsusAI/finbert"]


def test_empty_list(scorer):
    assert scorer.score([], "ProsusAI/finbert") == []


def test_tools_over_mcp(scorer):
    mcp = build_server(scorer)
    out = call(mcp, "score_headlines", headlines=HEADS)
    assert [o["label"] for o in out] == ["positive", "negative", "neutral", "neutral"]
    info = call(mcp, "model_info")
    assert info["loaded_models"] == ["ProsusAI/finbert"]
    assert info["provider"] == "CPUExecutionProvider" and info["device"] == "cpu"
    assert info["supported_models"] == ["ProsusAI/finbert", "yiyanghkust/finbert-tone"]
    assert info["batch_size"] == 128 and info["max_headlines"] == 2000
    assert "version" in info and "gpu_name" in info and "vram_mb" in info


def test_tool_errors(scorer):
    mcp = build_server(scorer)
    err = call(mcp, "score_headlines", headlines=["x"] * 2001)
    assert "2000" in err["error"] and "2001" in err["error"]
    err = call(mcp, "score_headlines", headlines=["x"], model="bert-base")
    assert "unknown model" in err["error"] and "ProsusAI/finbert" in err["error"]
    assert scorer.loaded == []  # rejected before loading anything


def test_bad_batch_env(monkeypatch):
    monkeypatch.setenv("HEADLINE_SENTIMENT_BATCH_SIZE", "0")
    with pytest.raises(ModelError):
        models.batch_size()


def test_torch_checkpoint_reader():
    got = models.load_torch_bin(Path(__file__).with_name("tiny_checkpoint.bin"))
    assert np.array_equal(got["w"], np.arange(6, dtype=np.float32).reshape(2, 3))
    assert np.array_equal(got["n"], np.array([7, 8, 9])) and got["n"].dtype == np.int64
    assert np.array_equal(got["h"].astype(np.float32), np.array([1.5, -2.0], dtype=np.float32))


@pytest.mark.skipif(not os.environ.get("HEADLINE_SENTIMENT_REAL_TEST"), reason="downloads ~900 MB of models")
def test_real_models():
    s = Scorer()
    heads = ["Company X beats earnings, shares soar", "Shares of Company Y plunge after profit warning and layoffs",
             "Company Z will hold its annual meeting on Tuesday"]
    for name in models.MODELS:
        out = s.score(heads, name)
        assert [o["label"] for o in out] == ["positive", "negative", "neutral"], (name, out)
