"""FinBERT models on ONNX Runtime: download, torch-free conversion, tokenization and scoring."""

import collections
import json
import os
import pickle
import sys
import threading
import zipfile
from pathlib import Path

import numpy as np

# Without Windows Developer Mode, HF copies files instead of symlinking; that's fine, so hide the warning.
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

MAX_HEADLINES = 2000
MAX_TOKENS = 64
DEFAULT_BATCH = 128
DEFAULT_MODEL = "ProsusAI/finbert"

# Graph template: Xenova/finbert is the transformers.js ONNX export of ProsusAI/finbert. Its weights are
# bit-identical to ProsusAI/finbert's, and finbert-tone has the same BERT architecture, so its weights are
# copied into this graph instead of exporting with torch.
TEMPLATE_REPO = "Xenova/finbert"
TEMPLATE_REVISION = "8f269abebfdd9009d7d9b5e96af7e5c6bfe50b20"
TEMPLATE_FILE = "onnx/model.onnx"

MODELS = {
    "ProsusAI/finbert": {
        "revision": "0bc2ac10dda6929bcb1f77ccc43c7ec5c424f031",
        "weights": None,  # the template itself
        "vocab_repo": "ProsusAI/finbert",
    },
    "yiyanghkust/finbert-tone": {
        "revision": "4921590d3c0c3832c0efea24c8381ce0bda7844b",
        "weights": "pytorch_model.bin",
        "vocab_repo": "yiyanghkust/finbert-tone",
    },
}
LABELS = ("positive", "negative", "neutral")
CACHE_VERSION = "v1"  # bump when the conversion changes


class ModelError(Exception):
    """A problem the caller can act on (bad model name, download failure, ...)."""


def cache_dir() -> Path:
    if env := os.environ.get("HEADLINE_SENTIMENT_CACHE"):
        return Path(env)
    if sys.platform == "win32":
        base = Path(os.environ.get("LOCALAPPDATA") or Path.home() / "AppData" / "Local")
    else:
        base = Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache")
    return base / "headline-sentiment"


def batch_size() -> int:
    raw = os.environ.get("HEADLINE_SENTIMENT_BATCH_SIZE", str(DEFAULT_BATCH))
    try:
        size = int(raw)
    except ValueError:
        raise ModelError(f"HEADLINE_SENTIMENT_BATCH_SIZE must be an integer, got {raw!r}") from None
    if size < 1:
        raise ModelError("HEADLINE_SENTIMENT_BATCH_SIZE must be at least 1")
    return size


# --- torch checkpoints without torch -------------------------------------------------------------

_DTYPES = {"FloatStorage": np.float32, "HalfStorage": np.float16, "DoubleStorage": np.float64,
           "LongStorage": np.int64, "IntStorage": np.int32}


def load_torch_bin(path: str | Path) -> dict[str, np.ndarray]:
    """Read a torch.save state dict (zip format) into numpy arrays, without torch."""
    with zipfile.ZipFile(path) as z:
        root = z.namelist()[0].split("/")[0]

        class Unpickler(pickle.Unpickler):
            def find_class(self, module, name):
                if module == "collections" and name == "OrderedDict":
                    return collections.OrderedDict
                if module == "torch._utils" and name in ("_rebuild_tensor_v2", "_rebuild_tensor"):
                    return lambda *args: args
                if module == "torch" and name in _DTYPES:
                    return _DTYPES[name]
                raise pickle.UnpicklingError(f"unexpected object {module}.{name} in checkpoint")

            def persistent_load(self, pid):
                _, dtype, key, _, numel = pid
                return dtype, key, numel

        state = Unpickler(z.open(f"{root}/data.pkl")).load()
        out = {}
        for name, (storage, offset, size, stride, *_) in state.items():
            dtype, key, _ = storage
            flat = np.frombuffer(z.read(f"{root}/data/{key}"), dtype=dtype)
            count = int(np.prod(size)) if len(size) else 1
            expected = tuple(np.cumprod((1,) + tuple(size)[::-1])[::-1][1:]) if len(size) else ()
            if len(size) and tuple(stride) != expected:
                raise ModelError(f"non-contiguous tensor {name} in checkpoint")
            out[name] = flat[offset:offset + count].reshape(tuple(size)).copy()
    return out


def transplant(template: str | Path, weights: dict[str, np.ndarray], out: str | Path) -> None:
    """Write a copy of the template ONNX graph with every weight replaced by the given weights."""
    import onnx
    from onnx import numpy_helper

    model = onnx.load(str(template))
    initializers = {i.name: i for i in model.graph.initializer}
    used = set()

    def put(initializer, array: np.ndarray) -> None:
        if array.dtype.kind == "f":
            array = array.astype(np.float32)
        new = numpy_helper.from_array(np.ascontiguousarray(array), initializer.name)
        if initializer.data_type != new.data_type:
            raise ModelError(f"dtype mismatch for {initializer.name}")
        initializer.CopyFrom(new)

    for node in model.graph.node:
        if node.op_type != "MatMul":
            continue
        for name in node.input:
            if name in initializers and name.startswith("onnx::"):
                # torch.onnx folds Linear weights into MatMul inputs, transposed, named after the node.
                key = node.name.strip("/").replace("/", ".")
                if not key.endswith(".MatMul"):
                    raise ModelError(f"unexpected MatMul node name {node.name!r} in template")
                key = key[:-len(".MatMul")] + ".weight"
                if key not in weights:
                    raise ModelError(f"checkpoint has no {key}")
                put(initializers[name], weights[key].T)
                used.add(key)
    for name, initializer in initializers.items():
        if name.startswith("onnx::"):
            continue
        if name not in weights:
            raise ModelError(f"checkpoint has no {name}")
        put(initializer, weights[name])
        used.add(name)
    if unused := set(weights) - used:
        raise ModelError(f"checkpoint weights not used by the template: {sorted(unused)[:5]}")
    onnx.checker.check_model(model)
    tmp = Path(str(out) + ".tmp")
    onnx.save(model, str(tmp))
    os.replace(tmp, out)


# --- tokenizer -----------------------------------------------------------------------------------

def bert_tokenizer(vocab: str | Path):
    """BERT uncased WordPiece tokenizer ([CLS] text [SEP], truncated to 64 tokens), from vocab.txt."""
    from tokenizers import Tokenizer, Truncation, models, normalizers, pre_tokenizers, processors

    tok = Tokenizer(models.WordPiece(vocab=str(vocab), unk_token="[UNK]"))
    tok.normalizer = normalizers.BertNormalizer(clean_text=True, handle_chinese_chars=True,
                                                strip_accents=None, lowercase=True)
    tok.pre_tokenizer = pre_tokenizers.BertPreTokenizer()
    ids = tok.compile() if hasattr(tok, "compile") else tok
    cls, sep = ids.token_to_id("[CLS]"), ids.token_to_id("[SEP]")
    tok.post_processor = processors.TemplateProcessing(single=[{"ids": [cls]}, {"seq": "A"}, {"ids": [sep]}])
    tok.truncation = Truncation(max_length=MAX_TOKENS)
    return tok.compile() if hasattr(tok, "compile") else tok


# --- execution providers and GPU info ------------------------------------------------------------

def choose_providers() -> list[str]:
    import onnxruntime as ort

    available = ort.get_available_providers()
    want = os.environ.get("HEADLINE_SENTIMENT_PROVIDER", "auto").lower()
    if want == "cpu":
        return ["CPUExecutionProvider"]
    if "DmlExecutionProvider" in available:
        return ["DmlExecutionProvider", "CPUExecutionProvider"]
    if want == "directml":
        raise ModelError("HEADLINE_SENTIMENT_PROVIDER=directml, but DirectML is not available in this ONNX Runtime")
    return ["CPUExecutionProvider"]


def make_session(path: str | Path, providers: list[str]):
    import onnxruntime as ort

    options = ort.SessionOptions()
    if providers[0] == "DmlExecutionProvider":
        # Recommended by ONNX Runtime for DirectML: no memory pattern, sequential execution.
        options.enable_mem_pattern = False
        options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    return ort.InferenceSession(str(path), sess_options=options, providers=providers)


def gpu_info() -> dict:
    """Best-effort GPU name and dedicated VRAM of the largest adapter (Windows DXGI); unknown elsewhere."""
    info = {"gpu_name": "unknown", "vram_mb": "unknown"}
    if sys.platform != "win32":
        return info
    try:
        import ctypes

        class LUID(ctypes.Structure):
            _fields_ = [("LowPart", ctypes.c_uint32), ("HighPart", ctypes.c_int32)]

        class ADAPTER_DESC1(ctypes.Structure):
            _fields_ = [("Description", ctypes.c_wchar * 128), ("VendorId", ctypes.c_uint), ("DeviceId", ctypes.c_uint),
                        ("SubSysId", ctypes.c_uint), ("Revision", ctypes.c_uint),
                        ("DedicatedVideoMemory", ctypes.c_size_t), ("DedicatedSystemMemory", ctypes.c_size_t),
                        ("SharedSystemMemory", ctypes.c_size_t), ("AdapterLuid", LUID), ("Flags", ctypes.c_uint)]

        def method(obj, index, *argtypes):
            vtbl = ctypes.cast(obj, ctypes.POINTER(ctypes.POINTER(ctypes.c_void_p))).contents
            return ctypes.WINFUNCTYPE(ctypes.c_long, ctypes.c_void_p, *argtypes)(vtbl[index])

        # IID_IDXGIFactory1 = 770aae78-f26f-4dba-a829-253c83d1b387
        iid = (ctypes.c_ubyte * 16)(0x78, 0xae, 0x0a, 0x77, 0x6f, 0xf2, 0xba, 0x4d,
                                    0xa8, 0x29, 0x25, 0x3c, 0x83, 0xd1, 0xb3, 0x87)
        factory = ctypes.c_void_p()
        if ctypes.WinDLL("dxgi").CreateDXGIFactory1(ctypes.byref(iid), ctypes.byref(factory)) != 0:
            return info
        enum_adapters1 = method(factory, 12, ctypes.c_uint, ctypes.POINTER(ctypes.c_void_p))
        best, i = None, 0
        while True:
            adapter = ctypes.c_void_p()
            if enum_adapters1(factory, i, ctypes.byref(adapter)) != 0:
                break
            i += 1
            desc = ADAPTER_DESC1()
            if method(adapter, 10, ctypes.POINTER(ADAPTER_DESC1))(adapter, ctypes.byref(desc)) == 0 \
                    and not desc.Flags & 2:  # skip software adapters
                if best is None or desc.DedicatedVideoMemory > best.DedicatedVideoMemory:
                    best = ADAPTER_DESC1.from_buffer_copy(desc)
        if best is not None:
            info = {"gpu_name": best.Description, "vram_mb": round(best.DedicatedVideoMemory / 2**20)}
    except Exception:  # best effort only
        pass
    return info


# --- models --------------------------------------------------------------------------------------

class Scorer:
    """Lazily loads each FinBERT model once and keeps it warm."""

    def __init__(self, session_factory=make_session, prepare=None):
        self._session_factory = session_factory
        self._prepare = prepare or prepare_model
        self._models: dict[str, tuple] = {}
        self._lock = threading.Lock()
        self._providers: list[str] | None = None
        self.fallbacks: dict[str, str] = {}

    @property
    def providers(self) -> list[str]:
        if self._providers is None:
            self._providers = choose_providers()
        return self._providers

    @property
    def loaded(self) -> list[str]:
        return sorted(self._models)

    def get(self, name: str):
        if name not in MODELS:
            raise ModelError(f"unknown model {name!r}; choose one of {', '.join(MODELS)}")
        with self._lock:
            if name not in self._models:
                onnx_path, vocab_path, id2label = self._prepare(name)
                try:
                    session = self._session_factory(onnx_path, self.providers)
                except Exception as err:
                    if self.providers[0] == "CPUExecutionProvider":
                        raise
                    self.fallbacks[name] = f"DirectML failed ({err}); using CPU"
                    session = self._session_factory(onnx_path, ["CPUExecutionProvider"])
                self._models[name] = (session, bert_tokenizer(vocab_path), id2label)
            return self._models[name]

    def score(self, headlines: list[str], model: str = DEFAULT_MODEL) -> list[dict]:
        session, tokenizer, id2label = self.get(model)
        size = batch_size()
        encodings = tokenizer.encode_batch(headlines) if headlines else []
        results: list = [None] * len(headlines)
        order = sorted(range(len(encodings)), key=lambda i: len(encodings[i].ids))  # less padding
        inputs = {i.name for i in session.get_inputs()}
        for start in range(0, len(order), size):
            idx = order[start:start + size]
            length = max(len(encodings[i].ids) for i in idx)
            ids = np.zeros((len(idx), length), dtype=np.int64)
            mask = np.zeros((len(idx), length), dtype=np.int64)
            for row, i in enumerate(idx):
                n = len(encodings[i].ids)
                ids[row, :n] = encodings[i].ids
                mask[row, :n] = encodings[i].attention_mask
            feed = {"input_ids": ids, "attention_mask": mask, "token_type_ids": np.zeros_like(ids)}
            logits = session.run(None, {k: v for k, v in feed.items() if k in inputs})[0].astype(np.float64)
            exp = np.exp(logits - logits.max(axis=1, keepdims=True))
            probs = exp / exp.sum(axis=1, keepdims=True)
            for row, i in enumerate(idx):
                p = {id2label[j]: float(probs[row, j]) for j in range(len(id2label))}
                results[i] = {"label": max(p, key=p.get), **{k: p[k] for k in LABELS}}
        return results


def prepare_model(name: str) -> tuple[Path, Path, dict[int, str]]:
    """Download what the model needs and return (onnx path, vocab path, id2label)."""
    from huggingface_hub import hf_hub_download

    spec = MODELS[name]
    folder = cache_dir() / CACHE_VERSION / name.replace("/", "--")
    folder.mkdir(parents=True, exist_ok=True)
    try:
        template = hf_hub_download(TEMPLATE_REPO, TEMPLATE_FILE, revision=TEMPLATE_REVISION)
        vocab = hf_hub_download(spec["vocab_repo"], "vocab.txt", revision=spec["revision"])
        config = hf_hub_download(name, "config.json", revision=spec["revision"])
        onnx_path = Path(template)
        if spec["weights"]:
            onnx_path = folder / "model.onnx"
            if not onnx_path.is_file():
                weights = hf_hub_download(name, spec["weights"], revision=spec["revision"])
                transplant(template, load_torch_bin(weights), onnx_path)
    except ModelError:
        raise
    except Exception as err:
        raise ModelError(f"could not prepare {name}: {err}") from err
    raw = json.loads(Path(config).read_text("utf-8"))["id2label"]
    id2label = {int(k): v.lower() for k, v in raw.items()}
    if sorted(id2label.values()) != sorted(LABELS):
        raise ModelError(f"unexpected labels for {name}: {raw}")
    return onnx_path, Path(vocab), id2label
