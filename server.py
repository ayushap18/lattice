"""Local, stateless Qwen weight studio. The checkpoint is only ever opened for reading."""

import concurrent.futures
from contextlib import contextmanager
from trace_model import Trace, head_data, calculation, circuit
from download_model import REPO as MODEL_ID
import json
import math
from pathlib import Path
import queue
import struct
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.request import urlopen
import webbrowser

import numpy as np
from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parent
DIR = ROOT / "model"
FILE = DIR / "model.safetensors"
HOST = "127.0.0.1:8974"
URL = "http://" + HOST
PREFIX = "language_model.model."
if not all(
    (DIR / name).is_file() for name in ("config.json", "tokenizer.json", FILE.name)
):
    raise SystemExit("Missing model files. Run python download_model.py first.")
CONFIG = json.loads((DIR / "config.json").read_text())
TOK = Tokenizer.from_file(str(DIR / "tokenizer.json"))
VOCAB = TOK.get_vocab_size()
with FILE.open("rb") as file:
    header_size = struct.unpack("<Q", file.read(8))[0]
    header = json.loads(file.read(header_size))
OFFSET = 8 + header_size
TENSORS = {}
for name, meta in header.items():
    if not name.startswith(PREFIX):
        continue
    shape = meta["shape"]
    r, c = (shape[0], math.prod(shape[1:])) if len(shape) > 1 else (1, shape[0])
    key = name[len(PREFIX) :]
    TENSORS[key] = dict(r=r, c=c, shape=shape, dtype=meta["dtype"])
INFO = dict(
    model=MODEL_ID,
    tensors=TENSORS,
    types=CONFIG["text_config"]["layer_types"],
    count=sum(t["r"] * t["c"] for t in TENSORS.values()),
    vocab=VOCAB,
)
GPU = concurrent.futures.ThreadPoolExecutor(max_workers=1)
LOCK = threading.BoundedSemaphore(1)


def require(test, message="Invalid request"):
    if not test:
        raise ValueError(message)


def region(key, bounds):
    t = TENSORS[key]
    a, b, x, y = bounds
    require(
        all(type(i) is int for i in bounds)
        and 0 <= a <= b < t["r"]
        and 0 <= x <= y < t["c"],
        "Selection outside tensor",
    )
    return a, b, x, y


def validate(edits):
    require(
        isinstance(edits, list) and len(edits) <= 128,
        "Use up to 128 edits per experiment.",
    )
    for e in edits:
        region(e["key"], e["bounds"])
        require(
            e["op"] in ("zero", "set", "add", "scale")
            and type(e["value"]) in (float, int)
            and abs(e["value"]) <= 1000,
            "Invalid edit value",
        )
        require(type(e["on"]) is bool)
    return [e for e in edits if e["on"]]


def raw(key):
    t = TENSORS[key]
    return np.memmap(
        FILE,
        mode="r",
        offset=OFFSET + header[PREFIX + key]["data_offsets"][0],
        dtype="<u2" if t["dtype"] == "BF16" else "<f4",
        shape=(t["r"], t["c"]),
    )


def floats(data):
    return (
        (data.astype(np.uint32) << 16).view(np.float32)
        if data.dtype == np.uint16
        else data.copy()
    )


def rounded(v):
    u = np.ascontiguousarray(v, dtype=np.float32).view(np.uint32)
    return ((u + 0x7FFF + ((u >> 16) & 1)) >> 16).astype(np.uint16)


def apply(key, rows, cols, arr, edits):
    for e in edits:
        if e["key"] != key:
            continue
        a, b, x, y = e["bounds"]
        idx = np.ix_((rows >= a) & (rows <= b), (cols >= x) & (cols <= y))
        v = arr[idx]
        if not v.size:
            continue
        n = e["value"]
        new = {
            "zero": lambda: np.zeros_like(v),
            "set": lambda: np.full_like(v, n),
            "scale": lambda: v * n,
            "add": lambda: v + n,
        }[e["op"]]()
        require(
            np.all(np.isfinite(new)) and np.max(np.abs(new)) <= 10000,
            "Edits exceed allowed weight range",
        )
        arr[idx] = floats(rounded(new)) if TENSORS[key]["dtype"] == "BF16" else new
    return arr


def modified(key, edits):
    # Process large tables in chunks, keeping the original file untouched.
    out = raw(key).copy()
    cols = np.arange(out.shape[1])
    for first in range(0, len(out), 4096):
        block = out[first : first + 4096]
        if any(
            e["key"] == key
            and e["bounds"][0] < first + len(block)
            and e["bounds"][1] >= first
            for e in edits
        ):
            vals = apply(
                key, np.arange(first, first + len(block)), cols, floats(block), edits
            )
            block[:] = rounded(vals) if out.dtype == np.uint16 else vals
    return out


def matrix(data):
    key = data["key"]
    a, b, x, y = region(key, data["bounds"])
    edits = validate(data["edits"])
    rows = np.linspace(a, b, min(b - a + 1, 320)).round().astype(int)
    cols = np.linspace(x, y, min(y - x + 1, 640)).round().astype(int)
    values = floats(raw(key)[np.ix_(rows, cols)])
    variant = data.get("variant", "edited")
    if variant == "original":
        return values.tobytes()
    if variant == "difference":
        return (apply(key, rows, cols, values.copy(), edits) - values).tobytes()
    return apply(key, rows, cols, values, edits).tobytes()


def fan(data):
    """Exact, unsampled connections for one decoder neuron or projection row.

    The three MLP tensors share a neuron index. For the down projection it
    indexes columns. All other incoming projections use rows. Each pair is
    original then edited, in the checkpoint's channel order.
    """
    key = data["key"]
    require(key in TENSORS and key.startswith("layers."), "Choose a decoder tensor.")
    idx = data["index"]
    require(type(idx) is int and idx >= 0, "Invalid neuron index.")
    edits = validate(data["edits"])
    prefix = ".".join(key.split(".")[:2])
    names = (
        [f"{prefix}.mlp.{p}_proj.weight" for p in ("gate", "up", "down")]
        if ".mlp." in key
        else [key]
    )
    buf = bytearray()
    for target in names:
        t = TENSORS[target]
        down = target.endswith(".mlp.down_proj.weight")
        require(idx < (t["c"] if down else t["r"]), "Outside projection.")
        rows = np.arange(t["r"]) if down else np.array([idx])
        cols = np.array([idx]) if down else np.arange(t["c"])
        original = floats(raw(target)[np.ix_(rows, cols)])
        edited = apply(target, rows, cols, original.copy(), edits)
        for values in (original, edited):
            buf.extend(values.astype("<f4", copy=False).tobytes())
    return buf


def plates(data):
    edits = validate(data["edits"])
    tiles = []
    for i, t in enumerate(INFO["types"]):
        att = (
            "linear_attn.in_proj_qkv" if t == "linear_attention" else "self_attn.q_proj"
        )
        for suffix in (att, "mlp.down_proj"):
            key = f"layers.{i}.{suffix}.weight"
            r, c = TENSORS[key]["r"], TENSORS[key]["c"]
            rows = np.linspace(0, r - 1, 128).round().astype(int)
            cols = np.linspace(0, c - 1, 32).round().astype(int)
            pixels = floats(raw(key)[np.ix_(rows, cols)])
            tiles.append(apply(key, rows, cols, pixels, edits))
    return np.stack(tiles).tobytes()


def encode(s):
    require(type(s) is str and len(s) <= 16384, "Text too long")
    return TOK.encode(s, add_special_tokens=False).ids


def valid_ids(ids):
    require(
        isinstance(ids, list)
        and len(ids) <= 4096
        and all(type(i) is int and 0 <= i < VOCAB for i in ids),
        "Use up to 4096 valid input tokens.",
    )
    return ids


def tokens(data):
    ids = valid_ids(data["ids"] if "ids" in data else encode(data["text"]))
    return dict(
        ids=ids,
        text=TOK.decode(ids, skip_special_tokens=False),
        pieces=[
            TOK.decode([i], skip_special_tokens=False) or TOK.id_to_token(i)
            for i in ids
        ],
    )


def load():
    import mlx.core as mx
    from mlx_lm.models.qwen3_5 import Model, ModelArgs
    from mlx.utils import tree_flatten

    model = Model(ModelArgs.from_dict(CONFIG))
    weights = mx.load(str(FILE))
    model.load_weights(
        [(k, v) for k, v in weights.items() if k.startswith(PREFIX)], strict=True
    )
    model.eval()
    original = dict(tree_flatten(model.parameters()))
    mx.eval(list(original.values()))
    print("Ready: Qwen3.5 on", mx.default_device(), flush=True)
    return model, original


@contextmanager
def patch(edits):
    import mlx.core as mx

    model, original = READY.result()
    changes = []
    for key in {e["key"] for e in edits}:
        ref = original[PREFIX + key]
        block = modified(key, edits)
        arr = mx.array(block)
        if block.dtype == np.uint16:
            arr = arr.view(mx.bfloat16)
        changes.append((PREFIX + key, arr.reshape(ref.shape)))
    try:
        if changes:
            model.load_weights(changes, strict=False)
        yield
    finally:
        if changes:
            model.load_weights([(k, original[k]) for k, v in changes], strict=False)


def run(data, send, stop):
    try:
        import mlx.core as mx
        from mlx_lm.generate import generate_step
        from mlx_lm.sample_utils import make_sampler

        model, original = READY.result()
        edits = validate(data["edits"])
        ids = valid_ids(data["ids"])
        prior = []
        for turn in data.get("context", []):
            prior.extend(
                encode("<|im_start|>user\n")
                + valid_ids(turn["user"])
                + encode("<|im_end|>\n<|im_start|>assistant\n")
                + valid_ids(turn["assistant"])
                + encode("<|im_end|>\n")
            )
            require(len(prior) <= 4096, "Conversation limit reached. Start a new chat.")
        require(
            len(prior) + len(ids) <= 4096,
            "Conversation limit reached. Start a new chat.",
        )
        prompt = (
            prior
            + encode("<|im_start|>user\n")
            + ids
            + encode("<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n")
        )
        limit, seed, temp, p = data["max"], data["seed"], data["temp"], data["p"]
        require(
            1 <= limit <= 1024
            and type(limit) is int
            and type(seed) is int
            and 0 <= seed < 2**32
            and 0 <= temp <= 2
            and 0 < p <= 1,
            "Invalid generation settings",
        )
        with patch(edits):
            tracer = Trace(
                model,
                edits,
                prompt,
                len(prior) + len(encode("<|im_start|>user\n")),
                len(ids),
                send,
                stop,
                lambda i: (
                    TOK.decode([i], skip_special_tokens=False) or TOK.id_to_token(i)
                ),
            )
            mx.random.seed(seed)
            start = time.perf_counter()
            out = []
            generator = generate_step(
                mx.array(prompt),
                tracer,
                max_tokens=limit,
                sampler=make_sampler(temp=temp, top_p=p),
                prefill_step_size=512,
            )
            probe = data.get("probe")
            last_probe = 0
            for token, lp in generator:
                if stop.is_set():
                    return
                if not out:
                    scores = np.array(lp.astype(mx.float32))
                    require(
                        np.isfinite(scores).all(),
                        "Invalid logits. Reduce the edit magnitude.",
                    )
                    best = np.argpartition(-scores, 8)[:8]
                    top = [
                        [
                            int(j),
                            TOK.decode([int(j)], skip_special_tokens=False),
                            float(np.exp(scores[j])),
                        ]
                        for j in sorted(best, key=lambda j: -scores[j])
                    ]
                    send(dict(top=top))
                if token in (248044, 248046):
                    break
                out.append(int(token))
                frame = tracer.output(token, lp)
                graph = None
                pos = len(prompt) + len(out) - 1
                # Sample the selected block at display cadence. The head
                # reconstruction is linear in the prefix length, so use replay
                # for long contexts. Never block generation on an inspector.
                if (
                    type(probe) is int
                    and 0 <= probe < 24
                    and pos < 256
                    and time.monotonic() - last_probe > 0.12
                ):
                    try:
                        graph = circuit(dict(layer=probe, position=pos), patch, tracer)
                    except (ValueError, RuntimeError, IndexError) as error:
                        print("Probe skipped", error, flush=True)
                    last_probe = time.monotonic()
                send(
                    dict(
                        text=TOK.decode(out, skip_special_tokens=False),
                        n=len(out),
                        frames=[frame],
                        graph=graph,
                    )
                )
            tracer.finish()
            send(
                dict(
                    done=True,
                    n=len(out),
                    ms=round((time.perf_counter() - start) * 1000, 1),
                    ids=out,
                )
            )
    except Exception as ex:
        import traceback

        if not stop.is_set():
            traceback.print_exc()
        send(dict(error=str(ex)))
    finally:
        send(None)
        LOCK.release()


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def allowed(self):
        return (
            self.headers.get("Host") == HOST and self.headers.get("Origin", URL) == URL
        )

    def start(self, kind, size=None, status=200, download=False):
        self.send_response(status)
        self.send_header("Content-Type", kind)
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header(
            "Content-Security-Policy",
            "default-src 'self'; style-src 'self' 'unsafe-inline'; frame-ancestors 'none'; object-src 'none'",
        )
        if size is not None:
            self.send_header("Content-Length", str(size))
        if download:
            self.send_header(
                "Content-Disposition",
                'attachment; filename="Qwen3.5-edited.safetensors"',
            )
        self.end_headers()

    def reply(self, data, status=200):
        msg = json.dumps(data, allow_nan=False).encode()
        self.start("application/json", len(msg), status)
        self.wfile.write(msg)

    def do_GET(self):
        if not self.allowed():
            return self.send_error(403)
        if self.path == "/api/info":
            return self.reply(INFO)
        routes = {
            "/": "index.html",
            "/ui.js": "ui.js",
            "/studio.js": "studio.js",
            "/style.css": "style.css",
            "/space.js": "space.js",
            "/decoder.js": "decoder.js",
            "/lab.css": "lab.css",
            "/lab.js": "lab.js",
            "/fan.js": "fan.js",
            "/flow.js": "flow.js",
            "/numbers.js": "numbers.js",
            "/chat.js": "chat.js",
            "/design.css": "design.css",
        }
        if self.path not in routes:
            return self.send_error(404)
        file = ROOT / routes[self.path]
        content = file.read_bytes()
        self.start(
            {".js": "text/javascript", ".css": "text/css", ".html": "text/html"}[
                file.suffix
            ]
            + "; charset=utf-8",
            len(content),
        )
        self.wfile.write(content)

    def do_POST(self):
        if not self.allowed() or self.headers.get_content_type() != "application/json":
            return self.send_error(403)
        try:
            length = int(self.headers.get("Content-Length", "0"))
            require(0 < length < 1048576)
            d = json.loads(self.rfile.read(length))
            if self.path == "/api/tokens":
                return self.reply(tokens(d))
            if self.path == "/api/check":
                validate(d["edits"])
                return self.reply({"ok": True})
            if self.path == "/api/fan":
                buf = fan(d)
                self.start("application/octet-stream", len(buf))
                return self.wfile.write(buf)
            if self.path == "/api/circuit":
                return self.reply(GPU.submit(circuit, d, patch).result())
            if self.path == "/api/calculation":
                return self.reply(GPU.submit(calculation, d, patch).result())
            if self.path in ("/api/matrix", "/api/plates"):
                buf = matrix(d) if self.path == "/api/matrix" else plates(d)
                self.start("application/octet-stream", len(buf))
                return self.wfile.write(buf)
            if self.path == "/api/heads":
                return self.reply(
                    GPU.submit(
                        head_data, d["trace"], d["layer"], d["position"], patch
                    ).result()
                )
            if self.path == "/api/generate":
                if not LOCK.acquire(timeout=1.2):
                    return self.reply(
                        {"error": "Generation in progress. Please retry in a moment."},
                        409,
                    )
                q = queue.Queue()
                stop = threading.Event()
                GPU.submit(run, d, q.put, stop)
                try:
                    self.start("application/x-ndjson")
                    while (message := q.get()) is not None:
                        self.wfile.write(json.dumps(message).encode() + b"\n")
                        self.wfile.flush()
                finally:
                    stop.set()
                return
            if self.path == "/api/export":
                edits = validate(d["edits"])
                keys = sorted(
                    set(e["key"] for e in edits),
                    key=lambda k: header[PREFIX + k]["data_offsets"][0],
                )
                self.start(
                    "application/octet-stream", FILE.stat().st_size, download=True
                )
                with FILE.open("rb") as f:
                    for key in keys:
                        a, b = header[PREFIX + key]["data_offsets"]
                        while f.tell() < OFFSET + a:
                            self.wfile.write(
                                f.read(min(1048576, OFFSET + a - f.tell()))
                            )
                        self.wfile.write(memoryview(modified(key, edits)).cast("B"))
                        f.seek(OFFSET + b)
                    while block := f.read(1048576):
                        self.wfile.write(block)
                return
            self.send_error(404)
        except (BrokenPipeError, ConnectionResetError):
            pass
        except Exception as ex:
            self.reply({"error": str(ex) or "Invalid request"}, 400)


if __name__ == "__main__":
    require(FILE.stat().st_size == 1706030684, "Incomplete Qwen checkpoint")
    launch = "--open" in sys.argv
    try:
        server = ThreadingHTTPServer(("127.0.0.1", 8974), Handler)
    except OSError:
        if (
            launch
            and json.load(urlopen(URL + "/api/info", timeout=2)).get("model")
            == MODEL_ID
        ):
            webbrowser.open(URL)
            sys.exit()
        raise
    READY = GPU.submit(load)
    READY.result()
    print("Lattice Studio  " + URL + "   •   Press Ctrl+C to stop.", flush=True)
    if launch:
        webbrowser.open(URL)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        server.server_close()
