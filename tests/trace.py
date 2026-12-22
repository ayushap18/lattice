"""Exercise generation, restoration, layer continuity and head measurements."""

import json
import math
from pathlib import Path
from urllib.request import Request, urlopen


def call(endpoint, data):
    return urlopen(
        Request(
            "http://127.0.0.1:8974/api/" + endpoint,
            json.dumps(data).encode(),
            {"Content-Type": "application/json"},
        )
    )


question = "Explain how attention works in a transformer in two sentences."


def test(prompt, edits, limit=110, seed=42, temp=0):
    ids = json.load(call("tokens", {"text": prompt}))["ids"]
    job = dict(ids=ids, seed=seed, temp=temp, p=0.9, max=limit, edits=edits)
    frames = []
    for line in call("generate", job):
        msg = json.loads(line)
        if "error" in msg:
            raise Exception(msg)
        frames.extend(msg.get("frames", []))
        if "trace" in msg:
            trace = msg["trace"]
        if "top" in msg:
            top = msg["top"]
        if "text" in msg:
            answer = msg["text"]
        if "done" in msg:
            done = msg
    assert [t[0] for t in frames if t[2] == "output"] == done["ids"]
    assert [t[0] for t in frames if t[2] == "prompt"] == ids
    assert all(len(t[3]) == 96 and all(math.isfinite(x) for x in t[3]) for t in frames)
    assert all(f[3][3:-1:4] == f[3][4::4] for f in frames)
    print(len(ids), done["n"], len(frames), done["ms"], top[0], answer[:65], flush=True)
    return dict(job=job, trace=trace, top=top, frames=frames, output=answer, done=done)


edit = json.loads(
    (Path(__file__).resolve().parents[1] / "examples" / "L14-demo.json").read_text()
)["edits"][0]
a = test(question, [])
b = test(question, [edit])
c = test(question, [{**edit, "on": False}])
assert a["frames"] == c["frames"] and a["output"] == c["output"]
assert a["output"] != b["output"]
assert a["top"][0][0] == 66983
assert math.isclose(a["top"][0][2], 0.2865048050880432, abs_tol=1e-4)
assert math.isclose(b["top"][0][2], 0.32465246319770813, abs_tol=1e-4)
assert all(t[3][58] == 0 for t in b["frames"])
for u, v in zip(a["frames"], b["frames"]):
    if u[0] != v[0]:
        break
    assert u[3][:58] == v[3][:58], (u[1], v[1])
idx = next(
    i for i, (x, y) in enumerate(zip(a["done"]["ids"], b["done"]["ids"])) if x != y
)
print("First difference at", idx + 1, a["done"]["ids"][idx], b["done"]["ids"][idx])
for layer in range(24):
    data = json.load(
        call("heads", {"layer": layer, "trace": a["trace"], "position": 28})
    )
    assert len(data["weights"]) == (8 if layer % 4 == 3 else 16)
    for head in data["weights"]:
        assert len(head) == 29 and all(math.isfinite(x) for x in head)
        if layer % 4 == 3:
            assert math.isclose(sum(head), 1, abs_tol=2e-6)
        else:
            assert max(map(abs, head)) > 0
print("All 24 layers and 336 heads checked")
