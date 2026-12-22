"""Compare the decoder weight API to an independent safetensors reader."""

import server as s
import numpy as np
from safetensors import safe_open
from ml_dtypes import bfloat16

count = 0
with safe_open(str(s.FILE), framework="np") as actual:
    for k, t in s.TENSORS.items():
        if not k.startswith("layers."):
            continue
        down = k.endswith("mlp.down_proj.weight")
        n = (t["c"] if down else t["r"]) - 1
        c = (t["r"] if down else t["c"]) - 1
        row, col = (c, n) if down else (n, c)
        edits = [
            dict(key=k, op="set", bounds=[row, row, col, col], value=0.123456, on=True)
        ]
        a = np.frombuffer(s.fan(dict(key=k, index=n, edits=edits)), dtype=np.float32)
        offset = 0
        if ".mlp." in k:
            assert a.size == 6144
            offset = ["gate", "up", "down"].index(k.split(".")[-2].split("_")[0]) * 2048
        orig = a[offset : offset + c + 1]
        modified = a[offset + c + 1 : offset + (c + 1) * 2]
        raw = actual.get_slice(s.PREFIX + k)
        if down:
            src = raw[:, n : n + 1]
        elif len(t["shape"]) == 1:
            src = raw[:]
        else:
            src = raw[n : n + 1, :]
        np.testing.assert_array_equal(orig, src.reshape(-1).astype(np.float32))
        np.testing.assert_array_equal(modified[:-1], orig[:-1])
        assert modified[-1] == np.float32(
            bfloat16(0.123456) if t["dtype"] == "BF16" else 0.123456
        )
        count += 1
assert count == 318
print("Verified exact values & isolated last-cell edits on", count, "decoder tensors.")
