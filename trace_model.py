"""Trace the text decoder's real forward pass. All MLX work runs on one GPU worker."""

from collections import OrderedDict
from secrets import token_urlsafe
from time import monotonic

import numpy as np

# Per-run normalized inputs allow head inspection without another decoder pass.
# Keep a bounded cache on this Mac, dropping old runs as new traces arrive.
CACHE = OrderedDict()
MAX_BYTES = 512 * 1024**2


def trim():
    while CACHE and (
        len(CACHE) > 10
        or sum(x.size for x in CACHE.values()) > MAX_BYTES
        or monotonic() - next(iter(CACHE.values())).created > 1800
    ):
        CACHE.popitem(last=False)


class Trace:
    def __init__(self, model, edits, prompt, first, count, emit, stopped, decode):
        self.model = model
        self.edits = edits
        self.prompt = prompt
        self.first = first
        self.count = count
        self.emit = emit
        self.stopped = stopped
        self.decode = decode
        self.pos = 0
        self.parts = []
        self.pending = None
        self.final = None
        self.size = 0
        self.created = monotonic()
        self.handle = token_urlsafe(24)

    def make_cache(self):
        return self.model.make_cache()

    def __call__(self, inputs, cache):
        import mlx.core as mx
        from mlx_lm.models.base import create_attention_mask, create_ssm_mask

        if self.stopped.is_set():
            raise InterruptedError("Stopped")
        # Same operations, masks, caches and data types as Qwen3_5TextModel.
        body = self.model.model
        x = body.embed_tokens(inputs)
        fa = create_attention_mask(x, cache[body.fa_idx])
        linear = create_ssm_mask(x, cache[body.ssm_idx])
        norms = []
        signals = []
        for block, state in zip(body.layers, cache):
            norm = block.input_layernorm(x)

            if block.is_linear:
                att = block.linear_attn(norm, linear, state)
            else:
                att = block.self_attn(norm, fa, state)
            h = x + att
            post = block.post_attention_layernorm(h)
            norms.extend((norm, post))
            mlp = block.mlp(post)
            out = h + mlp
            signals.extend((x, att, mlp, out))
            x = out
        # One reduction for all four branches at every layer, no per-layer GPU waits.
        packed = mx.stack(norms, axis=2)[0]
        raw = mx.stack(signals, axis=2)[0].astype(mx.float32)
        rms = mx.sqrt(mx.mean(mx.square(raw), axis=-1))
        result = body.embed_tokens.as_linear(body.norm(x))
        mx.async_eval(packed, rms)
        n = inputs.shape[1]
        if self.pos < len(self.prompt):
            records = self.collect(packed, rms)
            frames = []
            for j, values in enumerate(records):
                pos = self.pos + j
                token = self.prompt[pos]
                role = (
                    "prompt"
                    if self.first <= pos < self.first + self.count
                    else ("history" if pos < self.first - 3 else "template")
                )
                frames.append([token, self.decode(token), role, values])
            self.pos += n
            self.emit(dict(trace=self.handle, frames=frames))
        else:
            # MLX-LM schedules the sampled token one step ahead. Match its
            # computation to the token yielded by generate_step before emitting.
            self.pending = (packed, rms)
        return result

    def collect(self, packed, rms):
        import mlx.core as mx

        data = np.array(packed.view(mx.uint16))
        stats = np.array(rms)
        if not np.isfinite(stats).all():
            raise ValueError("Non-finite activations. Reduce edit magnitude.")
        self.parts.append(data)
        self.size += data.nbytes
        return stats.round(7).astype(np.float64).round(7).tolist()

    def output(self, token, lp):
        if self.pending is None:
            raise RuntimeError("The decoder did not return the expected token trace.")
        values = self.collect(*self.pending)[0]
        self.pending = None
        return [
            int(token),
            self.decode(token),
            "output",
            values,
            float(np.exp(lp[token].item())),
        ]

    def finish(self):
        self.emit = self.stopped = self.decode = self.pending = None
        CACHE[self.handle] = self
        trim()


def head_data(handle, layer, pos, patch, recorded=None):
    """Reproject the exact recorded inputs for a single layer and causal prefix."""
    import mlx.core as mx
    import mlx.nn as nn
    from mlx_lm.models.gated_delta import compute_g, normalize_qk

    if recorded is None:
        trim()
    if recorded is None and handle not in CACHE:
        raise ValueError("Head cache expired. Run the prompt again to inspect it.")
    rec = recorded or CACHE[handle]
    if (
        type(layer) is not int
        or not 0 <= layer < 24
        or type(pos) is not int
        or not 0 <= pos < sum(len(p) for p in rec.parts)
    ):
        raise ValueError("Choose a recorded position and a decoder layer.")
    n = pos + 1
    data = np.concatenate([part[:, 2 * layer] for part in rec.parts])[:n]
    x = mx.array(data).view(mx.bfloat16)[None]
    relevant = [
        e
        for e in rec.edits
        if e["key"].startswith(
            (f"layers.{layer}.linear_attn.", f"layers.{layer}.self_attn.")
        )
    ]
    with patch(relevant):
        block = rec.model.layers[layer]
        if not block.is_linear:
            m = block.self_attn
            q = m.q_proj(x).reshape(1, n, m.num_attention_heads, -1)
            q = m.rope(m.q_norm(mx.split(q, 2, axis=-1)[0]).transpose(0, 2, 1, 3))
            k = m.k_proj(x).reshape(1, n, m.num_key_value_heads, -1)
            k = m.rope(m.k_norm(k).transpose(0, 2, 1, 3))
            k = mx.repeat(k, m.num_attention_heads // m.num_key_value_heads, axis=1)
            scores = mx.sum(q[:, :, -1:, :].astype(mx.float32) * k, axis=-1) * m.scale
            weights = np.array(mx.softmax(scores, axis=-1)[0])
            return dict(kind="full", weights=weights.tolist())
        m = block.linear_attn
        projected = m.in_proj_qkv(x)
        padded = mx.pad(projected, [(0, 0), (m.conv_kernel_size - 1, 0), (0, 0)])
        q, k, v = mx.split(
            nn.silu(m.conv1d(padded)), [m.key_dim, m.key_dim * 2], axis=-1
        )
        shape = (1, n, m.num_k_heads, m.head_k_dim)
        q, k = normalize_qk(
            q.reshape(shape), k.reshape(shape), inv_scale=m.head_k_dim**-0.5, eps=1e-6
        )
        g = compute_g(m.A_log, m.in_proj_a(x), m.dt_bias)
        beta = mx.sigmoid(m.in_proj_b(x))
        q, k, g, beta = [np.array(z[0].astype(mx.float32)) for z in (q, k, g, beta)]
        # Factor the gated delta recurrence backwards. Every coefficient
        # multiplies the post-convolution value vector at that position.
        carry = q[-1].copy()
        coefficients = np.empty_like(beta)
        for t in range(n - 1, -1, -1):
            coeff = beta[t] * np.sum(k[t] * carry, axis=-1)
            coefficients[t] = coeff
            carry = g[t, :, None] * (carry - coeff[:, None] * k[t])
        return dict(
            kind="linear",
            weights=coefficients.T.tolist(),
            retention=g[-1].tolist(),
            write=beta[-1].tolist(),
        )


def calculation(d, patch):
    """Evaluate a single projection row on a recorded decoder position."""
    import mlx.core as mx
    from mlx_lm.models.qwen3_next import swiglu

    trim()
    rec = CACHE.get(d["trace"])
    if rec is None:
        raise ValueError("Trace expired. Run the message again.")
    key = d["key"]
    prefix, idx, unit, proj, suffix = key.split(".")
    i = int(idx)
    valid = {
        "mlp": ("up_proj", "gate_proj", "down_proj"),
        "self_attn": ("q_proj", "k_proj", "v_proj"),
        "linear_attn": ("in_proj_qkv", "in_proj_z", "in_proj_a", "in_proj_b"),
    }
    if not (
        0 <= i < 24
        and prefix == "layers"
        and suffix == "weight"
        and proj in valid.get(unit, ())
    ):
        raise ValueError("Choose an input or feed-forward projection.")
    layer = rec.model.layers[i]
    row, col, pos = d["row"], d["col"], d["position"]
    if not all(type(v) is int and v >= 0 for v in (row, col, pos)):
        raise ValueError("Invalid coordinates")
    for part in rec.parts:
        if pos < len(part):
            arr = part[pos, 2 * i + int(unit == "mlp")]
            break
        pos -= len(part)
    else:
        raise ValueError("Position not recorded")
    x = mx.array(arr).view(mx.bfloat16)[None, None, :]
    edits = [e for e in rec.edits if e["key"].startswith(f"layers.{i}.{unit}.")]
    with patch(edits):
        if proj == "down_proj":
            x = swiglu(layer.mlp.gate_proj(x), layer.mlp.up_proj(x))
        op = getattr(getattr(layer, unit), proj)
        if row >= op.weight.shape[0] or col >= op.weight.shape[1]:
            raise ValueError("Outside tensor")
        w = op.weight[row].astype(mx.float32)
        feature = x[0, 0].astype(mx.float32)
        terms = w * feature
        return dict(
            weight=w[col].item(),
            feature=feature[col].item(),
            product=terms[col].item(),
            total=mx.sum(terms).item(),
            native=op(x)[0, 0, row].item(),
            count=terms.size,
        )


def circuit(d, patch, running=None):
    """Small, deterministic slice of one token at one decoder block.

    Use the run's normalized inputs. Only the active run already has its weights
    installed. During replay the GPU worker temporarily reinstalls this block.
    """
    import mlx.core as mx
    from mlx_lm.models.qwen3_next import swiglu
    from contextlib import nullcontext

    if running is None:
        trim()
    rec = running or CACHE.get(d["trace"])
    if rec is None:
        raise ValueError("Trace expired. Regenerate to inspect the graph.")
    i, pos = d["layer"], d["position"]
    if type(i) is not int or not 0 <= i < 24 or type(pos) is not int or pos < 0:
        raise ValueError("Invalid layer or position")
    cursor = pos
    for part in rec.parts:
        if cursor < len(part):
            arr = part[cursor, 2 * i + 1]
            break
        cursor -= len(part)
    else:
        raise ValueError("Position not recorded")
    edits = [e for e in rec.edits if e["key"].startswith(f"layers.{i}.")]
    with nullcontext() if running else patch(edits):
        heads = head_data(rec.handle, i, pos, lambda _: nullcontext(), rec)
        # Compute the whole nonlinear path before selecting graph vertices.
        m = rec.model.layers[i].mlp
        x = mx.array(arr).view(mx.bfloat16)[None, None, :]
        gate, up = m.gate_proj(x), m.up_proj(x)
        hidden = swiglu(gate, up)
        out = m.down_proj(hidden)
        mx.eval(x, hidden, out)

        def sample(v, count):
            a = np.array(v[0, 0].astype(mx.float32))
            ids = np.sort(np.argsort(-np.abs(a), kind="stable")[:count])
            return dict(ids=ids.tolist(), values=a[ids].tolist())

        inputs, neurons, outputs = sample(x, 7), sample(hidden, 9), sample(out, 7)

        def sub(op, rows, cols):
            a = mx.array(rows["ids"])[:, None]
            b = mx.array(cols["ids"])[None, :]
            return np.array(op.weight[a, b].astype(mx.float32)).tolist()

        edges = dict(
            gate=sub(m.gate_proj, neurons, inputs),
            up=sub(m.up_proj, neurons, inputs),
            down=sub(m.down_proj, outputs, neurons),
        )
        # Choose five source positions per group by maximum absolute mixing.
        # Retain the signs and unscaled coefficients of all displayed edges.
        weights = np.array(heads["weights"])
        groups = []
        for h in range(0, len(weights), 4):
            w = weights[h : h + 4]
            ids = np.sort(np.argsort(-np.max(np.abs(w), axis=0), kind="stable")[:5])
            groups.append(dict(ids=ids.tolist(), weights=w[:, ids].tolist()))
        return dict(
            layer=i,
            position=pos,
            groups=groups,
            kind=heads["kind"],
            inputs=inputs,
            neurons=neurons,
            outputs=outputs,
            edges=edges,
        )
