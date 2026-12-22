let info,
  edits = [],
  past = [],
  future = [],
  historyList = [],
  layer = 14,
  key = "layers.14.mlp.down_proj.weight",
  expanded = 14,
  view = false,
  extent,
  selection,
  request = 0,
  tex,
  dragStart;
let tokens = { ids: [], pieces: [] },
  showIDs = false,
  revision = 0,
  settings = { temp: 0, p: 0.9, max: 160, seed: 42 },
  controller,
  last,
  tokenTimer;
const fmt = (x) => x.toLocaleString("en-US");
const group = (k) =>
  k.startsWith("layers.")
    ? Number(k.split(".")[1])
    : k.startsWith("embed")
      ? -1
      : 24;
const short = (k) =>
  k
    .replace(/^layers\.\d+\./, "")
    .replace(/\.weight$/, "")
    .replace(/^(linear_attn|self_attn)\./, "attn.");
const name = (i) =>
  i === -1 ? "Embedding" : i === 24 ? "Final norm" : "L" + i;
const shape = (t) => t.shape.join("×");
const full = () => [0, info.tensors[key].r - 1, 0, info.tensors[key].c - 1];
const active = () => edits.filter((e) => e.on);
const progress = (msg) => {
  $("metrics").textContent = msg;
};
const err = (e) => toast(e.message);
async function api(url, data, signal) {
  const r = await fetch(
    "/api/" + url,
    data
      ? {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(data),
          signal,
        }
      : {},
  );
  if (!r.ok) throw Error((await r.json()).error || "Request failed");
  return r;
}
const json = async (url, data) => (await api(url, data)).json();
const tensors = (i) =>
  Object.keys(info.tensors)
    .filter((k) => group(k) === i)
    .sort((a, b) => order(a) - order(b));
function order(k) {
  const n = short(k);
  return n.startsWith("attn")
    ? [
        "dt_bias",
        "A_log",
        "conv1d",
        "norm",
        "out_proj",
        "in_proj_qkv",
        "in_proj_z",
        "in_proj_b",
        "in_proj_a",
        "q_proj",
        "k_proj",
        "v_proj",
        "o_proj",
        "q_norm",
        "k_norm",
      ].indexOf(n.split(".")[1])
    : n.startsWith("mlp")
      ? 30 + ["gate_proj", "up_proj", "down_proj"].indexOf(n.split(".")[1])
      : 50;
}
function tree(reveal = false) {
  const root = $("tree"),
    scroll = root.scrollTop,
    filter = $("filter").value.toLowerCase().trim(),
    on = active();
  const frag = document.createDocumentFragment();
  for (let i = -1; i <= 24; i++) {
    const type =
      info.types[i]?.replace("_", " ") || (i < 0 ? "Token table" : "Output");
    const matches = (name(i) + " " + type).toLowerCase().includes(filter);
    const ks = tensors(i).filter(
      (k) => matches || (short(k) + " " + k).toLowerCase().includes(filter),
    );
    if (!ks.length) continue;
    const open = filter ? true : expanded === i;
    const b = btn(
      "",
      () => {
        if (open && !filter) {
          expanded = null;
          tree();
        } else selectGroup(i);
      },
      "layer " +
        (i === -1 || i === 24 ? "special" : i % 4 === 3 ? "full" : "") +
        (open ? " open" : "") +
        (on.some((e) => group(e.key) === i) ? " changed" : ""),
    );
    b.dataset.layer = i;
    b.innerHTML = '<i data-i="down">' + icon("down") + "</i>";
    b.append(el("strong", name(i)), el("span", type));
    b.setAttribute("aria-expanded", open);
    frag.append(b);
    if (open)
      for (const k of ks) {
        const t = info.tensors[k];
        const item = btn(
          "",
          () => {
            if (innerWidth <= 1140)
              document.querySelector("main").classList.remove("hideTree");
            if (!view && group(k) >= 0 && group(k) < 24) openFan(k);
            else {
              select(k);
              mode(true);
            }
          },
          "tensor" +
            (k === key ? " selected" : "") +
            (on.some((e) => e.key === k) ? " changed" : ""),
        );
        item.append(el("span", short(k)), el("small", shape(t)));
        item.title = k + " · " + t.dtype;
        item.dataset.key = k;
        frag.append(item);
      }
  }
  if (!frag.childNodes.length)
    frag.append(el("p", "No matching tensor.", "tip"));
  root.replaceChildren(frag);
  root.scrollTop = scroll;
  if (reveal) {
    const row = root.querySelector(".selected");
    if (row)
      root.scrollTop =
        row.getBoundingClientRect().top -
        root.getBoundingClientRect().top +
        root.scrollTop -
        root.clientHeight * 0.7;
  }
}
function selectGroup(i) {
  $("filter").value = "";
  const ks = tensors(i);
  select(
    ks.find((k) => short(k) === short(key)) ||
      ks.find((k) => k.includes("down_proj")) ||
      ks[0],
    true,
  );
}
function select(k, reveal = false) {
  if (fanView && !selectingFan) closeFan(false);
  key = k;
  layer = expanded = group(k);
  extent = full();
  selection = [0, 0, 0, 0];
  tree(reveal);
  status();
  draw();
  if (view) matrix();
  reading();
  overlay();
}
function status() {
  spec();
  const t = info.tensors[key];
  $("path").replaceChildren(
    el("b", name(layer) + "  /  " + short(key)),
    "  ·  " +
      shape(t) +
      "  ·  " +
      (active().length ? active().length + " active" : "No active edits"),
  );
  $("compare").disabled = !active().length || !!controller;
}
$("filter").oninput = () => tree();
$("collapse").onclick = () =>
  document.querySelector("main").classList.toggle("hideTree");
function mode(on) {
  if (on && fanView) closeFan(false);
  if (on && innerWidth <= 1140)
    document.querySelector("main").classList.remove("hideTree");
  if (on && innerWidth <= 850) $("viewer").scrollIntoView({ block: "start" });

  if (view === on) return;
  view = on;
  $("math").hidden = $("world").hidden = on;
  $("transport").hidden = on || !frameAt();
  $("matrix").hidden = !on;
  $("mx").classList.toggle("active", on);
  $("space").classList.toggle("active", !on);
  if (on) {
    hideTip();
    if (!live && playing) seek(indexT);
    matrix();
  } else draw();
}
$("mx").onclick = () => mode(true);
$("inspect").onclick = enterLayer;
$("space").onclick = () => (fanView ? closeFan() : mode(false));
$("expand").onclick = () => $("viewer").classList.toggle("big");
$("fit").onclick = () => {
  if (fanView) resetFanCamera();
  else if (!view) fit();
  else {
    extent = full();
    matrix();
  }
};
function change(next) {
  if (next.length > 128)
    return toast("Save or remove edits before adding more.");
  past.push(edits);
  future = [];
  edits = next;
  renderEdits();
}
function renderEdits() {
  loadPlates();
  $("demo").hidden = !!edits.length;
  $("editCount").textContent = active().length + " / " + edits.length;
  $("undo").disabled = !past.length;
  $("redo").disabled = !future.length;
  $("revert").disabled = !edits.length;
  $("edits").replaceChildren(
    ...edits.map((e, i) => {
      const line = el("div", null, "row"),
        cb = el("input");
      cb.type = "checkbox";
      cb.checked = e.on;
      cb.title = "Enable edit";
      cb.onchange = () =>
        change(
          edits.map((item, j) =>
            i === j ? { ...item, on: cb.checked } : item,
          ),
        );
      const [a, b, x, y] = e.bounds;
      const link = btn(
        name(group(e.key)) + " · " + short(e.key),
        () => {
          $("filter").value = "";
          if (
            !view &&
            a === b &&
            x === y &&
            group(e.key) >= 0 &&
            group(e.key) < 24
          ) {
            if (innerWidth <= 1140)
              document.querySelector("main").classList.remove("hideTree");
            return openFan(e.key, a, x);
          }
          select(e.key, true);
          mode(true);
          selection = e.bounds.slice();
          showSelection();
        },
        "edit",
      );
      link.append(
        el(
          "small",
          e.op +
            (e.op === "zero" ? "" : " " + e.value) +
            " · " +
            (b - a + 1) +
            "×" +
            (y - x + 1),
        ),
      );
      const del = btn("×", () => change(edits.filter((_, j) => i !== j)));
      del.title = "Remove edit";
      line.append(cb, link, del);
      return line;
    }),
  );
  if (!edits.length)
    $("edits").append(el("div", "Select a tensor to edit its weights.", "tip"));
  tree();
  status();
  draw();
  if (view) matrix();
  if (fanView) refreshFan();
  if (initialized) scheduleEdit();
}
$("undo").onclick = () => {
  future.push(edits);
  edits = past.pop();
  renderEdits();
};
$("redo").onclick = () => {
  past.push(edits);
  edits = future.pop();
  renderEdits();
};
$("revert").onclick = () => change([]);
function download(data, filename) {
  let a = el("a");
  a.href = URL.createObjectURL(new Blob([data]));
  a.download = filename;
  a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 30000);
}
$("save").onclick = () =>
  download(
    JSON.stringify({ model: info.model, edits }, null, 2),
    "Qwen3.5-edits.json",
  );
$("load").onclick = () => $("file").click();
$("file").onchange = async () => {
  try {
    let f = $("file").files[0];
    if (!f) return;
    if (f.size > 1048576) throw Error("Choose a Lattice edit file.");
    const d = JSON.parse(await f.text());
    if (d.model !== info.model)
      throw Error("This edit file is for another checkpoint.");
    await json("check", d);
    change(d.edits);
    toast("Loaded edits");
  } catch (e) {
    err(e);
  } finally {
    $("file").value = "";
  }
};
async function exportWeights() {
  try {
    let writer;
    if (window.showSaveFilePicker) {
      const handle = await window.showSaveFilePicker({
        suggestedName: "Qwen3.5-edited.safetensors",
      });
      if (handle.name === "model.safetensors")
        throw Error("Choose a new name to preserve the original checkpoint.");
      writer = await handle.createWritable();
    }
    progress("Exporting checkpoint…");
    const r = await api("export", { edits });
    if (writer) await r.body.pipeTo(writer);
    else download(await r.blob(), "Qwen3.5-edited.safetensors");
    progress("Checkpoint exported");
  } catch (e) {
    if (e.name !== "AbortError") err(e);
    progress("Export cancelled");
  }
}
$("export").onclick = () =>
  modal(
    "Export",
    choice(
      "Edit set · JSON",
      "Small, reversible changes. Use Load edits to restore.",
      () => $("save").click(),
    ),
    choice(
      "Model weights · Safetensors",
      "1.71 GB with active edits. Save to a new file and keep the original checkpoint intact.",
      exportWeights,
    ),
    choice(
      "Experiment · JSON",
      "Prompt, token IDs, settings, edits and the last completed output.",
      () =>
        download(
          JSON.stringify(
            { model: info.model, tokens, settings, edits, last },
            null,
            2,
          ),
          "Lattice-experiment.json",
        ),
    ),
  );
function renderTokens() {
  $("chips").replaceChildren(
    ...tokens.pieces.map((p, i) => {
      const b = btn(
        p.replaceAll(" ", "▁").replaceAll("\n", "↵") +
          (showIDs ? " " + tokens.ids[i] : ""),
        () => editToken(i),
      );
      b.title = "Token ID " + tokens.ids[i];
      b.style.color = ["#91c9fa", "#c4a8fa", "#81ded1", "#f6bc91"][i % 4];
      return b;
    }),
    btn("+", () => editToken(tokens.ids.length)),
  );
  $("ids").textContent =
    tokens.ids.length + " tokens · " + (showIDs ? "Hide" : "Show") + " IDs";
}
let valid = false;
async function tokenize(data = { text: $("prompt").value }, preview = false) {
  clearTimeout(tokenTimer);
  const id = ++revision;
  valid = false;
  try {
    const t = await json("tokens", data);
    if (id !== revision) return false;
    tokens = t;
    valid = !preview;
    if (data.ids && !preview) $("prompt").value = t.text;

    renderTokens();
    return true;
  } catch (e) {
    err(e);
    return false;
  }
}
$("prompt").oninput = () => {
  valid = false;
  revision++;
  clearTimeout(tokenTimer);
  $("chips").replaceChildren();
  tokenTimer = setTimeout(() => tokenize(), 120);

  if (!$("prompt").value) resetDraft();
};
$("ids").onclick = () => {
  showIDs = !showIDs;
  renderTokens();
};
function editToken(i) {
  const id = tokens.ids[i],
    newToken = id === undefined;
  const input = el("input"),
    text = el("input"),
    row = el("div", null, "actions");
  input.type = "number";
  input.value = id ?? "";
  input.placeholder = "Token ID";
  text.placeholder = "Or enter text to tokenize";
  const set = async (action) => {
    try {
      let ids = tokens.ids.slice();
      if (action === "delete") ids.splice(i, 1);
      else {
        const v = text.value
          ? (await json("tokens", { text: text.value })).ids
          : [input.valueAsNumber];
        if (v.some((n) => !Number.isInteger(n) || n < 0 || n >= info.vocab))
          throw Error("Invalid token ID");
        ids.splice(
          i + (action === "after" ? 1 : 0),
          action === "replace" ? 1 : 0,
          ...v,
        );
      }
      const editing = last && !$("prompt").value;
      if (await tokenize({ ids })) {
        if (editing) reviseMode(true);
        close();
        $("prompt").focus();
      }
    } catch (e) {
      err(e);
    }
  };
  row.append(
    btn(newToken ? "Insert" : "Replace", () => set("replace"), "primary"),
  );
  if (!newToken)
    row.append(
      btn("Insert after", () => set("after"), "box"),
      btn("Delete", () => set("delete"), "box"),
    );
  modal(
    newToken ? "Insert token" : "Token " + i + " · " + tokens.pieces[i],
    el("label", "Vocabulary ID"),
    input,
    el("label", "Replacement text overrides the ID"),
    text,
    row,
  );
  if (!newToken)
    $("modalBody").append(
      choice(
        "Inspect embedding row " + id,
        "Open the shared input and output table.",
        () => {
          $("filter").value = "";
          select("embed_tokens.weight", true);
          selection = [id, id, 0, 1023];
          extent = [Math.max(0, id - 10), Math.min(248319, id + 10), 0, 1023];
          mode(true);
          matrix();
        },
      ),
    );
}
const examples = [
  "What is the capital of France? Answer in a sentence.",
  "Explain how attention works in a transformer in two sentences.",
  "What is the capital of Japan? Answer in one word.",
  "Write a Python function that reverses a string.",
  "Give me three ideas for an AI project.",
];
$("examples").onclick = () =>
  modal(
    "Examples",
    ...examples.map((s) =>
      choice(s, "Use this prompt", () => {
        $("prompt").value = s;
        tokenize();
      }),
    ),
  );
$("settings").onclick = () => {
  const input = {};
  const labels = [
    ["temp", "Temperature", 0, 2, 0.01],
    ["p", "Top P", 0.01, 1, 0.01],
    ["max", "Maximum output tokens", 1, 1024, 1],
    ["seed", "Random seed", 0, 4294967295, 1],
  ];
  const nodes = labels.map(([k, title, min, max, step]) => {
    const label = el("label", title),
      v = el("input");
    Object.assign(v, {
      type: "number",
      min,
      max,
      step,
      value: settings[k],
      required: true,
    });
    input[k] = v;
    label.append(v);
    return label;
  });
  modal(
    "Generation settings",
    el(
      "p",
      "Temperature 0 selects the most likely next token. Use the same seed and prompt to compare edits.",
      "tip",
    ),
    ...nodes,
    btn(
      "Save settings",
      () => {
        if (Object.values(input).some((v) => !v.reportValidity())) return;
        for (let k in input) settings[k] = input[k].valueAsNumber;
        close();
      },
      "primary",
    ),
  );
};
async function stream(job, signal, paint) {
  const r = await api("generate", { ...job, probe: traceLayer() }, signal),
    reader = r.body.pipeThrough(new TextDecoderStream()).getReader();
  let buf = "",
    result = { ...job, text: "", frames: [] };
  beginTrace(result);
  for (;;) {
    const part = await reader.read();
    if (part.done) break;
    const lines = (buf + part.value).split("\n");
    buf = lines.pop();
    for (const line of lines) {
      const m = JSON.parse(line);
      if (m.error) throw Error(m.error);
      if (m.done) {
        result.outputIds = m.ids;
        result.ms = m.ms;
        result.n = m.n;
      }
      if (m.trace) result.trace = m.trace;
      if (m.frames) {
        result.frames.push(...m.frames);
        if (m.graph) storeProbe(result, m.graph);
        incoming(result);
      }
      if (m.top) {
        result.top = m.top;
        prediction(result);
      }
      if (m.text !== undefined) {
        result.text = m.text;
        paint(m.text, m.n);
      }
    }
  }
  if (!result.ms) throw Error("Generation interrupted.");
  return result;
}
$("next").onclick = () => {
  if (!last) return;
  const nodes = [];
  for (const [label, item] of [
    ["Original", last.baseline],
    ["Last run", last],
  ]) {
    if (!item) continue;
    nodes.push(el("b", label));
    for (const [id, piece, p] of item.top)
      nodes.push(
        choice(
          piece.replaceAll(" ", "▁").replaceAll("\n", "↵") +
            "   " +
            (p * 100).toFixed(2) +
            "%",
          "Token " + id + " · Inspect embedding",
          () => {
            $("filter").value = "";
            select("embed_tokens.weight", true);
            selection = [id, id, 0, 1023];
            extent = [Math.max(0, id - 10), Math.min(248319, id + 10), 0, 1023];
            mode(true);
            matrix();
          },
        ),
      );
  }
  modal(
    "First response token",
    el("p", "Probabilities before sampling, after the chat template.", "tip"),
    ...nodes,
  );
};
$("history").onclick = () =>
  modal(
    "Run history",
    el(
      "p",
      "Select a run to restore its prompt, token IDs, settings, edits and output. History stays in this tab.",
      "tip",
    ),
    ...historyList.map((job) =>
      choice(
        job.prompt,
        job.edits.filter((e) => e.on).length +
          " edits · " +
          job.text.slice(0, 100),
        async () => {
          if (controller) return toast("Stop generation before restoring.");
          restoring = true;
          clearTimeout(editTimer);
          change(job.edits);
          restoring = false;
          settings = { temp: job.temp, max: job.max, p: job.p, seed: job.seed };
          await tokenize({ ids: job.ids });
          display(job);
          resetDraft();
          busy(false);
        },
      ),
    ),
  );
$("model").onclick = () =>
  modal(
    "Qwen3.5-0.8B",
    el(
      "p",
      "The text model runs locally with MLX on Apple silicon. It has " +
        fmt(info.count) +
        " language weights and uses a shared embedding and output table.",
    ),
    el("b", "24 decoder layers"),
    el(
      "p",
      "18 use gated linear attention. Every fourth layer uses full attention. This workspace supports text input, up to 4,096 prompt tokens and 1,024 generated tokens.",
    ),
    el(
      "p",
      "Weight edits are temporary. Save edits before closing the tab.",
      "tip",
    ),
  );
$("guide").onclick = () => {
  const type = info.types[layer],
    detail =
      type === "linear_attention"
        ? "A gated memory summarizes previous tokens. A short convolution mixes nearby features, and learned gates control writing and forgetting."
        : type === "full_attention"
          ? "Each token uses queries and keys to assign attention to earlier positions. It mixes their values and projects the result back into the residual stream."
          : "The input lookup and output classifier share a table. The final normalization scales features before scoring tokens.";
  modal(
    name(layer) + " · " + (type?.replace("_", " ") || "Model boundary"),
    el("p", detail),
    el("b", "Reading the model"),
    el(
      "p",
      "Each decoder layer has an attention branch and a feed-forward branch. Select a layer to expand its connections. Coral markers flag active weight edits. Click a colored MLP link to open its exact weight. Zoom into a layer to open every neuron. Scroll closer to read individual weights. Click a line to edit it in place. Use Matrix for rectangular edits. Enter L14 R12 C24 for one weight or L14 N2000-3000 for a range of MLP neurons.",
    ),
    el("b", "Live trace and replay"),
    el(
      "p",
      "Live follows completed token calculations at display speed. Replay slows them down in sequence. Prompt positions are processed in batches. The glowing marker illustrates execution order. The marker shows order rather than timing. The arch height shows branch RMS relative to input RMS. Connections resolves every causal position for a chosen head.",
    ),
    el("b", "Editing weights"),
    el(
      "p",
      "Select a tensor, drag a rectangle, then apply an operation. Multiply by 0 to silence a region. Live edits reruns the last message against the same conversation. Select a reply to trace its version. Follow-up messages use the edited reply when both are present.",
    ),
    el(
      "p",
      "Large matrices are sampled up to 640 × 320. Zoom in or enter exact inclusive coordinates to edit one value. Edits run in list order with rounding to the stored precision.",
      "tip",
    ),
  );
};
document.onkeydown = (e) => {
  if ($("modal").open) return;
  if (e.key === "Escape" && fanView) {
    closeFan();
    return;
  }
  if (e.key === "Escape") $("viewer").classList.remove("big");
  if ((e.metaKey || e.ctrlKey) && e.key === "Enter") {
    e.preventDefault();
    run();
  }
};
async function start() {
  new ResizeObserver(paintMatrix).observe($("surface"));
  new ResizeObserver(draw).observe(canvas);
  info = await json("info");
  $("count").textContent = info.types.length + " layers";
  select(key, true);
  renderEdits();
  busy(false);
  renderTokens();
  initialized = true;
  if (location.hash === "#neurons" && !view && !fanView)
    openFan("layers.14.mlp.down_proj.weight", 12, 24);
}
start().catch((e) => {
  $("empty").textContent =
    "Start the local server with Start Lattice.command. " + e.message;
});
