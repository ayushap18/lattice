// Trace records contain token id, decoded piece, role, four RMS values per layer,
// and (for generated tokens) the model probability before sampling.
let arrival = 0,
  interval = 35,
  traceJob,
  indexT = 0,
  stage = 0,
  playing = false,
  live = false,
  following = true,
  raf = 0,
  then = 0,
  diverged = -1;
const pulse = $("pulse"),
  ctx = pulse.getContext("2d");
const piece = (t) =>
  t.replaceAll(" ", "▁").replaceAll("\n", "↵").replaceAll("\t", "⇥") || "∅";
const number = (v) => Number(v.toPrecision(4)).toString();
const percent = (n) => (100 * n).toFixed(2) + "%";
const traceLayer = () => clamp(layer, 0, 23);
const frameAt = () => traceJob?.frames[indexT];
const unit = (i, axis) => frameAt()?.[3][4 * i + axis] || 0;
function overlay() {
  if (!info || view || fanView) return;
  syncCircuit();
  if (pictureToken !== frameAt()) draw();
  else animateGraph();
}
function reading() {
  if (info && !view) syncCircuit();
  const item = frameAt();
  $("transport").hidden = view || !item;
  syncRunPanel();
  if (!item) return;
  const i = traceLayer(),
    base = traceJob.baseline?.frames[indexT];
  $("position").textContent = indexT + 1 + " / " + traceJob.frames.length;
  $("cursor").max = traceJob.frames.length - 1;
  $("cursor").value = indexT;
  $("cursor").style.setProperty(
    "--pct",
    (100 * indexT) / Math.max(1, traceJob.frames.length - 1) + "%",
  );
  $("focusToken").textContent =
    item[2] + " · " + piece(item[1]) + "  #" + item[0];
  $("focusToken").title =
    "Choose a token" +
    (item[4] != null ? " · Predicted probability " + percent(item[4]) : "");
  $("focusLayer").textContent = "L" + i;
  $("attRms").textContent = "Attention " + unit(i, 1).toFixed(5);
  $("ffRms").textContent = "MLP " + unit(i, 2).toFixed(5);
  $("outRms").textContent = "Output RMS " + unit(i, 3).toFixed(5);
  let delta = "";
  if (base && indexT < diverged) {
    const diff = unit(i, 3) - base[3][4 * i + 3];
    delta = "Δ " + (diff >= 0 ? "+" : "") + number(diff);
  } else if (item[4] != null) delta = "P " + percent(item[4]);
  $("deltaRms").textContent = delta;
  $("phase").textContent =
    live && following ? "Live" : playing ? "Replay" : "Paused";
  $("playT").textContent = playing || (live && following) ? "Ⅱ" : "▶";
  $("playT").title =
    playing || (live && following) ? "Pause" : "Play recorded tokens";
  $("follow").disabled = !live || following;
  $("prevT").disabled = indexT === 0;
  $("nextT").disabled = indexT === traceJob.frames.length - 1;
  document
    .querySelectorAll(".currentPiece")
    .forEach((e) => e.classList.remove("currentPiece"));
  const button = (
    traceJob === last?.baseline ? $("baseText") : $("answer")
  ).querySelector('[data-frame="' + indexT + '"]');
  if (button) button.classList.add("currentPiece");
  if (
    item[2] === "prompt" &&
    (!$("prompt").value || traceJob.prompt === $("prompt").value)
  ) {
    const j = indexT - traceJob.frames.findIndex((t) => t[2] === "prompt");
    $("chips").children[j]?.classList.add("currentPiece");
  }
}
function requestFlow() {
  if (!raf) raf = requestAnimationFrame(animate);
}
function animate(now) {
  raf = 0;
  const dt = Math.min(0.1, (now - (then || now)) / 1000);
  then = now;
  if (playing && !document.hidden) {
    stage += (24 * dt) / Number($("pace").value);
    if (stage >= 24) {
      if (indexT + 1 < traceJob.frames.length) {
        indexT++;
        stage -= 24;
      } else {
        stage = 23;
        playing = false;
      }
      reading();
    }
  }
  if (live && following && frameAt()) {
    stage = 23 * clamp((performance.now() - arrival) / interval, 0, 1);
    reading();
    if (stage < 23) requestFlow();
  }
  overlay();
  if (playing) requestFlow();
}
function seek(pos) {
  if (!traceJob?.frames.length) return;
  playing = following = false;
  indexT = clamp(pos, 0, traceJob.frames.length - 1);
  stage = 23;
  reading();
  overlay();
}
function beginTrace(job) {
  traceJob = job;
  arrival = 0;
  live = following = true;
  playing = false;
  stage = indexT = 0;
  diverged = -1;
  $("phase").textContent = "Live";
  $("focusToken").textContent = "Reading prompt…";
  $("phase").classList.add("recording");
}
function incoming(job) {
  if (traceJob !== job || !following) return;
  const now = performance.now();
  if (arrival)
    interval = clamp(0.75 * interval + 0.25 * (now - arrival), 18, 140);
  arrival = now;
  indexT = job.frames.length - 1;
  stage = 0;
  requestFlow();
}
function stopTrace() {
  live = playing = following = false;
  $("phase").classList.remove("recording");
  reading();
}
function prediction(result) {
  if (!result.edits.some((e) => e.on) || !baseline) return;
  const orig = baseline.top[0],
    top = result.top[0];
  $("diff").hidden = false;
  $("original").disabled = $("edited").disabled = true;
  $("changeAt").textContent =
    piece(orig[1]) +
    " " +
    percent(orig[2]) +
    " → " +
    piece(top[1]) +
    " " +
    percent(top[2]);
}
function firstChange(job) {
  if (!job.baseline) return -1;
  const a = job.baseline.outputIds,
    b = job.outputIds;
  for (let i = 0; i < Math.max(a.length, b.length); i++)
    if (a[i] !== b[i]) return i;
  return -1;
}
function finishTrace(job, original = false) {
  const wasFollowing = following || traceJob !== job;
  stopTrace();
  traceJob = original ? job.baseline : job;
  const changed = firstChange(job),
    offset = traceJob.frames.length - traceJob.n;
  diverged = changed < 0 ? Infinity : offset + changed;
  $("diff").hidden = !job.baseline;
  $("original").disabled = $("edited").disabled = false;
  $("original").classList.toggle("chosen", original);
  $("edited").classList.toggle("chosen", !original);
  if (job.baseline)
    $("changeAt").textContent =
      changed < 0 ? "Same output IDs" : "First change · token " + (changed + 1);
  renderReplies(job);
  replyMetrics(job);
  if (wasFollowing) {
    indexT =
      changed >= 0
        ? Math.min(offset + changed - 1, traceJob.frames.length - 1)
        : traceJob.frames.findIndex((t) => t[2] === "prompt");
    if (indexT < 0) indexT = 0;
    playing =
      changed < 0 &&
      !view &&
      !fanView &&
      !matchMedia("(prefers-reduced-motion: reduce)").matches;
    stage = playing ? 0 : 23;
  } else indexT = clamp(indexT, 0, traceJob.frames.length - 1);
  then = 0;
  reading();
  requestFlow();
}
$("original").onclick = () => {
  if (last?.baseline) {
    finishTrace(last, true);
  }
};
$("edited").onclick = () => {
  if (last) finishTrace(last);
};
$("prevT").onclick = () => seek(indexT - 1);
$("nextT").onclick = () => seek(indexT + 1);
$("cursor").oninput = () => seek(+$("cursor").value);
$("playT").onclick = () => {
  if (!traceJob?.frames.length) return;
  if (playing || (live && following)) {
    playing = following = false;
    reading();
    return;
  }
  if (indexT === traceJob.frames.length - 1) indexT = 0;
  if (stage >= 23) stage = 0;
  playing = true;
  then = 0;
  reading();
  requestFlow();
};
$("follow").onclick = () => {
  playing = false;
  following = true;
  incoming(traceJob);
};
$("focusToken").onclick = () => {
  if (!frameAt()) return;
  seek(indexT);
  const list = el("div", null, "pieces");
  traceJob.frames.forEach(([id, p, role, values, prob], j) => {
    const b = btn(
      piece(p),
      () => {
        close();
        seek(j);
      },
      role + (j === indexT ? " here" : ""),
    );
    b.title =
      j +
      1 +
      " · " +
      role +
      " · ID " +
      id +
      (prob == null ? "" : " · " + percent(prob));
    list.append(b);
  });
  modal(
    "Token sequence",
    el(
      "p",
      "Prompt tokens are blue, previous turns are purple, template tokens are gray and generated tokens are teal. Pick one to inspect its recorded pass.",
      "tip",
    ),
    list,
  );
  list.querySelector(".here")?.scrollIntoView({ block: "nearest" });
};
function showComparison(job) {
  if (!job.baseline) return;
  const nodes = [
    el("b", "Original"),
    el("p", job.baseline.text),
    el("b", "Edited"),
    el("p", job.text),
  ];
  const j = firstChange(job),
    base = job.baseline;
  nodes.push(
    el(
      "p",
      j < 0
        ? "Both runs produced identical token IDs."
        : "First difference at output " +
            (j + 1) +
            " · ID " +
            (base.outputIds[j] ?? "end") +
            " → " +
            (job.outputIds[j] ?? "end"),
    ),
  );
  for (const e of job.edits.filter((e) => e.on))
    nodes.push(
      el(
        "div",
        name(group(e.key)) +
          " · " +
          short(e.key) +
          " · " +
          e.op +
          " " +
          e.value +
          " · [" +
          e.bounds.join(", ") +
          "]",
        "tip",
      ),
    );
  nodes.push(
    el(
      "p",
      "Identical prompt IDs, seed " +
        job.seed +
        ", temperature " +
        job.temp +
        " and top P " +
        job.p +
        ". See Probabilities for first-token scores.",
      "tip",
    ),
  );
  modal("Compare outputs", ...nodes);
}
let inspectorId = 0;
$("connections").onclick = async () => {
  if (!frameAt() || controller) return;
  seek(indexT);
  const job = traceJob,
    pos = indexT,
    token = frameAt(),
    seq = ++inspectorId;
  const description = el(
    "p",
    token[2] +
      " " +
      (pos + 1) +
      " · " +
      piece(token[1]) +
      " · ID " +
      token[0] +
      (token[4] == null
        ? ""
        : " · P " + percent(token[4]) + " before sampling"),
    "tip",
  );
  const controls = el("div", null, "row"),
    ls = el("select"),
    hs = el("select"),
    body = el("div"),
    block = el("div");
  ls.setAttribute("aria-label", "Inspect layer");
  hs.setAttribute("aria-label", "Inspect head");
  info.types.forEach((type, i) =>
    ls.add(new Option("L" + i + " · " + type.split("_")[0], i)),
  );
  ls.value = traceLayer();
  controls.append(ls, hs);
  const table = el("details"),
    summary = el("summary", "All 24 layers · RMS");
  table.append(summary);
  const grid = el("div", null, "signals");
  for (const heading of ["Layer", "Input", "Attention", "MLP", "Output"])
    grid.append(el("b", heading));
  info.types.forEach((_, i) => {
    grid.append(
      btn("L" + i, () => {
        ls.value = i;
        ls.onchange();
        table.open = false;
      }),
    );
    for (let j = 0; j < 4; j++)
      grid.append(el("span", number(token[3][4 * i + j])));
  });
  table.append(grid);
  modal("Token connections", description, controls, block, body, table);
  let call = 0;
  ls.onchange = async () => {
    const i = +ls.value,
      n = ++call;
    if (i !== layer) selectGroup(i);
    block.textContent =
      "Input " +
      number(unit(i, 0)) +
      "  →  attention " +
      unit(i, 1).toFixed(5) +
      "  →  MLP " +
      unit(i, 2).toFixed(5) +
      "  →  output " +
      unit(i, 3).toFixed(5);
    block.className = "tip";
    hs.disabled = true;
    body.textContent = "Reading head weights…";
    try {
      const data = await json("heads", {
        layer: i,
        position: pos,
        trace: job.trace,
      });
      if (call !== n || seq !== inspectorId) return;
      hs.replaceChildren(
        ...data.weights.map((_, h) => new Option("Head " + h, h)),
      );
      if (i === traceLayer())
        hs.value = String(
          Math.min(
            data.weights.length - 1,
            +$("headGroup").value * 4 + focusHead,
          ),
        );
      hs.disabled = false;
      hs.onchange = () => {
        const h = +hs.value,
          linear = data.kind === "linear",
          values = data.weights[h];
        focusHead = h % 4;
        $("headGroup").value = String(Math.floor(h / 4));
        draw();
        const max = Math.max(...values.map(Math.abs)) || 1;
        const text = linear
          ? "Signed mixing coefficients for post-convolution value vectors. Retention " +
            number(data.retention[h]) +
            " · write gate " +
            number(data.write[h]) +
            "."
          : "Causal attention probabilities over all positions up to this token. Total " +
            percent(values.reduce((a, b) => a + b, 0)) +
            ".";
        const list = el("div", null, "influence");
        body.replaceChildren(
          el("p", text, "tip"),
          list,
          el(
            "p",
            "Reconstructed from recorded inputs. These weights describe mixing inside one head, before the output gate. They do not establish which token caused an answer.",
            "tip",
          ),
        );
        values
          .map((v, j) => ({ v, j }))
          .sort((a, b) => Math.abs(b.v) - Math.abs(a.v))
          .forEach(({ v, j }) => {
            const t = job.frames[j],
              b = btn(
                "",
                () => {
                  close();
                  seek(j);
                },
                "edge",
              );
            b.title = "Source " + (j + 1) + " · " + t[2] + " · ID " + t[0];
            const track = el("i"),
              bar = el("em");
            bar.style.width = (100 * Math.abs(v)) / max + "%";
            if (v < 0) bar.style.background = "#fc9c79";
            track.append(bar);
            b.append(
              el("span", j + 1 + " " + piece(t[1])),
              track,
              el("small", linear ? number(v) : percent(v)),
            );
            list.append(b);
          });
      };
      hs.onchange();
    } catch (e) {
      if (n === call) body.textContent = e.message;
    }
  };
  ls.onchange();
};
