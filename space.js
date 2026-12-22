// 3D decoder overview and a sampled, token-specific block graph.
// The recording owns every value in the graph. The plate textures reflect current edits.
const canvas = $("canvas"),
  g = canvas.getContext("2d");
let angle = 0.43,
  tilt = 0.21,
  zoom = 1,
  dx = 0,
  dy = 0,
  drag,
  frame = 0,
  targets = [],
  tiles = [],
  tileVersion = 0,
  stamp = "",
  pictureToken,
  focusHead = 0;
let graph = null,
  requested = "",
  probeError = "",
  probePending = false,
  waitingProbe = null,
  probeTimer,
  latestSample;
const probeCache = new Map();
function storeProbe(job, data) {
  const id = job.trace + "/" + data.layer + "/" + data.position;
  probeCache.set(id, data);
  if (probeCache.size > 80) probeCache.delete(probeCache.keys().next().value);
  latestSample = { job, data };
}
function syncCircuit() {
  if (!info || view || fanView) return;
  const i = traceLayer(),
    job = traceJob;
  const id = frameAt() && job.trace ? job.trace + "/" + i + "/" + indexT : "";
  const modeID = id + "-" + live;
  if (requested === modeID) return;
  requested = modeID;
  graph = probeCache.get(id) || null;
  probeError = "";
  waitingProbe = null;
  clearTimeout(probeTimer);
  if (
    live &&
    latestSample?.job === job &&
    latestSample.data.layer === i &&
    following
  )
    graph = latestSample.data;
  if (playing && id && graph && !live) prefetchProbe(job, i, indexT + 1);
  if (!live && id && !graph) {
    waitingProbe = { id, modeID, job, i, position: indexT };
    probeTimer = setTimeout(fetchProbe, playing ? 8 : 42);
  }
  draw();
}
let prefetching = null;
function prefetchProbe(job, i, position) {
  const id = job.trace + "/" + i + "/" + position;
  if (
    prefetching ||
    probeCache.has(id) ||
    position >= job.frames.length ||
    document.hidden ||
    view
  )
    return;
  prefetching = id;
  json("circuit", { trace: job.trace, layer: i, position })
    .then((data) => {
      probeCache.set(id, data);
      if (probeCache.size > 80)
        probeCache.delete(probeCache.keys().next().value);
      if (requested === id + "-false") {
        graph = data;
        draw();
      }
    })
    .catch(() => {})
    .finally(() => {
      prefetching = null;
    });
}
async function fetchProbe() {
  if (probePending || !waitingProbe) return;
  const { modeID, job, i, position, id } = waitingProbe;
  waitingProbe = null;
  probePending = true;
  try {
    const data = await json("circuit", {
      trace: job.trace,
      layer: i,
      position,
    });
    probeCache.set(id, data);
    if (probeCache.size > 80) probeCache.delete(probeCache.keys().next().value);
    if (requested === modeID) {
      graph = data;
      draw();
      if (playing) prefetchProbe(job, i, position + 1);
    }
  } catch (e) {
    if (requested === modeID) {
      probeError = e.message;
      draw();
    }
  } finally {
    probePending = false;
    if (waitingProbe) fetchProbe();
  }
}
function draw() {
  if (!frame) frame = requestAnimationFrame(render);
}
function fit() {
  if (!fanView) frontView(false);
  angle = 0.43;
  tilt = 0.21;
  dx = dy = 0;
  zoom = 1;
  $("zoom").textContent = "100%";
  draw();
}
async function loadPlates() {
  const next = JSON.stringify(active());
  if (next === stamp) return;
  stamp = next;
  const job = ++tileVersion;
  try {
    const a = new Float32Array(
      await (await api("plates", { edits })).arrayBuffer(),
    );
    if (job !== tileVersion) return;
    tiles = Array.from({ length: 48 }, (_, k) => {
      const tile = el("canvas");
      tile.width = 32;
      tile.height = 128;
      const data = a.subarray(k * 4096, (k + 1) * 4096);
      const t = tile.getContext("2d"),
        im = t.createImageData(32, 128);
      const rms = Math.sqrt(data.reduce((s, v) => s + v * v, 0) / 4096) || 1;
      for (let j = 0; j < 4096; j++) {
        const v = clamp(data[j] / rms, -2, 2) / 2;
        const l = k % 2 ? 0.67 + v * 0.22 : 0.16 + v * 0.11;
        im.data.set([l * 190, l * 230, l * 252, 255], 4 * j);
      }
      t.putImageData(im, 0, 0);
      return tile;
    });
    draw();
  } catch (e) {
    stamp = "";
    err(e);
  }
}
const canvasTheme = getComputedStyle(document.documentElement);
const paint = (name) => canvasTheme.getPropertyValue("--" + name).trim();
const posColor = paint("positive"),
  negColor = paint("edit"),
  gold = paint("select"),
  blue = paint("linear"),
  aqua = paint("full"),
  purple = paint("mlp"),
  quiet = "#a8b1be",
  white = "#f1f5fb";
let front = false;
function frontView(on) {
  front = on;
  $("camera").setAttribute("aria-pressed", String(on));
  $("camera").title = on ? "Return to perspective" : "Align to front";
}
$("camera").onclick = () => {
  frontView(!front);
  hideTip();
  draw();
};
let W,
  H,
  pixel,
  band,
  scene,
  hot = null,
  links = [],
  vertices = [],
  routes = [],
  particles = [],
  geometryId = "";
const mix = (a, b, t) => a + (b - a) * t;
const alpha = (color, k) =>
  color +
  Math.round(clamp(k, 0, 1) * 255)
    .toString(16)
    .padStart(2, "0");
const mono = "Menlo,ui-monospace,monospace",
  sans = "-apple-system,BlinkMacSystemFont,Arial,sans-serif";
function textAt(
  s,
  x,
  y,
  c = quiet,
  size = 11,
  align = "center",
  face = mono,
  weight = 400,
  max = Infinity,
) {
  g.font = weight + " " + size + "px " + face;
  g.textAlign = align;
  g.textBaseline = "middle";
  g.fillStyle = c;
  g.fillText(s, x, y, Math.min(max, 2000));
}
function poly(points, fill, stroke, width = 1) {
  g.beginPath();
  g.moveTo(...points[0]);
  for (const p of points.slice(1)) g.lineTo(...p);
  if (fill) {
    g.closePath();
    g.fillStyle = fill;
    g.fill();
  }
  if (stroke) {
    g.strokeStyle = stroke;
    g.lineWidth = width;
    g.stroke();
  }
}
function circle(c, p, r, color, edge = null, w = 1) {
  c.beginPath();
  c.arc(...p, r, 0, Math.PI * 2);
  c.fillStyle = color;
  c.fill();
  if (edge) {
    c.strokeStyle = edge;
    c.lineWidth = w;
    c.stroke();
  }
}
function rect(x, y, w, h, r, fill, stroke) {
  g.beginPath();
  g.roundRect(x, y, w, h, r);
  g.fillStyle = fill;
  g.fill();
  if (stroke) {
    g.strokeStyle = stroke;
    g.lineWidth = 1;
    g.stroke();
  }
}
function path(points, color, width, context = g) {
  const [a, b, c, d] = points;
  context.beginPath();
  context.moveTo(...a);
  context.bezierCurveTo(...b, ...c, ...d);
  context.lineWidth = width;
  context.strokeStyle = color;
  context.stroke();
}
function along([a, b, c, d], t) {
  const u = 1 - t;
  return [0, 1].map(
    (k) =>
      u * u * u * a[k] +
      3 * u * u * t * b[k] +
      3 * u * t * t * c[k] +
      t * t * t * d[k],
  );
}
function bend(a, b, shift = 0) {
  return [
    a,
    [mix(a[0], b[0], 0.43), a[1] + shift],
    [mix(a[0], b[0], 0.57), b[1] + shift],
    b,
  ];
}
function groupOptions() {
  const i = traceLayer(),
    full = info.types[i] === "full_attention",
    field = $("headGroup");
  const total = full ? 2 : 4;
  if (field.options.length !== total) {
    const prior = +field.value || 0;
    field.replaceChildren(
      ...Array.from(
        { length: total },
        (_, j) => new Option("Heads " + 4 * j + "–" + (4 * j + 3), j),
      ),
    );
    field.value = String(Math.min(total - 1, prior));
  }
  const tag = [
    i,
    full,
    graph?.position,
    graph?.kind,
    probeError,
    live,
    traceJob?.trace,
  ].join("-");
  if (geometryId === tag) return;
  geometryId = tag;
  const n = $("probeName");
  n.replaceChildren(
    el("b", "L" + i),
    el("span", full ? "Full attention" : "Linear attention"),
  );
  if (graph) {
    const t = traceJob.frames[graph.position];
    n.append(
      el(
        "small",
        "·  " + piece(t[1]).slice(0, 8) + "  @" + (graph.position + 1),
      ),
    );
  }
}
function render() {
  frame = 0;
  W = canvas.clientWidth;
  H = canvas.clientHeight;
  if (!W || !H || view || !info) return;
  syncCircuit();
  pixel = Math.min(devicePixelRatio, 2);
  for (const surface of [canvas, pulse]) {
    if (
      surface.width !== Math.round(W * pixel) ||
      surface.height !== Math.round(H * pixel)
    ) {
      surface.width = Math.round(W * pixel);
      surface.height = Math.round(H * pixel);
    }
  }
  g.setTransform(pixel, 0, 0, pixel, 0, 0);
  g.clearRect(0, 0, W, H);
  g.lineCap = "round";
  g.lineJoin = "round";
  if (frameAt() !== pictureToken) {
    pictureToken = frameAt();
    hideTip();
  }
  links = [];
  vertices = [];
  particles = [];
  if (fanView) {
    renderFan();
    return;
  }
  setCamera();
  groupOptions();
  stack();
  g.save();
  g.beginPath();
  g.rect(0, band, W, H - band);
  g.clip();
  circuitScene(graph);
  g.restore();
  animateGraph();
}

function animateGraph() {
  if (!W || view || fanView || document.hidden) return;
  ctx.setTransform(pixel, 0, 0, pixel, 0, 0);
  ctx.clearRect(0, 0, W, H);
  const t = performance.now(),
    running = (playing || (live && following)) && frameAt();
  const layerIdx = clamp(Math.floor(stage), 0, 23);
  const token = frameAt();
  const label = token
    ? (traceJob.edits.some((e) => e.on)
        ? "Edited · "
        : traceJob === last?.baseline
          ? "Original · "
          : "") +
      piece(token[1]).slice(0, 15) +
      " · " +
      (running ? "L" + layerIdx : "position " + (indexT + 1))
    : "";
  if ($("tracedPiece").textContent !== label)
    $("tracedPiece").textContent = label;
  if (running && routes.length) {
    const route = routes[layerIdx],
      phase = (stage - layerIdx) * 2;
    for (const pathData of route) path(pathData, "#f2fdff", 1.9, ctx);
    const marker = along(route[phase >= 1 ? 1 : 0], phase % 1);
    circle(ctx, marker, 9, "#6fdfff3b");
    circle(ctx, marker, 4, "#fbfeff", "#6acaff", 1.6);
  }
  if (
    !graph ||
    !running ||
    matchMedia("(prefers-reduced-motion: reduce)").matches
  )
    return;
  ctx.save();
  ctx.beginPath();
  ctx.rect(0, band, W, H - band);
  ctx.clip();
  for (const [j, e] of particles.entries()) {
    const u = (t / 1950 + j * 0.209) % 1;
    const p = along(e.pts, u);
    circle(ctx, p, 4.4, alpha(e.col, 0.18));
    circle(ctx, p, 1.9, e.col);
  }
  ctx.restore();
}
function hitObject(x, y) {
  if (fanView) return fanHit(x, y);
  if (y >= 0 && y <= band) {
    return targets.find((t) => Math.abs(t.center[0] - x) <= t.span * 0.5);
  }
  if (y <= band) return;
  for (const v of vertices) {
    if (Math.hypot(v.p[0] - x, v.p[1] - y) <= v.r) return v;
    if (v.box) {
      const [a, b, w, h] = v.box;
      if (x >= a && x <= a + w && y >= b && y <= b + h) return v;
    }
  }
  // Find the nearest actual curved segment in screen space.
  let distance = 5,
    best;
  for (const l of links) {
    const p = l.pts;
    if (
      x < Math.min(p[0][0], p[3][0]) - 4 ||
      x > Math.max(p[0][0], p[3][0]) + 4
    )
      continue;
    let a = p[0];
    for (let j = 1; j <= 17; j++) {
      const b = along(p, j / 17),
        u = b[0] - a[0],
        v = b[1] - a[1];
      const f = clamp(
        ((x - a[0]) * u + (y - a[1]) * v) / (u * u + v * v || 1),
        0,
        1,
      );
      const d = Math.hypot(x - a[0] - u * f, y - a[1] - v * f);
      if (d < distance) {
        distance = d;
        best = l;
      }
      a = b;
    }
  }
  return best;
}
function hideTip() {
  if (fanView && hot) highlightWire(null);
  hot = null;
  $("graphTip").hidden = true;
  canvas.style.cursor = "grab";
}
function hoverGraph(x, y) {
  const found = hitObject(x, y);
  if (!found) {
    if (hot) {
      hideTip();
      if (!fanView) draw();
    }
    return;
  }
  const changed = hot?.id !== found.id;
  hot = found;
  canvas.style.cursor = "pointer";
  const tip = $("graphTip");
  if (changed) {
    tip.textContent = typeof hot.tip === "function" ? hot.tip() : hot.tip;
    tip.hidden = false;
    if (fanView) highlightWire(found);
    else draw();
  }
  const tw = tip.offsetWidth,
    th = tip.offsetHeight;
  tip.style.left =
    clamp(x + 15 + tw < W ? x + 15 : x - tw - 13, 5, W - tw - 5) + "px";
  tip.style.top =
    clamp(y > th + 20 ? y - th - 12 : y + 18, 4, H - th - 4) + "px";
}
function zoomTo(v, x = W / 2, y = scene?.mid || H / 2) {
  if (v >= 1.65) {
    const t = hitObject(x, y);
    if (t?.i != null && t.i !== layer) selectGroup(t.i);
    hideTip();
    if (t?.weight) openFan(...t.weight);
    else enterLayer();
    fit();
    return;
  }
  const next = clamp(v, 0.7, 1.79);
  if (y > band) {
    dx += (x - W / 2 - dx) * (1 - next / zoom);
    dy += (y - scene.mid - dy) * (1 - next / zoom);
  }
  zoom = next;
  $("zoom").textContent = Math.round(zoom * 100) + "%";
  hideTip();
  draw();
}
canvas.onwheel = (e) => {
  e.preventDefault();
  if (fanView) return fanWheel(e);
  const target = hitObject(e.offsetX, e.offsetY);
  if (e.deltaY < 0 && target?.i != null && target.i !== layer)
    selectGroup(target.i);
  zoomTo(zoom * Math.exp(-e.deltaY * 0.0026), e.offsetX, e.offsetY);
};
$("minus").onclick = () => zoomTo(zoom / 1.28);
$("plus").onclick = () => zoomTo(zoom * 1.28);
canvas.onpointerdown = (e) => {
  canvas.setPointerCapture(e.pointerId);
  drag = {
    x: e.offsetX,
    y: e.offsetY,
    angle,
    tilt,
    dx,
    dy,
    pan: e.shiftKey,
    moved: false,
  };
};
canvas.onpointermove = (e) => {
  const x = e.offsetX,
    y = e.offsetY;
  if (!drag) {
    hoverGraph(x, y);
    return;
  }
  const a = x - drag.x,
    b = y - drag.y;
  if (Math.hypot(a, b) > 3) drag.moved = true;
  if (!drag.moved) return;
  if (front && !drag.pan) frontView(false);
  hideTip();
  canvas.style.cursor = "grabbing";
  if (fanView) {
    fanOrbit(a, b);
    return;
  }
  if (drag.pan) {
    dx = drag.dx + a;
    dy = drag.dy + b;
  } else {
    angle = clamp(drag.angle + a * 0.005, -0.95, 0.95);
    tilt = clamp(drag.tilt + b * 0.003, -0.48, 0.48);
  }
  draw();
};
canvas.onpointerup = (e) => {
  const click = drag && !drag.moved;
  drag = null;
  hideTip();
  draw();
  if (!click) return;
  const z = hitObject(e.offsetX, e.offsetY);
  if (z?.i != null) {
    selectGroup(z.i);
    return;
  }
  if (fanView) {
    z?.action?.();
    return;
  }
  if (z?.action) {
    if (live && !z.weight) {
      toast("Inspect individual connections when the run finishes.");
      return;
    }
    if (graph && z.i == null && !live) seek(graph.position);
    z.action();
  }
};
canvas.onpointerleave = () => {
  if (!drag) {
    hideTip();
    if (!fanView) draw();
  }
};
canvas.onpointercancel = () => {
  drag = null;
  hideTip();
  draw();
};
canvas.ondblclick = (e) => {
  const z = hitObject(e.offsetX, e.offsetY);
  if (!fanView && z?.i != null) enterLayer();
};
$("headGroup").onchange = () => {
  focusHead = 0;
  hideTip();
  draw();
};
$("branch").onchange = () => {
  hideTip();
  draw();
};
$("probeName").onclick = () => $("connections").click();
$("graphInfo").onclick = () =>
  modal(
    "Reading the connections",
    el("b", "Decoder overview"),
    el(
      "p",
      "Each layer adds attention to its input, then adds an MLP update. The strip groups layers in fours. Each plate represents a block, with an attention texture on the first two and an MLP texture on the last two. Gold selects a layer. Coral marks edits. Thin lanes trace earlier residual states. Before a run, the lanes indicate structure only.",
    ),
    el("b", "Source positions → heads"),
    el(
      "p",
      "Each group shows up to five positions with the largest absolute mixing coefficient across the four heads. Full attention uses probabilities. Linear attention uses signed coefficients on post-convolution values. Select a head for its complete list.",
    ),
    el("b", "RMSNorm → SwiGLU → Down"),
    el(
      "p",
      "For this token, the graph selects the seven largest normalized inputs, nine gated neurons and seven down-projection outputs by absolute value. Before a run, the graph uses checkpoint channels 10–16 and neurons 22–30. Hover to see the product of a weight and its input. Click to pin a weight. Select the weight title for the full neuron.",
    ),
    el("b", "Strength and sign"),
    el(
      "p",
      "Width scales with the square root of absolute strength within each bundle. Mint is positive and coral is negative. Dashed paths show zero weights. White arcs carry residuals. Neutral links indicate structure. A link alone cannot establish the cause of a prediction.",
    ),
    el(
      "p",
      "During generation the graph samples the initial layer through position 256. Replay and paused inspection use the recorded token and selected layer. The position beside the layer identifies the displayed sample.",
      "tip",
    ),
  );
