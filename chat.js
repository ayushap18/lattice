let initialized = false,
  editTimer,
  baseline,
  restoring = false,
  revising = false,
  pendingJob;
function busy(value) {
  $("run").innerHTML = "<i>" + icon(value ? "stop" : "send") + "</i>";
  $("run").title = value ? "Stop generating" : "Send message";
  $("compare").disabled = value || !active().length;
  for (const id of [
    "copy",
    "next",
    "connections",
    "repeat",
    "revise",
    "edited",
    "original",
  ])
    $(id).disabled = value || !last;
}
function reviseMode(on) {
  revising = on;
  $("chatHint").textContent = on
    ? "Editing last message · Enter to replace"
    : "Enter to send · Shift ↵ for newline";
}
function resetDraft() {
  clearTimeout(tokenTimer);
  revision++;
  valid = false;
  $("prompt").value = "";
  reviseMode(false);
  if (last) tokenize({ ids: last.ids }, true);
  else {
    tokens = { ids: [], pieces: [] };
    renderTokens();
  }
}
function layoutReply(job, dual) {
  showPanel(dual ? "compare" : "chat");
  describeRun(job);
  $("turn").hidden = false;
  $("empty").hidden = true;
  $("earlier").replaceChildren(
    ...job.context.map((t) => {
      const box = el("div", null, "old"),
        q = el("div", null, "question");
      q.append(el("div", t.prompt));
      box.append(
        q,
        el(
          "span",
          t.edited ? "Edited" : "Original AI",
          t.edited ? "badge isEdited" : "badge",
        ),
        el("p", t.text),
      );
      return box;
    }),
  );
  $("question").textContent = job.prompt;
  $("responses").classList.toggle("dual", dual);
  $("edited").querySelector("span").textContent = dual ? "Edited" : "Original";
  $("baseSide").hidden = !dual;
}
function renderReplies(job) {
  const changed = firstChange(job);
  for (const [id, item] of [
    ["answer", job],
    ["baseText", job.baseline],
  ]) {
    const box = $(id);
    box.replaceChildren();
    if (!item) continue;
    const offset = item.frames.length - item.n,
      parts = item.frames.slice(offset);
    if (!item.text) {
      box.textContent = "End of sequence.";
      continue;
    }
    if (parts.map((t) => t[1]).join("") !== item.text) {
      box.textContent = item.text;
      continue;
    }
    parts.forEach((t, j) => {
      const span = el("span", t[1], j === changed ? "firstDifference" : "");
      span.dataset.frame = offset + j;
      span.title =
        "Token " +
        (j + 1) +
        " · ID " +
        t[0] +
        " · " +
        percent(t[4]) +
        " before sampling";
      span.onclick = () => {
        if (controller) return;
        if (traceJob !== item) finishTrace(job, item === job.baseline);
        seek(j + offset);
      };
      box.append(span);
    });
  }
  $("predictions").replaceChildren(
    ...traceJob.top.slice(0, 3).map(([id, str, p]) => {
      const line = el("div"),
        bar = el("i"),
        fill = el("em");
      fill.style.width = p * 100 + "%";
      bar.append(fill);
      line.append(el("span", piece(str)), bar, el("small", percent(p)));
      line.title = "Token ID " + id;
      return line;
    }),
  );
}
function display(job) {
  last = job;
  layoutReply(job, !!job.baseline);
  finishTrace(job);
  $("prob").hidden = false;
  $("messages").scrollTop = $("earlier").offsetHeight;
}
function replyMetrics(job) {
  const count = traceJob.edits.filter((e) => e.on).length;
  const label =
    job.baseline && traceJob !== job
      ? "Original"
      : count === 1
        ? "1 edit"
        : count + " edits";
  progress(
    traceJob.n +
      " tokens · " +
      Math.round((traceJob.n * 1000) / traceJob.ms) +
      " tok/s · " +
      label,
  );
}
function scheduleEdit() {
  if (restoring) return;
  clearTimeout(editTimer);
  if (!$("auto").checked) {
    progress("Edits changed · Regenerate to update");
    return;
  }
  if (!pendingJob && !last) return;
  const target = pendingJob || last;
  controller?.abort();
  progress("Updating output…");
  editTimer = setTimeout(() => run(false, true, target), 220);
}
$("auto").onchange = () => {
  if ($("auto").checked) scheduleEdit();
  else clearTimeout(editTimer);
};
function sameInput(job, prev) {
  return (
    prev &&
    ["seed", "temp", "p", "max"].every((k) => job[k] === prev[k]) &&
    job.ids.join() === prev.ids.join() &&
    JSON.stringify(job.context) === JSON.stringify(prev.context)
  );
}
async function run(compare = false, automatic = false, source = last) {
  clearTimeout(editTimer);
  if (controller) {
    controller.abort();
    if (automatic)
      editTimer = setTimeout(() => run(compare, true, source), 120);
    return;
  }
  if (!automatic) {
    if (!$("prompt").value.trim() && !valid)
      return toast("Enter a message first.");
    if (!valid && !(await tokenize())) return;
    if (!tokens.ids.length) return toast("Enter a message first.");
  } else if (!source) return;
  if (controller) return;
  const context = automatic
    ? source.context
    : !last
      ? []
      : revising
        ? last.context
        : [
            ...last.context,
            {
              user: last.ids,
              assistant: last.outputIds,
              prompt: last.prompt,
              text: last.text,
              edited: !!last.baseline,
            },
          ];
  const job = {
    ...settings,
    ids: automatic ? source.ids : tokens.ids.slice(),
    prompt: automatic ? source.prompt : $("prompt").value,
    edits,
    context,
  };
  const dual = job.edits.some((e) => e.on),
    draft = revision;
  pendingJob = { ...job, resuming: !automatic || !!source?.resuming };
  controller = new AbortController();
  busy(true);
  layoutReply(job, dual);
  $("diff").hidden = $("prob").hidden = true;
  $("answer").textContent = $("baseText").textContent = "";
  $("messages").scrollTop = $("earlier").offsetHeight;
  progress("Generating…");
  try {
    const paint = (id) => (s, n) => {
      $(id).textContent = s;
      const box = $("messages");
      if (box.scrollHeight - box.clientHeight - box.scrollTop < 70)
        box.scrollTop = box.scrollHeight;
      if (!(n % 5)) progress(n + " tokens · streaming");
    };
    if (dual) {
      if (!sameInput(job, baseline)) {
        progress("Running original…");
        baseline = await stream(
          { ...job, edits: [] },
          controller.signal,
          paint("baseText"),
        );
      }
      $("baseText").textContent = baseline.text;
      progress("Running edited model…");
    }
    const result = await stream(job, controller.signal, paint("answer"));
    if (dual) result.baseline = baseline;
    else baseline = result;
    display(result);
    if (revision === draft && (!automatic || source.resuming)) resetDraft();
    historyList.unshift(result);
    if (historyList.length > 24) historyList.pop();
    while (
      historyList.length > 1 &&
      historyList.reduce((s, j) => s + j.frames.length, 0) > 12000
    )
      historyList.pop();
    if (compare) showComparison(result);
  } catch (e) {
    stopTrace();
    if (last) display(last);
    else {
      traceJob = null;
      reading();
      overlay();
      $("answer").textContent = e.name === "AbortError" ? "Stopped" : e.message;
    }
    progress(e.name === "AbortError" ? "Stopped" : "Generation failed");
    if (e.name !== "AbortError") err(e);
  } finally {
    pendingJob = null;
    controller = null;
    busy(false);
  }
}
$("run").onclick = () => run();
$("compare").onclick = () =>
  last?.baseline && last.edits === edits
    ? showComparison(last)
    : run(true, true);
$("repeat").onclick = () => run(false, true);
$("copy").onclick = async () => {
  try {
    await navigator.clipboard.writeText(traceJob.text);
    toast("Output copied");
  } catch {
    toast("Select the output and press ⌘C.");
  }
};
$("newChat").onclick = () => {
  if (controller) return toast("Stop generating before starting a new chat.");
  clearTimeout(editTimer);
  stopTrace();
  last = baseline = traceJob = null;
  showPanel("chat");
  describeRun(null);
  reading();
  resetDraft();
  busy(false);
  overlay();
  $("earlier").replaceChildren();
  $("turn").hidden = true;
  $("empty").hidden = false;
  $("prevT").disabled = $("nextT").disabled = $("follow").disabled = true;
  $("cursor").max = 0;
  $("cursor").value = 0;
  $("position").textContent = "0 / 0";
  $("focusToken").textContent = "Waiting for a message";
  for (const id of ["attRms", "ffRms", "outRms", "deltaRms"])
    $(id).textContent = "";
  $("prompt").focus();
};
$("tokensToggle").onclick = () => {
  $("chips").hidden = !$("chips").hidden;
};
$("wideChat").onclick = () => $("lab").classList.toggle("wide");
$("revise").onclick = () => {
  reviseMode(true);
  $("prompt").value = last.prompt;
  tokenize({ ids: last.ids });
  $("prompt").focus();
};
$("prompt").onkeydown = (e) => {
  if (e.key === "Enter" && !e.shiftKey && !e.isComposing) {
    e.preventDefault();
    e.stopPropagation();
    if (!controller) run();
  }
};
$("demo").onclick = () => {
  if (edits.length) return;
  document.querySelector("main").classList.remove("hideTree");
  select("layers.14.mlp.down_proj.weight", true);
  change([{ key, op: "zero", bounds: full(), value: 0, on: true }]);
};
