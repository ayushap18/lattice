const { chromium } = require("playwright");
(async () => {
  const browser = await chromium.launch({
    executablePath: process.env.CHROMIUM_PATH,
  });
  try {
    const page = await browser.newPage({
      viewport: { width: 1440, height: 900 },
    });
    page.on("console", (m) => console.log(m.text()));
    page.on("pageerror", (e) => console.log(e));
    page.on("crash", () => console.error("Crash"));
    let generations = 0;
    page.on("request", (request) => {
      if (new URL(request.url()).pathname === "/api/generate") generations++;
    });
    await page.goto("http://127.0.0.1:8974");
    const assert = require("node:assert/strict");
    const errors = [];
    page.on("pageerror", (e) => errors.push(String(e)));
    const $ = (s) => page.locator(s),
      ev = (s) => page.evaluate(s),
      click = (s) => $(s).click(),
      wait = async (s) => {
        for (let i = 0; i < 160; i++) {
          if (await ev(s)) return;
          await page.waitForTimeout(100);
        }
        throw Error(s);
      };
    page.setDefaultTimeout(6000);
    await page.setViewportSize({ width: 949, height: 980 });
    const checkEmpty = async () => {
      assert.equal(await $("#prompt").inputValue(), "");
      assert.ok(await $("#empty").isVisible());
      assert.ok(await $("#turn").isHidden());
      assert.ok(await $("#transport").isHidden());
      assert.equal(await ev("tokens.ids.length"), 0);
    };
    await wait("initialized && targets.length === 24");
    await checkEmpty();
    assert.equal(generations, 0);
    await $("#prompt").fill("Hello");
    await wait("valid && tokens.pieces.length===1");
    await click("#chips button:first-child");
    await $("#modalBody input[type=text],#modalBody input:not([type])").fill(
      "Paris",
    );
    await click("#modalBody .primary");
    await wait('valid && $("prompt").value==="Paris"');
    await click("#chips button:first-child");
    await page.getByRole("button", { name: "Delete", exact: true }).click();
    await wait(
      '!$("modal").open && !$("prompt").value && tokens.ids.length===0',
    );
    await wait("sample&&pinned?.value!=null");
    const original = -0.0002994537353515625;
    assert.equal(+(await $("#quickValue").inputValue()), original);
    await $("#quickValue").fill("0.125");
    await click("#quickApply");
    await wait("pinned.value===0.125&&sample?.edges.down[2][2]===0.125");
    assert.deepEqual(await ev("edits[0].bounds"), [12, 12, 24, 24]);
    await click("#quickUndo");
    await wait("!edits.length&&pinned.value===" + original);
    assert.equal(generations, 0);
    await click("#examples");
    await page
      .getByRole("button", { name: /Explain how attention works/ })
      .click();
    await wait("valid");
    assert.equal(generations, 0);
    await $("#prompt").press("Enter");
    await wait("last&&!controller&&graph");
    assert.equal(generations, 1);
    assert.ok(await $("#transport").isVisible());
    await ev("seek(28)");
    await wait("graph?.position===28&&links.length>100");
    const pos = async (s) => {
      const b = await $("#canvas").boundingBox(),
        p = await ev(s);
      return [b.x + p[0], b.y + p[1]];
    };
    const ready = async () => {
      await wait("!!fanView?.values&&!fanView.pending&&!frame");
      assert.ok(
        await ev(
          '!view&&$("matrix").hidden&&$("space").classList.contains("active")',
        ),
      );
    };
    const type = async (id, n) => {
      await $(id).fill(String(n));
      await $(id).press("Enter");
    };
    await click("#camera");
    await wait("front&&!frame");
    assert.equal(await $("#camera").getAttribute("aria-pressed"), "true");
    await click("#fit");
    await wait("!front&&!frame");
    for (let i = 0; i < 24; i++) {
      await page.mouse.click(...(await pos("targets[" + i + "].center")));
      await wait("graph?.layer===" + i + "&&!frame&&links.length===209");
      assert.equal(await ev("graph.groups.length"), i % 4 === 3 ? 2 : 4);
      assert.equal(await ev("links.filter(l=>l.weight).length"), 189);
    }
    console.log(
      "Verified token replacement, deletion and both attention types across all 24 circuits.",
    );
    const m = await pos("targets[6].center");
    await page.mouse.move(...m);
    for (let i = 0; i < 3; i++) {
      await page.mouse.wheel(0, -85);
      await page.waitForTimeout(80);
    }
    await ready();
    assert.equal(await ev("layer"), 6);
    await click("#camera");
    await wait("front&&!frame");
    await click("#camera");
    await wait("!front&&!frame");
    assert.equal(await ev("fanObjects.filter(x=>x.neuron!=null).length"), 3584);
    assert.equal(await ev("fanScene.curves.length"), 3072);
    console.log("Layer zoom and all vertices passed");
    await page.mouse.click(...(await pos("fanObjects[3583].p")));
    await ready();
    assert.equal(await ev("fanView.n"), 3583);
    await type("#channelID", 1023);
    await ready();
    assert.deepEqual(await ev("selection"), [1023, 1023, 3583, 3583]);
    await $("#fanLayer").selectOption("14");
    await type("#goto", "L14 R12 C24");
    await ready();
    assert.equal(
      +(await $("#directWeight").inputValue()),
      -0.0002994537353515625,
    );
    await type("#directWeight", 0.125);
    await wait("!controller&&!!last?.baseline&&last.edits.length===1");
    await ready();
    assert.equal(+(await $("#directWeight").inputValue()), 0.125);
    assert.equal(await ev("edits[0].key"), "layers.14.mlp.down_proj.weight");
    assert.deepEqual(await ev("edits[0].bounds"), [12, 12, 24, 24]);
    console.log("Saved", await ev("edits"));

    await click("#edgeMath");
    await wait('$("modal").open');
    const actual = await ev(
      '[...document.querySelectorAll(".calculation code")].map(t=>Number(t.textContent))',
    );
    console.log("Model calculation", actual);
    assert.equal(actual[0], 0.125);
    assert.equal(actual[4], -0.1064453125);
    assert.equal(actual[0] * actual[1], actual[2]);
    await click("#close");
    await click("#edgeUndo");
    await wait("!controller&&!last?.baseline&&last.edits.length===0");
    await ready();
    assert.equal(
      +(await $("#directWeight").inputValue()),
      -0.0002994537353515625,
    );
    await click("#auto");
    await click("#edgeRedo");
    await ready();
    assert.equal(+(await $("#directWeight").inputValue()), 0.125);
    await click("#resetWeight");
    await ready();
    assert.equal(
      +(await $("#directWeight").inputValue()),
      -0.0002994537353515625,
    );
    await click("#fanValues");
    await ready();
    await page.mouse.click(
      ...(await pos(
        "(()=>{let [x,y,w,h]=fanScene.labels[0].box;return[x+w/2,y+h/2]})()",
      )),
    );
    await ready();
    assert.equal(await ev("key"), "layers.14.mlp.gate_proj.weight");
    assert.equal(await ev("selection[0]"), 24);
    const old = await ev("edits.length");
    await $("#scrubWeight").press("ArrowRight");
    await ready();
    assert.equal(await ev("edits.length"), old + 1);
    const checked = await ev(
      'Number($("directWeight").value)===fanView.values[key].edited[fanView.c]',
    );
    assert.ok(checked);
    await click("#zeroWeight");
    await ready();
    assert.equal(+(await $("#directWeight").inputValue()), 0);
    await click("#fanAll");
    await ready();
    await page.mouse.click(...(await pos("fanScene.up")));
    await ready();
    assert.equal(await ev("key"), "layers.14.mlp.up_proj.weight");
    await type("#neuronID", 1391);
    await type("#channelID", 12);
    await ready();
    assert.equal(+(await $("#directWeight").inputValue()), -0.0263671875);
    await $("#fanTensor").selectOption(
      "layers.14.linear_attn.in_proj_qkv.weight",
    );
    await ready();
    assert.equal(await ev("fanObjects.filter(x=>x.neuron!=null).length"), 6144);
    await type("#neuronID", 6143);
    await ready();
    await click("#zeroWeight");
    await ready();
    assert.deepEqual(await ev("edits.at(-1).bounds"), [6143, 6143, 12, 12]);
    await click("#backLayers");
    await wait("!fanView&&!!graph&&!frame");
    await ev("seek(28)");
    await wait("graph?.position===28&&links.length>100");
    const point = await pos(
      'along(links.filter(l=>l.id.startsWith("mlp")).at(-1).pts,.41)',
    );
    await page.mouse.move(...point);
    await wait('hot?.id?.startsWith("mlp")');
    const ij = await ev(
      '(()=>{const [r,c]=hot.id.slice(3).split("-").map(Number);return [graph.neurons.ids[r],graph.inputs.ids[c]]})()',
    );
    await page.mouse.click(...point);
    await wait("!!pinned&&!$('quickValue').disabled");
    assert.deepEqual(await ev("[pinned.r,pinned.c]"), ij);
    assert.equal(await ev("pinned.key"), "layers.14.mlp.gate_proj.weight");
    await click("#quickExpand");
    await ready();
    assert.deepEqual(await ev("[fanView.n,fanView.c]"), ij);
    await click("#mx");
    await wait("view&&!!tex");
    await click("#space");
    await wait("!view&&!fanView&&!!graph&&!frame");
    await page.mouse.dblclick(...(await pos("targets[14].center")));
    await ready();
    await page.keyboard.press("Escape");
    assert.ok(await ev("!fanView&&!view"));
    console.log(
      "Passed in-place graph editing, slider, reset, gate/up/down and attention paths, zoom, undo and matrix compatibility.",
    );
    await click("#newChat");
    await checkEmpty();
    await page.reload();
    await wait("initialized && !!sample && pinned?.value != null");
    await click("#examples");
    await page
      .getByRole("button", { name: /Explain how attention works/ })
      .click();
    await wait("valid");
    await click("#run");
    await wait("last&&!controller&&graph");
    await type("#quickValue", 0.125);
    await wait("last?.baseline&&!controller&&graph&&last.edits.length===1");
    assert.equal(await ev("firstChange(last)"), -1);
    assert.equal(await ev("last.edits[0].value"), 0.125);
    await click("#quickUndo");
    await wait("!controller&&!last.baseline&&!edits.length&&!!graph");
    await click("[data-panel=compare]");
    await click("#tryEdit");
    await wait("!controller&&last?.baseline&&graph?.position===26");
    assert.equal(await ev("firstChange(last)"), 3);
    assert.equal(await ev("graph.edges.down.flat().every(v=>v===0)"), true);
    assert.deepEqual(await $("#measure td").allTextContents(), [
      "Attention",
      "0.02271",
      "0.02271",
      "MLP",
      "0.04308",
      "0.00000",
      "Output",
      "0.09617",
      "0.08485",
    ]);
    await click("#original");
    await wait("traceJob===last.baseline&&graph?.position===26");
    assert.ok(await ev("graph.edges.down.flat().some(v=>v!==0)"));
    await click("#edited");
    await wait("traceJob===last&&graph?.position===26");
    await click("#nextT");
    await wait("indexT===27&&graph?.position===27");
    await click("#changeAt");
    await wait("indexT===26&&graph?.position===26");
    await click("[data-panel=inspect]");
    await click("#connections");
    await wait('$("modal").open');
    await click("#close");
    console.log(
      "Verified live reruns, zero projection, per-run connections, first change and layer RMS.",
    );
    await click("#newChat");
    await checkEmpty();
    const beforeReload = generations;
    await page.goto("http://127.0.0.1:8974/#neurons");
    await page.reload();
    await ready();
    await checkEmpty();
    assert.equal(generations, beforeReload);
    assert.deepEqual(await ev("selection"), [12, 12, 24, 24]);
    assert.equal(
      +(await $("#directWeight").inputValue()),
      -0.0002994537353515625,
    );

    await page.mouse.move(
      ...(await pos(
        "(()=>{let [x,y,w,h]=fanScene.labels[0].box;return[x+w/2,y+h/2]})()",
      )),
    );
    await wait('!!hot?.wire&&!$("graphTip").hidden');
    assert.ok(await ev('$("graphTip").textContent.includes("Weight "+hot.v)'));
    // The camera ignores wheel momentum for 250 ms after entering a view.
    await wait("performance.now() - fanView.entered >= 250");
    await page.mouse.wheel(0, -90);
    await wait("fanView.detail&&!frame");
    await wait("performance.now() - fanView.entered >= 250");
    await page.mouse.move(...(await pos("[W/2,H/2]")));
    await page.mouse.wheel(0, 90);
    await wait("!fanView.detail");
    console.log("Direct link, exact hover and zoom back out passed.");
    await $("#prompt").fill(
      "What is the capital of Japan? Answer in one word.",
    );
    await click("#run");
    await wait("!!last&&!controller");
    assert.match(await $("#answer").innerText(), /Tokyo/);
    assert.equal(generations, beforeReload + 1);
    console.log(
      "Blank startup, explicit send, new chat and neuron link passed.",
    );
    assert.deepEqual(errors, []);
  } finally {
    await browser.close();
  }
})().catch((e) => {
  console.error(e);
  process.exitCode = 1;
});
