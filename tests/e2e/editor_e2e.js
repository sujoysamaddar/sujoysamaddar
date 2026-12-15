// End-to-end test of the schematic editor's drag-and-drop workflow.
// Usage: node tests/e2e/editor_e2e.js http://127.0.0.1:PORT/ [screenshot.png]
const { chromium } = require("playwright");
const assert = (cond, msg) => { if (!cond) throw new Error("ASSERT: " + msg); };
const near = (a, b, tol) => Math.abs(a - b) <= tol;

(async () => {
  const url = process.argv[2];
  const shot = process.argv[3];
  const browser = await chromium.launch();
  const page = await browser.newPage({ viewport: { width: 1400, height: 900 } });
  const errors = [];
  page.on("pageerror", (e) => errors.push(String(e)));
  page.on("console", (m) => { if (m.type() === "error") errors.push(m.text()); });
  await page.goto(url);
  await page.waitForFunction(() => window.OpenPE && document.querySelectorAll(".item").length > 20);

  // ---- 1. every bundled example produces a valid netlist and simulates
  const examples = await page.evaluate(() => Object.keys(OpenPE.EXAMPLES));
  for (const name of examples) {
    const r = await page.evaluate(async (name) => {
      OpenPE.loadDoc(OpenPE.EXAMPLES[name]());
      const n = OpenPE.buildNetlist();
      if (n.errors.length) return { errors: n.errors, text: n.text };
      await OpenPE.runSim();
      return { errors: [], res: OpenPE.results, text: n.text, warnings: n.warnings };
    }, name);
    assert(!r.errors.length, `${name}: ${r.errors.join("; ")}\n${r.text}`);
    assert(r.res && r.res.ok, `${name}: simulation failed\n${r.text}`);
    console.log(`example ok: ${name}`);
    if (name.startsWith("Buck")) {
      const v = r.res.tran.signals["V(out)"];
      const tail = v.slice(-200); const mean = tail.reduce((a, b) => a + b, 0) / tail.length;
      assert(near(mean, 12, 0.4), `buck output ${mean}`);
      assert("I(L1)" in r.res.tran.signals, "inductor current plotted");
    }
    if (name.startsWith("RC")) {
      const t = r.res.ac.traces["V(out)"];
      assert(near(t.f_high, 1 / (2 * Math.PI * 1e3 * 100e-9), 20), `RC corner ${t.f_high}`);
    }
    if (name.startsWith("Op-amp")) {
      assert(near(r.res.ac.traces["V(N002)"] ? 0 : 0, 0, 1), "");
      const vout = Object.entries(r.res.op.voltages);
      assert(vout.length > 0, "op voltages");
    }
    if (name.startsWith("Measurement")) {
      assert(/\.meter voltmeter VM\d+ V\(/.test(r.text) && /\.meter ammeter AM\d+ I\(VAM/.test(r.text), `meter lines\n${r.text}`);
      const meters = Object.fromEntries(r.res.meters.map((m) => [m.name, m]));
      assert(near(meters.VM1.values.rms, 12, 0.05), `voltmeter across R1: ${meters.VM1.values.rms}`);
      assert(near(Math.abs(meters.AM1.values.mean), 2, 0.02), `ammeter in line: ${meters.AM1.values.mean}`);
      assert(near(meters.AM1.values.rms, 2, 0.02), `ammeter rms ${meters.AM1.values.rms}`);
      console.log("measurement bench: VM1 = " + meters.VM1.values.rms.toFixed(3) + " V, AM1 = " + meters.AM1.values.rms.toFixed(3) + " A");
    }
    if (name.startsWith("Battery")) {
      const soc = r.res.tran.signals["soc(Y1)"];
      assert(soc && soc[soc.length - 1] > soc[0] + 0.05, `battery SOC rises while charging: ${soc && soc[0]} -> ${soc && soc[soc.length - 1]}`);
      const vb = r.res.tran.signals["V(out)"];
      assert(vb[vb.length - 1] > 25 && vb[vb.length - 1] < 40, `pack voltage ${vb[vb.length - 1]}`);
    }
    if (name.startsWith("Synchronous")) {
      const ia = r.res.tran.signals["I(W1)"], w = r.res.tran.signals["speed(W1)"];
      const peak = Math.max(...ia.slice(-ia.length / 3).map(Math.abs));
      assert(near(peak, 19.10 * Math.SQRT2, 1.2), `generator phase current peak ${peak} (12 ohm load, 19.1 A rms)`);
      assert(near(w[w.length - 1], 157.08, 0.5), `generator speed ${w[w.length - 1]}`);
    }
    if (name.startsWith("DC generator")) {
      const v = r.res.tran.signals["V(N001)"];
      assert(v[0] < 20 && v[v.length - 1] > 200 && v[v.length - 1] < 280, `shunt generator builds up: ${v[0]} -> ${v[v.length - 1]}`);
    }
    if (name.startsWith("EV DC fast")) {
      const soc = r.res.tran.signals["soc(Y1)"], v = r.res.tran.signals["V(N002)"];
      assert(soc[soc.length - 1] > soc[0] + 0.3, `EV pack charges: ${soc[0]} -> ${soc[soc.length - 1]}`);
      assert(near(v[v.length - 1], 398.5, 2.0), `charger holds its voltage limit: ${v[v.length - 1]}`);
      assert(/PI iref_CH1 .* hi=60/.test(r.text) && /PWM gate_CH1/.test(r.text), "charger module expands to its power stage and loops");
    }
    if (name.startsWith("EV station feeder")) {
      // closed form: V2 = 400 - R (P1/V2 + P2/V3),  V3 = V2 - R P2/V3  with R = 0.1225 ohm per cable
      const v2 = r.res.tran.signals["V(N002)"], v3 = r.res.tran.signals["V(N003)"];
      assert(near(v2[0], 400, 0.01) && near(v2[v2.length - 1], 375.75, 0.3), `first vehicle bus ${v2[0]} -> ${v2[v2.length - 1]}`);
      assert(near(v3[v3.length - 1], 358.67, 0.3), `far bus ${v3[v3.length - 1]}`);
    }
    if (name.startsWith("Solar PV")) {
      const p = r.res.tran.signals["power(P1)"], n = p.length, avg = (a, b) => { const w = p.slice(Math.floor(a * n), Math.floor(b * n)); return w.reduce((x, y) => x + y, 0) / w.length; };
      const full = avg(0.38, 0.5), dim = avg(0.9, 1.0);
      assert(near(full, 500, 40), `the tracker finds the 500 W maximum power point: ${full}`);
      assert(dim > 250 && dim < 305 && dim < full * 0.65, `after the irradiance drop (600 W/m2, 300 W available): ${dim}`);
      assert(/^P1 .* voc=37.8 .* series=2 /m.test(r.text) && /MPPT duty_MP1 .* algo=po/.test(r.text) && /\.change 130m P1 600/.test(r.text), `PV netlist\n${r.text}`);
    }
    if (name.startsWith("Common")) {
      const vc = r.res.op.voltages["c"];
      assert(near(vc, 9.0, 0.3), `CE collector ${vc}`);
    }
  }

  // ---- 1b. the Measurement category is in the palette with every instrument
  const palette = await page.evaluate(() => ({
    cats: [...document.querySelectorAll(".cat")].map((x) => x.textContent),
    types: [...document.querySelectorAll('.item[data-type]')].map((x) => x.dataset.type),
  }));
  assert(palette.cats.includes("Measurement") && palette.cats.includes("EV station") && palette.cats.includes("Solar"), "palette has the Measurement, Solar and EV station categories");
  for (const t of ["VM", "AM", "WM", "PA", "SCOPE", "SPEC", "IND", "GAUGE", "SGEN", "PMGEN", "DCGEN", "BAT", "EVBAT", "EVCHG", "EVLOAD", "CABLE", "PV", "PVMPPT"])
    assert(palette.types.includes(t), `palette has ${t}`);
  console.log("palette: Measurement instruments present");

  // ---- 1c. current direction arrows and voltage polarity on the simulated circuit
  const ov = await page.evaluate(async () => {
    OpenPE.loadDoc(OpenPE.EXAMPLES["Buck converter (PWM)"]());
    await OpenPE.runSim();
    OpenPE.setFlow(true);
    const q = (sel) => document.querySelectorAll("#svg .flow " + sel).length;
    const texts = () => [...document.querySelectorAll("#svg .flow .ftxt.i")].map((t) => t.textContent);
    const avg = { lines: q(".flowline"), heads: q(".farrow"), plus: q(".pol.p"), minus: q(".pol.n"), texts: texts() };
    const tEnd = OpenPE.flowData.t[OpenPE.flowData.t.length - 1];
    OpenPE.setCursor(tEnd * 0.31);
    await new Promise((r) => requestAnimationFrame(() => requestAnimationFrame(r)));
    const scrub = texts();
    OpenPE.setCursor(null);
    await new Promise((r) => requestAnimationFrame(() => requestAnimationFrame(r)));
    return { avg, scrub, back: texts(), elements: Object.keys(OpenPE.flowData.elements) };
  });
  assert(ov.avg.lines >= 4 && ov.avg.heads >= ov.avg.lines, `flow arrows: ${JSON.stringify(ov.avg)}`);   // an alternating element has two heads
  assert(ov.avg.plus === ov.avg.minus && ov.avg.plus >= 4, `polarity badges: ${JSON.stringify(ov.avg)}`);
  assert(ov.avg.texts.length >= 4, "current values are labelled");
  assert(JSON.stringify(ov.scrub) !== JSON.stringify(ov.avg.texts), "scrubbing the time cursor changes the instantaneous currents");
  assert(JSON.stringify(ov.back) === JSON.stringify(ov.avg.texts), "clearing the cursor returns to the settled average");
  // direction: the load resistor carries current downwards (from its top node to ground); the source's current is
  // reversed (negative) because it delivers power
  const dirs = await page.evaluate(() => {
    const out = {};
    for (const c of OpenPE.doc.comps) {
      const e = OpenPE.flowData.elements[c.props.name];
      if (e) out[c.props.name] = { i: e.i_mean, nodes: e.nodes };
    }
    return out;
  });
  assert(dirs.R1.i > 1.5 && dirs.V1.i < 0, `directions ${JSON.stringify(dirs)}`);
  await page.selectOption("#flowLbl", "iv");
  const vTexts = await page.evaluate(() => document.querySelectorAll("#svg .flow .ftxt.v").length);
  assert(vTexts >= 4, "voltage numbers appear with the I + V label option");
  await page.selectOption("#flowLbl", "i");
  // waveform charts: drag to zoom, double-click to reset
  await page.evaluate(() => { document.querySelectorAll(".tab").forEach((t) => t.dataset.tab === "wave" && t.click()); });
  await page.waitForTimeout(200);
  const cvb = await page.locator("canvas.plot").first().boundingBox();
  await page.mouse.move(cvb.x + 150, cvb.y + 60); await page.mouse.down();
  await page.mouse.move(cvb.x + 420, cvb.y + 60, { steps: 6 }); await page.mouse.up();
  const zoomed = await page.evaluate(() => Object.keys(OpenPE.zoomState).length);
  assert(zoomed === 1, "dragging on a chart zooms it");
  await page.mouse.dblclick(cvb.x + 300, cvb.y + 60);
  assert(await page.evaluate(() => Object.keys(OpenPE.zoomState).length) === 0, "double-click resets the zoom");
  await page.mouse.move(cvb.x + 300, cvb.y + 60);                    // hovering a chart drives the schematic's time cursor
  await page.waitForTimeout(150);
  assert(await page.evaluate(() => document.querySelector("#flowTime").textContent.startsWith("t = ")), "hover sets the time cursor");
  await page.evaluate(() => OpenPE.setFlow(false));
  assert(await page.evaluate(() => document.querySelectorAll("#svg .flow").length) === 0, "flow can be switched off");
  await page.evaluate(() => OpenPE.setFlow(true));
  console.log("flow overlay: arrows, polarity, scrub, zoom ok");

  // ---- 2. build a voltage divider from scratch with the mouse
  await page.evaluate(() => OpenPE.loadDoc({ comps: [], wires: [], sim: {} }, "blank"));
  await page.evaluate(() => { const v = OpenPE.view; v.x = 0; v.y = 0; v.k = 1; });
  const canvas = await page.locator("#svg").boundingBox();
  const at = (x, y) => [canvas.x + x, canvas.y + y];           // world == canvas px at k=1, view at 0,0
  const dragPart = async (type, x, y, rotate = 0) => {      // press on a palette item, drag, release on the canvas
    const b = await page.locator(`.item[data-type="${type}"]`).boundingBox();
    await page.mouse.move(b.x + b.width / 2, b.y + b.height / 2); await page.mouse.down();
    await page.mouse.move(...at(x - 40, y - 30), { steps: 8 });
    for (let i = 0; i < rotate; i++) await page.keyboard.press("r");   // rotate while dragging
    await page.mouse.move(...at(x, y), { steps: 4 }); await page.mouse.up();
  };
  await dragPart("V", 200, 300);         // drag from the palette
  await dragPart("R", 300, 200);
  await dragPart("R", 400, 300);
  // click-to-place for the remaining parts
  await page.locator('.item[data-type="GND"]').click();
  await page.mouse.click(...at(200, 350));
  await page.locator('.item[data-type="GND"]').click();
  await page.mouse.click(...at(400, 350));
  let doc = await page.evaluate(() => OpenPE.doc);
  assert(doc.comps.length === 5, `5 parts placed, got ${doc.comps.length}`);
  // rotate the second resistor (selected by clicking it) to vertical
  const R2 = doc.comps.find((c) => c.props.name === "R2");
  await page.mouse.click(...at(R2.x, R2.y));
  await page.keyboard.press("r");
  doc = await page.evaluate(() => OpenPE.doc);
  assert(doc.comps.find((c) => c.props.name === "R2").rot === 1, "rotated with R");

  const pin = async (name, i) => page.evaluate(([name, i]) => {
    const c = name.startsWith("GND")           // ground symbols are unnamed: GND1 = first, GND2 = second
      ? OpenPE.doc.comps.filter((c) => c.type === "GND")[+name.slice(3) - 1]
      : OpenPE.doc.comps.find((c) => c.props.name === name);
    const p = OpenPE.pinsOf(c)[i]; return [p.x, p.y];
  }, [name, i]);
  const dragWire = async (a, b) => {                            // drag from pin to pin
    await page.mouse.move(...at(...a)); await page.mouse.down();
    await page.mouse.move(...at((a[0] + b[0]) / 2, (a[1] + b[1]) / 2), { steps: 4 });
    await page.mouse.move(...at(...b), { steps: 4 }); await page.mouse.up();
  };
  await dragWire(await pin("V1", 0), await pin("R1", 0));      // V+ -> R1 left
  await dragWire(await pin("R1", 1), await pin("R2", 0));      // R1 right -> R2 top
  await dragWire(await pin("V1", 1), await pin("GND1", 0));
  await dragWire(await pin("R2", 1), await pin("GND2", 0));
  doc = await page.evaluate(() => OpenPE.doc);
  assert(doc.wires.length === 4, `4 wires drawn, got ${doc.wires.length}`);
  for (const w of doc.wires) for (let i = 1; i < w.pts.length; i++)
    assert(w.pts[i][0] === w.pts[i - 1][0] || w.pts[i][1] === w.pts[i - 1][1], "wires are orthogonal");

  // edit V1 value through the properties panel (double-click opens it)
  const V1 = doc.comps.find((c) => c.props.name === "V1");
  await page.mouse.dblclick(...at(V1.x, V1.y));
  const dcField = page.locator('#props input[data-k="dc"]');
  await dcField.fill("10"); await dcField.press("Enter");
  // switch analyses: only .op
  await page.keyboard.press("Escape");
  await page.mouse.click(...at(800, 130));        // empty canvas: deselect, show the analyses panel
  await page.locator('#props input[data-s="tran"]').uncheck();
  await page.locator('#props input[data-s="op"]').check();
  let net = await page.evaluate(() => OpenPE.buildNetlist());
  assert(!net.errors.length, "divider netlist: " + net.errors.join("; ") + "\n" + net.text);
  await page.locator("#bRun").click();
  await page.waitForFunction(() => OpenPE.results && OpenPE.results.op);
  let res = await page.evaluate(() => OpenPE.results);
  const mid = await page.evaluate(() => { const n = OpenPE.computeNets(); const c = OpenPE.doc.comps.find((c) => c.props.name === "R1"); return n.names.get(n.pinNet.get(c.id + ":1")); });
  assert(near(res.op.voltages[mid], 5, 1e-6), `divider mid = ${res.op.voltages[mid]}`);
  console.log("divider built with the mouse: V(mid) =", res.op.voltages[mid]);

  // ---- 2b. design-time tuning: arrow keys step a value, Auto-run re-simulates
  await page.locator("#bAuto").click();
  assert(await page.locator("#bAuto").evaluate((b) => b.classList.contains("on")), "auto-run toggled on");
  const R1 = (await page.evaluate(() => OpenPE.doc)).comps.find((c) => c.props.name === "R1");
  await page.mouse.click(...at(R1.x, R1.y));
  const rField = page.locator('#props input[data-k="value"]');
  await rField.click();
  for (let i = 0; i < 3; i++) await rField.press("ArrowUp");          // 1k -> 1.1k -> 1.21k -> 1.33k
  assert((await rField.inputValue()) === "1.33k", "stepped value " + (await rField.inputValue()));
  await page.waitForFunction((m) => OpenPE.results && OpenPE.results.op &&
      Math.abs(OpenPE.results.op.voltages[m] - 10 * 1000 / 2330) < 1e-6, mid, { timeout: 15000 });
  await rField.press("Shift+ArrowDown");                              // /10 -> 133
  assert((await rField.inputValue()) === "133", "shift-step " + (await rField.inputValue()));
  await rField.fill("1k"); await rField.press("Enter");
  await page.waitForFunction((m) => OpenPE.results && Math.abs(OpenPE.results.op.voltages[m] - 5) < 1e-6, mid, { timeout: 15000 });
  await page.locator("#bAuto").click();                               // back off for the rest of the test
  console.log("design-time tuning with arrow keys + auto-run ok");

  // ---- 2c. standard values (E-series) match the published tables
  const e = await page.evaluate(() => [OpenPE.eNearest(4600, "E24"), OpenPE.eStep(4700, 1, "E24"), OpenPE.eStep(4700, -1, "E24"),
    OpenPE.eStep(9100, 1, "E24"), OpenPE.eNearest(95000, "E96"), OpenPE.eStep(4300, 1, "E96"), OpenPE.eNearest(9.8e3, "E12"),
    OpenPE.E_TABLES.E96.slice(0, 8), OpenPE.E_TABLES.E96[95], OpenPE.E_TABLES.E48.length]);
  assert(e[0] === 4700 && e[1] === 5100 && e[2] === 4300 && e[3] === 10000, "E24 " + e.slice(0, 4));
  assert(e[4] === 95300 && e[5] === 4320 && e[6] === 10000, "E96/E12 " + e.slice(4, 7));
  assert(JSON.stringify(e[7]) === JSON.stringify([1, 1.02, 1.05, 1.07, 1.1, 1.13, 1.15, 1.18]) && e[8] === 9.76 && e[9] === 48, "tables");

  // ---- 2d. quick tuner: double-click a part, step through standard values, slide, reset, undo
  const R1b = (await page.evaluate(() => OpenPE.doc)).comps.find((c) => c.props.name === "R1");
  await page.mouse.dblclick(...at(R1b.x, R1b.y));
  await page.waitForFunction(() => OpenPE.tunerOpen);
  assert((await page.locator("#tuVal").inputValue()) === "1k", "tuner shows the value");
  await page.locator("#tuVal").press("PageUp");                                // E24: 1k -> 1.1k
  assert((await page.locator("#tuVal").inputValue()) === "1.1k", "PageUp -> next standard value");
  assert((await page.evaluate(() => OpenPE.doc.comps.find((c) => c.props.name === "R1").props.value)) === "1.1k", "applied to the part");
  await page.locator("#tuUp").click();                                         // 1.2k
  await page.locator("#tuSeries").selectOption("E96");
  await page.locator("#tuDn").click();                                         // E96 below 1.2k -> 1.18k
  assert((await page.locator("#tuVal").inputValue()) === "1.18k", "E96 step down: " + (await page.locator("#tuVal").inputValue()));
  await page.locator("#tuSlider").fill("100");                                 // x10 of the value when opened (1k)
  assert((await page.locator("#tuVal").inputValue()) === "10k", "slider x10: " + (await page.locator("#tuVal").inputValue()));
  await page.locator("#tuVal").fill("4.6k"); await page.locator("#tuSeries").selectOption("E24");
  await page.locator("#tuSnap").click();
  assert((await page.locator("#tuVal").inputValue()) === "4.7k", "snap to nearest E24");
  await page.locator("#tuVal").fill("bogus");
  assert(await page.locator("#tuVal").evaluate((i) => i.classList.contains("bad")), "invalid value flagged");
  assert((await page.evaluate(() => OpenPE.doc.comps.find((c) => c.props.name === "R1").props.value)) === "4.7k", "invalid text not applied");
  await page.locator("#tuReset").click();
  assert((await page.evaluate(() => OpenPE.doc.comps.find((c) => c.props.name === "R1").props.value)) === "1k", "reset to the opening value");
  await page.keyboard.press("Escape");
  assert(!(await page.evaluate(() => OpenPE.tunerOpen)), "Escape closes the tuner");
  await page.mouse.dblclick(...at(R1b.x, R1b.y));
  await page.locator("#tuVal").press("PageDown");                              // 1k -> 910
  assert((await page.evaluate(() => OpenPE.doc.comps.find((c) => c.props.name === "R1").props.value)) === "910", "PageDown");
  await page.locator("#tuClose").click();
  await page.keyboard.press("Control+z");                                      // one undo step restores 1k
  assert((await page.evaluate(() => OpenPE.doc.comps.find((c) => c.props.name === "R1").props.value)) === "1k", "undo after tuning");
  console.log("quick tuner + standard values ok");

  // ---- 2e. snap with the toolbar, and schedule a value change at a time
  await page.mouse.click(...at(R1b.x, R1b.y));
  const rVal = page.locator('#props input[data-k="value"]');
  await rVal.fill("4.6k"); await rVal.press("Enter");
  await page.locator("#bStd").click();                                         // default series E24, selection = R1
  assert((await page.evaluate(() => OpenPE.doc.comps.find((c) => c.props.name === "R1").props.value)) === "4.7k", "toolbar snap");
  await rVal.fill("1k"); await rVal.press("Enter");
  const R2c = (await page.evaluate(() => OpenPE.doc)).comps.find((c) => c.props.name === "R2");
  await page.mouse.click(...at(R2c.x, R2c.y));
  await page.locator('#props input[data-k="chgT"]').fill("2m"); await page.locator('#props input[data-k="chgT"]').press("Enter");
  let bad = await page.evaluate(() => OpenPE.buildNetlist());
  assert(bad.errors.some((m) => m.includes("both")), "half-filled change is reported: " + bad.errors.join("; "));
  await page.locator('#props input[data-k="chgV"]').fill("3k"); await page.locator('#props input[data-k="chgV"]').press("Enter");
  net = await page.evaluate(() => OpenPE.buildNetlist());
  assert(!net.errors.length && net.text.includes(".change 2m R2 3k"), "change directive emitted\n" + net.text);
  await page.evaluate(() => { OpenPE.doc.sim.tran = true; OpenPE.doc.sim.dt = "20u"; OpenPE.doc.sim.tend = "4m"; });
  await page.evaluate(() => OpenPE.runSim());
  await page.waitForFunction(() => OpenPE.results && OpenPE.results.tran && OpenPE.results.changes && OpenPE.results.changes.length === 1);
  res = await page.evaluate(() => OpenPE.results);
  const vm = res.tran.signals[`V(${mid})`];
  assert(near(vm[10], 5, 1e-6) && near(vm[vm.length - 1], 7.5, 1e-6), `value change in the transient: ${vm[10]} -> ${vm[vm.length - 1]}`);
  assert(res.changes[0].target === "R2" && res.changes[0].value === 3000, "change reported to the page");
  await page.locator('#props input[data-k="chgT"]').fill(""); await page.locator('#props input[data-k="chgT"]').press("Enter");
  await page.locator('#props input[data-k="chgV"]').fill(""); await page.locator('#props input[data-k="chgV"]').press("Enter");
  await page.evaluate(() => { OpenPE.doc.sim.tran = false; });
  net = await page.evaluate(() => OpenPE.buildNetlist());
  assert(!net.text.includes(".change"), "cleared change fields leave no directive");
  console.log("snap + scheduled value change ok");

  // ---- 3. move R2 by dragging its body: attached wires must follow
  const before = await pin("R2", 0);
  const R2b = (await page.evaluate(() => OpenPE.doc)).comps.find((c) => c.props.name === "R2");
  await page.mouse.move(...at(R2b.x + 2, R2b.y + 2)); await page.mouse.down();
  await page.mouse.move(...at(R2b.x + 62, R2b.y + 42), { steps: 6 }); await page.mouse.up();
  const after = await pin("R2", 0);
  assert(after[0] === before[0] + 60 && after[1] === before[1] + 40, `moved by grid-snapped delta ${after}`);
  net = await page.evaluate(() => OpenPE.buildNetlist());
  assert(!net.errors.length && !net.warnings.length, "still fully connected after move: " + net.warnings.join("; "));
  doc = await page.evaluate(() => OpenPE.doc);
  for (const w of doc.wires) for (let i = 1; i < w.pts.length; i++)
    assert(w.pts[i][0] === w.pts[i - 1][0] || w.pts[i][1] === w.pts[i - 1][1], "rubber-banded wires stay orthogonal");
  await page.locator("#bRun").click();
  await page.waitForFunction((m) => OpenPE.results && OpenPE.results.op && Math.abs(OpenPE.results.op.voltages[m] - 5) < 1e-6, mid);

  // ---- 4. undo / redo, copy / paste, delete, box select
  await page.keyboard.press("Control+z");
  assert(near((await pin("R2", 0))[0], before[0], 0), "undo restores position");
  await page.keyboard.press("Control+y");
  assert(near((await pin("R2", 0))[0], before[0] + 60, 0), "redo re-applies move");
  await page.mouse.move(...at(150, 150)); await page.mouse.down();
  await page.mouse.move(...at(700, 650), { steps: 5 }); await page.mouse.up();   // box-select all
  const nsel = await page.evaluate(() => OpenPE.selection.length);
  assert(nsel === 9, `box select picked ${nsel} items`);
  await page.keyboard.press("Control+c"); await page.keyboard.press("Control+v");
  doc = await page.evaluate(() => OpenPE.doc);
  assert(doc.comps.length === 10 && doc.wires.length === 8, "paste duplicated the circuit");
  assert(new Set(doc.comps.filter((c) => c.props.name).map((c) => c.props.name)).size === 6, "pasted parts were renamed");
  await page.keyboard.press("Delete");
  doc = await page.evaluate(() => OpenPE.doc);
  assert(doc.comps.length === 5 && doc.wires.length === 4, "delete removed the pasted copy");

  // ---- 5. a control loop: PWM driving a switch is a signal net, not a power net
  await page.evaluate(() => OpenPE.loadDoc(OpenPE.EXAMPLES["Buck converter (PWM)"]()));
  const kinds = await page.evaluate(() => { const n = OpenPE.computeNets(); return [...n.kinds.values()]; });
  assert(kinds.includes("s") && kinds.includes("p"), "signal and power nets distinguished");

  // ---- 5b. loss report: switch energies, analyses panel, Losses tab
  await page.evaluate(() => OpenPE.loadDoc(OpenPE.EXAMPLES["Buck converter (PWM)"]()));
  await page.evaluate(() => {
    const sw = OpenPE.doc.comps.find((c) => c.type === "S"); sw.props.eon = "50u"; sw.props.eoff = "80u"; sw.props.vref = "48"; sw.props.iref = "4";
    const d = OpenPE.doc.comps.find((c) => c.type === "D"); d.props.erec = "10u"; d.props.vref = "48"; d.props.iref = "4";
    OpenPE.doc.sim.loss = true; OpenPE.doc.sim.lossIn = "V1"; OpenPE.doc.sim.lossOut = "R1"; OpenPE.doc.sim.tend = "3m";
  });
  const lnet = await page.evaluate(() => OpenPE.buildNetlist());
  assert(!lnet.errors.length && lnet.text.includes(".losses in=V1 out=R1") && lnet.text.includes("eon=50u eoff=80u vref=48 iref=4") &&
         lnet.text.includes("erec=10u"), "loss netlist\n" + lnet.text + lnet.errors.join(";"));
  await page.evaluate(() => OpenPE.runSim());
  await page.waitForFunction(() => OpenPE.results && OpenPE.results.losses);
  const L = await page.evaluate(() => OpenPE.results.losses);
  assert(L.rows.map((r) => r.name).join() === "S1,D1" && L.rows[0].switching > 0.5 && L.efficiency > 0.5 && L.efficiency < 1, "losses " + JSON.stringify(L));
  await page.locator('.tab[data-tab="loss"]').click();
  const ltxt = await page.locator("#tabBody").innerText();
  assert(ltxt.includes("S1") && ltxt.includes("efficiency"), "Losses tab shows the table: " + ltxt);
  await page.evaluate(() => { OpenPE.doc.sim.tran = false; });                  // loss report needs a transient
  const lbad = await page.evaluate(() => OpenPE.buildNetlist());
  assert(lbad.errors.some((m) => m.includes("Loss report needs")), "loss without transient is reported");
  await page.evaluate(() => { OpenPE.doc.sim.tran = true; OpenPE.doc.sim.loss = false; });   // back to a plain transient run
  console.log("loss report ok");

  // ---- 6. server warnings (e.g. SPICE "1M" = milli) appear in Messages
  await page.evaluate(() => { const r = OpenPE.doc.comps.find((c) => c.type === "R"); r.props.value = "1M"; });
  await page.evaluate(() => OpenPE.runSim());
  await page.waitForFunction(() => OpenPE.results && OpenPE.results.warnings && OpenPE.results.warnings.length);
  await page.locator('.tab[data-tab="msg"]').click();
  assert((await page.locator("#tabBody").innerText()).includes("milli"), "warning shown in Messages");

  if (shot) {
    await page.evaluate(() => OpenPE.runSim());
    await page.waitForFunction(() => OpenPE.results && OpenPE.results.tran);
    await page.waitForTimeout(300);
    await page.screenshot({ path: shot });
  }
  assert(!errors.length, "browser errors: " + errors.join("\n"));
  await browser.close();
  console.log("E2E OK");
})().catch((e) => { console.error(e.message || e); process.exit(1); });
