// Exercise the production dashboard's connection lifecycle without a camera.
const assert = require("node:assert/strict");
const { readFileSync } = require("node:fs");
const { join } = require("node:path");
const { test } = require("node:test");
const { runInNewContext } = require("node:vm");

test("heartbeat preserves live predictions, disables offline controls and supports retry", async () => {
  const noop = () => {};
  const element = () => ({
    append: noop, prepend: noop, replaceChildren: noop, setAttribute: noop,
    classList: {toggle:noop, remove:noop}, style:{setProperty:noop},
    parentElement: {classList:{toggle:noop}},
  });
  const nodes = new Map();
  function get(id) {
    if (!nodes.has(id)) nodes.set(id, element());
    return nodes.get(id);
  }
  get("analytics").hidden = true;
  let heartbeat, connected = true, stopped = false;
  const context = {
    document: {
      body:element(), getElementById:get, createElement:element, createElementNS:element,
      querySelectorAll:() => [], addEventListener:noop,
    },
    window:{addEventListener:noop},
    AbortController, clearTimeout, setTimeout, clearInterval,
    setInterval:callback => { heartbeat = callback; },
    fetch:async () => {
      if (!connected) throw new TypeError("Failed to fetch");
      return {ok:true, json:async () => ({
        status:"online", model_loaded:true, image_size:224, clip_length:16, labels:["Normal"],
      })};
    },
    stream:{getTracks:() => [{stop:() => { stopped = true; }}]},
  };
  const source = readFileSync(join(__dirname, "../aura/web/static/main.js"), "utf8");
  runInNewContext(source, context);
  const tick = () => new Promise(resolve => setImmediate(resolve));
  await tick();
  assert.equal(get("system-status-text").textContent, "Model ready");
  runInNewContext("camera = {stream};", context);
  get("prediction").textContent = "Normal";
  heartbeat();
  await tick();
  assert.equal(get("prediction").textContent, "Normal");
  assert.equal(stopped, false);
  connected = false;
  heartbeat();
  await tick();
  assert.equal(stopped, true);
  assert.equal(get("system-status-text").textContent, "Offline");
  assert.equal(get("alert").hidden, false);
  assert.equal(get("retry").disabled, false);
  assert.equal(get("btn-toggle-cam").disabled, true);
  assert.equal(get("file-input").disabled, true);
  connected = true;
  await get("retry").onclick();
  assert.equal(get("system-status-text").textContent, "Model ready");
  assert.equal(get("file-input").disabled, false);
  assert.equal(get("alert").hidden, true);
});
