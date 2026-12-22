// Runs a generated 3D viewer in Node with just enough fake DOM and a fake WebGL renderer, takes it through
// page lifecycle events, and prints what happened as JSON. Usage: node viewer_dom.js VIEWER.html
const fs = require("fs"), vm = require("vm");
const html = fs.readFileSync(process.argv[2], "utf8");

const listeners = {}, elements = {}, frames = [], seen = {renders: 0, released: false, ready: false};
const listen = (store, type, f) => (store[type] ??= []).push(f);
const drop = (store, type, f) => { store[type] = (store[type] ?? []).filter(x => x !== f); };

class Element {
  constructor(tag) {
    Object.assign(this, {tag, attributes: {}, style: {}, dataset: {}, options: [], events: {}, textContent: "", value: "",
      clientWidth: 800, clientHeight: 600, classList: {toggle() {}, add() {}, remove() {}, contains: () => false}});
  }
  addEventListener(type, f) { listen(this.events, type, f); }
  removeEventListener(type, f) { drop(this.events, type, f); }
  setAttribute(k, v) { this.attributes[k] = v; }
  getAttribute(k) { return this.attributes[k] ?? null; }
  removeAttribute(k) { delete this.attributes[k]; }
  append() {} appendChild(c) { return c; } remove() {} setPointerCapture() {} releasePointerCapture() {}
  add(option) { this.options.push(option); this.value ||= option.value; }
  getRootNode() { return document; }
  getBoundingClientRect() { return {left: 0, top: 0, width: 800, height: 600}; }
  getContext() { return {createImageData: (w, h) => ({data: new Uint8ClampedArray(4 * w * h)}), putImageData() {}}; }
}

const attribute = (tag, name) => tag.match(new RegExp(`\\b${name}="([^"]*)"`))?.[1];
const tags = [...html.slice(0, html.indexOf('<script id="payload"')).matchAll(/<([a-z0-9]+)\b[^>]*>/gi)];
const all = tags.map(([text, tag]) => {
  const e = new Element(tag.toLowerCase());
  Object.assign(e, {id: attribute(text, "id"), name: attribute(text, "name"), value: attribute(text, "value") ?? "",
    checked: /\bchecked\b/.test(text), dataset: {view: attribute(text, "data-view")}});
  if (e.id) elements[e.id] = e;
  return e;
});
const start = html.indexOf(">", html.indexOf('<script id="payload"')) + 1, end = html.indexOf("</script>", start);
elements.payload = Object.assign(new Element("script"), {textContent: html.slice(start, end)});

const document = {
  getElementById: id => elements[id] ?? null, addEventListener() {}, removeEventListener() {},
  createElement: tag => new Element(tag), createElementNS: (ns, tag) => new Element(tag),
  querySelectorAll: q => all.filter(e => q === "[data-view]" ? e.dataset.view : e.name === "version"),
  querySelector: () => all.find(e => e.name === "version" && e.checked) ?? null,
};
const window = {
  devicePixelRatio: 1, addEventListener: (t, f) => listen(listeners, t, f), removeEventListener: (t, f) => drop(listeners, t, f),
  parent: {postMessage: m => { if (m.type === "ready") seen.ready = true; }},
};
const context = {document, window, console, DecompressionStream, Blob, Response, atob, setTimeout, performance,
  navigator: {platform: ""}, Option: function (text, value) { this.text = text; this.value = String(value); },
  requestAnimationFrame: f => frames.push(f), cancelAnimationFrame: i => { frames[i - 1] = null; }};
context.self = context.globalThis = context;
vm.createContext(context);

const [three, orbit, page] = [...html.slice(end).matchAll(/<script>([\s\S]*?)<\/script>/g)].map(m => m[1]);
vm.runInContext(three + "\n;globalThis.THREE ??= THREE;", context);
vm.runInContext(orbit, context);
context.THREE.WebGLRenderer = function () {
  return {domElement: new Element("canvas"), setPixelRatio() {}, setClearColor() {}, setSize() {}, dispose() {},
    forceContextLoss() { seen.released = true; }, render() { seen.renders++; }};
};
vm.runInContext(page, context);

const fire = (type, event = {}) => { for (const f of [...(listeners[type] ?? [])]) f({type, ...event}); };
const paint = () => { const before = seen.renders; for (const f of frames.splice(0).filter(Boolean)) f(); return seen.renders > before; };
const turn = () => { all.find(e => e.dataset.view).events.click[0](); return paint(); };

(async () => {
  for (let i = 0; i < 400 && !seen.ready; i++) await new Promise(r => setTimeout(r, 10));
  const out = {ready: seen.ready, first: paint()};
  fire("beforeunload");  // also sent when the navigation is then cancelled
  out.afterCancelledLeave = turn();
  fire("pagehide", {persisted: true});  // kept in the back/forward cache
  out.releasedInCache = seen.released;
  fire("pageshow", {persisted: true});
  out.repaintedOnReturn = paint();
  out.turnsAfterReturn = turn();
  fire("pagehide", {persisted: false});  // really gone: the graphics memory must be given back
  out.releasedWhenLeft = seen.released;
  out.turnsWhenLeft = turn();
  console.log(JSON.stringify(out));
})();
