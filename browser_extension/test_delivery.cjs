/* Drive the offscreen capture code without opening or controlling the desktop. */
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const vm = require("node:vm");

async function main() {
  const [origin, token, jpegPath] = process.argv.slice(2);
  const jpeg = fs.readFileSync(jpegPath);
  const canvas = {getContext: () => ({drawImage() {}}), toBlob: callback => callback(new Blob([jpeg]))};
  const video = {videoWidth: 640, videoHeight: 360};
  let wallTime = 2000;
  const requests = [];
  const context = vm.createContext({
    URL, Blob, ArrayBuffer, DataView, Float32Array, TypeError, AbortSignal, Date,
    setTimeout: (callback, delay) => setTimeout(callback, Math.min(15, delay)),
    performance: {now: () => wallTime},
    fetch: async (url, options) => {
      const target = new URL(url);
      const response = await fetch(origin + target.pathname + target.search, options);
      requests.push({path: target.pathname, status: response.status, id: options.headers["X-Capture-Id"]});
      return response;
    },
    chrome: {runtime: {sendMessage: async () => ({ok: true}), onMessage: {addListener() {}}}},
    document: {createElement: tag => tag === "canvas" ? canvas : video}
  });
  for (const filename of ["local-delivery.js", "offscreen.js"]) {
    vm.runInContext(fs.readFileSync(path.join(__dirname, filename), "utf8"), context, {filename});
  }
  context.token = token;
  const create = await vm.runInContext('localRequest(token, "/sessions", ' +
    '{mode: "ppt", title: "浏览器采集回执验收", duration_ms: 8000, capture_source: "round1-browser"},' +
    '"application/json", "browser-create")', context);
  context.testRecord = {id: create.id, token, tabId: 10};
  vm.runInContext('current = {record: testRecord, stream: {getTracks: () => []},' +
    'context: {sampleRate: 16000, close: async () => {}}, uploads: Promise.resolve(),' +
    'pending: 0, recordNumber: 0, missing: []};' +
    'function sample(time_ms, segment, flags = {}) {' +
    'observe({time_ms, segment, rate: 1, rect: {x: 0, y: 0, width: 1, height: 1}, ...flags});}', context);
  const update = (mediaTime, sequence, flags = {}) => {
    wallTime += 500;
    vm.runInContext("sample(" + mediaTime + "," + sequence + "," + JSON.stringify(flags) + ")", context);
  };
  update(0, 0);
  update(500, 0);
  update(1000, 0);
  update(1500, 0);
  vm.runInContext('current.audio = {start: 0, end: 1000, segment: current.anchor.segment, rate: 1,' +
    'samples: [new Float32Array(16000)]}; sendTrack(current, {language: "zh-CN",' +
    'cues: [{start_ms: 0, end_ms: 1900, text: "第一部分"}, {start_ms: 5000, end_ms: 6300, text: "第二部分"}]})', context);
  update(1900, 0, {paused: true});
  update(1900, 0, {paused: true});
  update(5000, 1, {seeking: true});
  update(5000, 1);
  update(5500, 1);
  update(6000, 1);
  update(6300, 1, {paused: true});
  update(500, 2, {seeking: true});
  update(500, 2);
  update(1000, 2);
  update(1400, 2, {paused: true});
  const report = await vm.runInContext("finish()", context);
  assert(["finishing", "completed"].includes(report.status));
  assert(requests.some(item => item.status === 503));
  process.stdout.write(JSON.stringify({id: create.id, requests}));
}

main().catch(error => { console.error(error); process.exitCode = 1; });
