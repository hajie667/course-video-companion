const maxPending = 240;
const surface = document.createElement("video");
surface.muted = true;
const canvas = document.createElement("canvas");
const graphics = canvas.getContext("2d", {alpha: false});
let reservedStream;
let current;

function upload(job, suffix, payload, mime, id) {
  return localRequest(job.record.token, `/sessions/${job.record.id}${suffix}`, payload, mime, id);
}

function enqueue(job, suffix, payload, mime, kind, start, end, segment = 0, unavailable) {
  const item = {id: `record-${++job.recordNumber}`, kind, start_ms: start, end_ms: end, segment};
  const fail = reason => job.missing.push({...item, reason});
  if (unavailable || job.pending >= maxPending) {
    fail(unavailable || "待确认的截图太多，未能排入发送队列。");
    return;
  }
  job.pending += 1;
  job.uploads = job.uploads.then(async () => {
    if (job.permanentFailure) {
      fail(job.permanentFailure);
      return;
    }
    if (job.finishDeadline && Date.now() >= job.finishDeadline) {
      fail("结束记录时，本地服务未能及时收到这条数据。");
      return;
    }
    try {
      const data = await payload;
      if (data == null) {
        fail("浏览器未能编码截图。");
        return;
      }
      await upload(job, suffix, data, mime, item.id);
    } catch (error) {
      fail(error.message);
      if ([401, 403, 404].includes(error.status)) job.permanentFailure = error.message;
    }
  }).finally(() => { job.pending -= 1; });
}

function sendTrack(job, track) {
  if (!track.cues.length) return;
  const start = track.cues.reduce((first, cue) => Math.min(first, cue.start_ms), Infinity);
  const end = track.cues.reduce((last, cue) => Math.max(last, cue.end_ms), 0);
  enqueue(job, "/track", track, "application/json", "subtitles", start, end);
}

async function acquire(streamId) {
  if (current || reservedStream) throw new Error("当前已有标签页正在记录。");
  const mandatory = {chromeMediaSource: "tab", chromeMediaSourceId: streamId};
  const stream = await navigator.mediaDevices.getUserMedia({audio: {mandatory}, video: {mandatory}});
  const context = new AudioContext();
  const source = context.createMediaStreamSource(stream);
  source.connect(context.destination);
  await context.resume();
  const reservation = {stream, context, source};
  reservedStream = reservation;
  setTimeout(() => {
    if (reservedStream === reservation) releaseReservation();
  }, 25000);
  return {ok: true};
}

function releaseReservation() {
  if (!reservedStream) return;
  reservedStream.stream.getTracks().forEach(track => track.stop());
  reservedStream.context.close().catch(() => {});
  reservedStream = undefined;
}

function wav(parts, sampleRate) {
  const sampleCount = parts.reduce((count, part) => count + part.length, 0);
  const output = new ArrayBuffer(44 + sampleCount * 2);
  const view = new DataView(output);
  const ascii = (offset, value) => [...value].forEach((char, index) => view.setUint8(offset + index, char.charCodeAt(0)));
  ascii(0, "RIFF"); view.setUint32(4, output.byteLength - 8, true);
  ascii(8, "WAVE"); ascii(12, "fmt "); view.setUint32(16, 16, true);
  view.setUint16(20, 1, true); view.setUint16(22, 1, true);
  view.setUint32(24, sampleRate, true); view.setUint32(28, sampleRate * 2, true);
  view.setUint16(32, 2, true); view.setUint16(34, 16, true);
  ascii(36, "data"); view.setUint32(40, sampleCount * 2, true);
  let offset = 44;
  for (const part of parts) for (const value of part) {
    view.setInt16(offset, Math.round(Math.max(-1, Math.min(value, 1)) * 32767), true);
    offset += 2;
  }
  return output;
}

function flushAudio(job) {
  const part = job.audio;
  job.audio = undefined;
  if (!part || part.end - part.start < 230) return;
  const start = Math.max(0, Math.round(part.start));
  const end = Math.max(start + 1, Math.round(part.end));
  enqueue(job, `/audio?start_ms=${start}&end_ms=${end}&segment=${part.segment}&rate=${part.rate}`,
    wav(part.samples, job.context.sampleRate), "audio/wav", "audio", start, end, part.segment);
}

function sound(job, {samples, contextEnd}) {
  if (job.closing) return;
  // Relate the end of the microphone-free audio block to the tab's media clock.
  const wallEnd = performance.now() - Math.max(0, job.context.currentTime - contextEnd) * 1000;
  const wallStart = wallEnd - samples.length / job.context.sampleRate * 1000;
  const anchor = job.anchor;
  if (!anchor?.playing || wallEnd - anchor.arrival > 1300 || wallStart < anchor.activeSince) return;
  const end = anchor.time_ms + (wallEnd - anchor.arrival) * anchor.rate;
  const start = end - (wallEnd - wallStart) * anchor.rate;
  if (start < 0) return;
  if (job.audio && (job.audio.segment !== anchor.segment || Math.abs(job.audio.end - start) > 220 ||
      job.audio.rate !== anchor.rate)) flushAudio(job);
  if (!job.audio) job.audio = {start, end, segment: anchor.segment, rate: anchor.rate, samples: []};
  job.audio.samples.push(samples);
  job.audio.end = Math.max(job.audio.end, end);
  if (job.audio.end - job.audio.start > 12000) flushAudio(job);
}

function sendInterval(job) {
  const interval = job.interval;
  job.interval = undefined;
  if (interval && interval.end_ms > interval.start_ms) enqueue(job, "/timeline", interval,
    "application/json", "timeline", interval.start_ms, interval.end_ms, interval.segment);
}

function captureBounds(shape, frameWidth, frameHeight) {
  let contentWidth = frameWidth;
  let contentHeight = frameHeight;
  if (shape.viewportWidth > 0 && shape.viewportHeight > 0) {
    const scale = Math.min(frameWidth / shape.viewportWidth, frameHeight / shape.viewportHeight);
    contentWidth = shape.viewportWidth * scale;
    contentHeight = shape.viewportHeight * scale;
  }
  const offsetX = (frameWidth - contentWidth) / 2;
  const offsetY = (frameHeight - contentHeight) / 2;
  const x = Math.max(0, Math.ceil(offsetX + shape.x * contentWidth - 1e-7));
  const y = Math.max(0, Math.ceil(offsetY + shape.y * contentHeight - 1e-7));
  const right = Math.min(frameWidth, Math.floor(offsetX + (shape.x + shape.width) * contentWidth + 1e-7));
  const bottom = Math.min(frameHeight, Math.floor(offsetY + (shape.y + shape.height) * contentHeight + 1e-7));
  return {x, y, width: right - x, height: bottom - y};
}

function capture(job, state) {
  const send = (blob, reason) => enqueue(job, `/frames?time_ms=${state.time_ms}&segment=${state.segment}`,
    blob, "image/jpeg", "frame", state.time_ms, state.time_ms, state.segment, reason);
  if (!surface.videoWidth || !surface.videoHeight || !state.rect) {
    send(null, "播放器画面尚不可用。");
    return;
  }
  const shape = state.rect;
  if (shape.x < -0.005 || shape.y < -0.005 || shape.x + shape.width > 1.005 ||
      shape.y + shape.height > 1.005 || shape.width < 0.1 || shape.height < 0.1) {
    job.captureNotice = "播放器有一部分在屏幕外。这期间只记录可取得的音频和播放时间。";
    send(null, job.captureNotice);
    return;
  }
  const {x, y, width, height} = captureBounds(shape, surface.videoWidth, surface.videoHeight);
  if (width < 32 || height < 32) {
    send(null, "可见的播放器区域过小，无法截取画面。");
    return;
  }
  if (job.captureNotice?.startsWith("播放器有一部分")) job.captureNotice = undefined;
  const ratio = Math.min(1, 1600 / width);
  canvas.width = Math.round(width * ratio);
  canvas.height = Math.round(height * ratio);
  try {
    graphics.drawImage(surface, x, y, width, height, 0, 0, canvas.width, canvas.height);
    send(new Promise(resolve => canvas.toBlob(resolve, "image/jpeg", 0.91)));
  } catch (error) {
    send(null, error.message);
  }
}

function observe(state) {
  const job = current;
  if (!job || job.stopped) return;
  const arrival = performance.now();
  const old = job.anchor;
  const playing = !state.paused && !state.seeking && !state.waiting && !state.ended;
  const delta = old ? state.time_ms - old.time_ms : 0;
  const wall = old ? arrival - old.arrival : 0;
  const connected = old?.playing && old.sourceSegment === state.segment && !state.seeking && delta >= 0 &&
    delta <= Math.max(400, wall * old.rate + 600) && wall < 2000;
  const newRun = !connected || !old || old.rate !== state.rate;
  if (connected && delta > 0) {
    if (!job.interval) job.interval = {start_ms: old.time_ms, end_ms: state.time_ms, segment: old.segment};
    job.interval.end_ms = state.time_ms;
    if (job.interval.end_ms - job.interval.start_ms > 5000) sendInterval(job);
  }
  if (newRun || !playing) {
    sendInterval(job);
    flushAudio(job);
  }
  const segment = (old?.segment || 0) + (old && newRun && (playing || old.playing) ? 1 : 0);
  const anchor = {...state, segment, sourceSegment: state.segment, playing, arrival,
    activeSince: newRun ? arrival : old.activeSince};
  job.anchor = anchor;
  if (playing && (job.lastSampleSegment !== segment || state.time_ms - job.lastSampleTime >= 450)) {
    job.lastSampleTime = state.time_ms;
    job.lastSampleSegment = segment;
    capture(job, anchor);
  }
  if (state.ended) finish().catch(error => { job.captureNotice = error.message; });
}

async function start(record) {
  if (!reservedStream) throw new Error("浏览器未授予标签页录制权限。请重新打开扩展并开始记录。");
  const {stream, context, source} = reservedStream;
  reservedStream = undefined;
  const job = {record, stream, context, uploads: Promise.resolve(), pending: 0,
    recordNumber: 0, missing: []};
  current = job;
  surface.srcObject = stream;
  try {
    await surface.play();
    await context.audioWorklet.addModule("audio-worklet.js");
    const recorder = new AudioWorkletNode(context, "course-recorder");
    const mute = context.createGain();
    mute.gain.value = 0;
    source.connect(recorder).connect(mute).connect(context.destination);
    recorder.port.onmessage = event => sound(job, event.data);
    stream.getVideoTracks()[0]?.addEventListener("ended", () => finish().catch(() => {}), {once: true});
  } catch (error) {
    await finish().catch(() => {});
    throw error;
  }
  return {ok: true};
}

async function finish() {
  const job = current;
  if (!job) { releaseReservation(); return undefined; }
  if (job.closing) return job.closing;
  job.stopped = true;
  job.finishDeadline = Date.now() + 30000;
  job.closing = (async () => {
    if (!job.captureClosed) {
      sendInterval(job);
      flushAudio(job);
      job.stream.getTracks().forEach(track => track.stop());
      surface.srcObject = null;
      await job.context.close().catch(() => {});
      job.captureClosed = true;
    }
    await job.uploads;
    const result = await upload(job, "/finish", {missing: job.missing});
    await chrome.runtime.sendMessage({to: "worker", type: "finished", id: job.record.id,
      capture_notice: job.captureNotice}).catch(() => {});
    if (current === job) current = undefined;
    return result;
  })();
  try {
    return await job.closing;
  } catch (error) {
    job.closing = undefined;
    job.finishError = error.message;
    await chrome.runtime.sendMessage({to: "worker", type: "finish-error", id: job.record.id,
      error: error.message}).catch(() => {});
    throw error;
  }
}

chrome.runtime.onMessage.addListener((message, sender, reply) => {
  if (message.to !== "offscreen") return false;
  if (message.type === "player-state") {
    if (sender.tab?.id === current?.record.tabId) observe(message.state);
    return false;
  }
  if (message.type === "track") {
    const job = current;
    if (job && !job.stopped && message.id === job.record.id && message.track?.cues?.length) {
      sendTrack(job, message.track);
      reply({ok: true});
    } else {
      reply({ok: false});
    }
    return false;
  }
  let result;
  if (message.type === "acquire") result = acquire(message.streamId);
  if (message.type === "start") result = start(message.record);
  if (message.type === "finish") result = finish();
  if (!result) return false;
  result.then(reply, error => reply({error: error.message}));
  return true;
});
