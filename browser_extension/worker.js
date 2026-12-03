importScripts("local-delivery.js");

function queueTrack(record, track) {
  return chrome.runtime.sendMessage({to: "offscreen", type: "track", id: record.id, track});
}

let creatingOffscreen;
async function offscreen() {
  const url = chrome.runtime.getURL("offscreen.html");
  const contexts = await chrome.runtime.getContexts({contextTypes: ["OFFSCREEN_DOCUMENT"], documentUrls: [url]});
  if (contexts.length) return;
  if (!creatingOffscreen) {
    creatingOffscreen = chrome.offscreen.createDocument({url: "offscreen.html", reasons: ["USER_MEDIA"],
      justification: "记录用户选择的 B 站标签页视频和音频，提供关键帧和本地转写。"})
      .finally(() => { creatingOffscreen = undefined; });
  }
  await creatingOffscreen;
}

async function activeRecord() {
  return (await chrome.storage.session.get("record")).record;
}

async function canStart(tabId) {
  await offscreen();
  try {
    return await chrome.tabs.sendMessage(tabId, {type: "player-initial"});
  } catch {
    await chrome.scripting.executeScript({target: {tabId}, files: ["player.js"]});
    return chrome.tabs.sendMessage(tabId, {type: "player-initial"});
  }
}

function platformURL(raw, parent) {
  const url = new URL(raw, parent);
  const domains = ["hdslb.com", "bilibili.com", "bilivideo.com", "biliapi.net", "biliapi.com"];
  if (url.protocol !== "https:" || url.username || url.password ||
      !domains.some(domain => url.hostname === domain || url.hostname.endsWith(`.${domain}`))) return null;
  return url.href;
}

async function platformJSON(url, cookies = false) {
  const response = await fetch(url, {credentials: cookies ? "include" : "omit",
    signal: AbortSignal.timeout(6500)});
  if (!response.ok) return null;
  return response.json();
}

async function resolveCid({bvid, part}) {
  if (!bvid) return null;
  const data = await platformJSON(`https://api.bilibili.com/x/web-interface/view?bvid=${encodeURIComponent(bvid)}`);
  return data?.data?.pages?.find(page => page.page === part)?.cid || (part === 1 && data?.data?.cid) || null;
}

async function platformTrack(record, meta, cid) {
  if (!meta.bvid || !cid) return;
  const query = new URLSearchParams({bvid: meta.bvid, cid});
  for (const endpoint of ["/x/player/wbi/v2", "/x/player/v2"]) {
    const data = await platformJSON(`https://api.bilibili.com${endpoint}?${query}`, true).catch(() => null);
    const tracks = data?.data?.subtitle?.subtitles || [];
    tracks.sort((left, right) => {
      const rank = track => (/(zh|中文)/i.test(`${track.lan} ${track.lan_doc}`) ? 0 : 4) +
        (String(track.lan).startsWith("ai-") ? 1 : 0);
      return rank(left) - rank(right);
    });
    for (const item of tracks) {
      const url = item.subtitle_url && platformURL(item.subtitle_url, "https://www.bilibili.com/");
      if (!url) continue;
      const subtitle = await platformJSON(url).catch(() => null);
      const cues = (subtitle?.body || []).filter(cue => Number.isFinite(cue.from) && Number.isFinite(cue.to) && cue.content)
        .map(cue => ({start_ms: Math.round(cue.from * 1000), end_ms: Math.round(cue.to * 1000), text: String(cue.content)}));
      if (cues.length) {
        await queueTrack(record, {source: "bilibili", language: item.lan, cues});
        return;
      }
    }
  }
}

async function start(message, streamPromise) {
  const streamId = await streamPromise;
  const previous = await activeRecord();
  if (previous?.capturing) throw new Error("请先结束正在进行的记录。");
  const {token, options, tabId, meta} = message;
  await offscreen();
  const reservation = await chrome.runtime.sendMessage({to: "offscreen", type: "acquire", streamId});
  if (!reservation?.ok) throw new Error(reservation?.error || "浏览器未能记录此标签页。");
  const cid = await Promise.race([resolveCid(meta).catch(() => null), new Promise(resolve => setTimeout(resolve, 900))]);
  let id;
  try {
    ({id} = await localRequest(token, "/sessions", {...meta, ...options,
      capture_source: "bilibili-browser", cid: cid ? String(cid) : undefined},
      "application/json", crypto.randomUUID()));
  } catch (error) {
    await chrome.runtime.sendMessage({to: "offscreen", type: "finish"}).catch(() => {});
    throw error;
  }
  const record = {token, id, tabId, videoUrl: meta.video_url, capturing: true, options};
  try {
    await chrome.storage.session.set({record});
    const response = await chrome.runtime.sendMessage({to: "offscreen", type: "start", record});
    if (!response?.ok) throw new Error(response?.error || "浏览器未能开始记录此标签页。");
    const player = await chrome.tabs.sendMessage(tabId, {type: "player-watch"});
    if (!player?.ok) throw new Error("无法读取该视频的播放时间。");
  } catch (error) {
    const result = await chrome.runtime.sendMessage({to: "offscreen", type: "finish"}).catch(() => null);
    if (!result) {
      await localRequest(token, `/sessions/${id}/finish`, {missing: []}).catch(() => {});
      record.capturing = false;
      await chrome.storage.session.set({record});
    }
    throw error;
  }
  (cid ? Promise.resolve(cid) : resolveCid(meta)).then(value => platformTrack(record, meta, value)).catch(() => {});
  return {id, status: "capturing"};
}

async function route(message, sender) {
  if (message.type === "prepare") return {meta: await canStart(message.tabId)};
  const record = await activeRecord();
  if (!record) return {status: "idle"};
  if (message.type === "status") {
    let result;
    try {
      result = await localRequest(record.token, `/sessions/${record.id}`);
    } catch (error) {
      if (record.capturing) return {status: "capturing", finish_pending: Boolean(record.finish_error),
        capture_notice: record.finish_error || error.message};
      throw error;
    }
    if (record.capturing && result.status !== "capturing") {
      record.capturing = false;
      await chrome.storage.session.set({record});
    }
    return {...result, note_enabled: Boolean(record.options.note_path), tab_id: record.tabId,
      finish_pending: Boolean(record.finish_error), capture_notice: record.finish_error || record.capture_notice};
  }
  if (message.type === "finish" || (message.type === "player-left" && sender.tab?.id === record.tabId)) {
    if (!record.capturing) return localRequest(record.token, `/sessions/${record.id}`);
    const result = await chrome.runtime.sendMessage({to: "offscreen", type: "finish"});
    if (result?.error) throw new Error(result.error);
    if (!result) throw new Error("本次采集未保留发送记录，无法确认报告完整性。");
    return result;
  }
  if (message.type === "finish-error" && message.id === record.id) {
    record.finish_error = message.error;
    await chrome.storage.session.set({record});
    return {ok: true};
  }
  if (message.type === "finished" && message.id === record.id) {
    record.capturing = false;
    delete record.finish_error;
    record.capture_notice = message.capture_notice;
    await chrome.storage.session.set({record});
    await chrome.tabs.sendMessage(record.tabId, {type: "player-stop"}).catch(() => {});
    return {ok: true};
  }
  if (message.type === "note") return localRequest(record.token, `/sessions/${record.id}/note`, {});
  if (message.type === "text-track" && record.capturing && sender.tab?.id === record.tabId) {
    const {cues, language, source} = message;
    return queueTrack(record, {cues, language, source});
  }
  return {ok: false};
}

chrome.runtime.onMessage.addListener((message, sender, reply) => {
  if (message.to !== "worker") return false;
  if (message.type === "start") {
    const stream = chrome.tabCapture.getMediaStreamId({targetTabId: message.tabId});
    start(message, stream).then(reply, error => reply({error: error.message}));
  } else {
    route(message, sender).then(reply, error => reply({error: error.message}));
  }
  return true;
});

chrome.tabs.onRemoved.addListener(async tabId => {
  const record = await activeRecord();
  if (record?.capturing && record.tabId === tabId) await route({type: "finish"}, {}).catch(() => {});
});

chrome.tabs.onUpdated.addListener(async (tabId, change) => {
  if (!change.url) return;
  const record = await activeRecord();
  if (!record?.capturing || record.tabId !== tabId || !record.videoUrl) return;
  const old = new URL(record.videoUrl);
  const next = new URL(change.url);
  const part = url => Number(url.searchParams.get("p")) || 1;
  if (old.origin !== next.origin || old.pathname.replace(/\/$/, "") !== next.pathname.replace(/\/$/, "") ||
      part(old) !== part(next)) await route({type: "finish"}, {}).catch(() => {});
});
