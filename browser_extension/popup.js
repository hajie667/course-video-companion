const element = id => document.getElementById(id);
const send = message => chrome.runtime.sendMessage({to: "worker", ...message});
let metadata;
let tabId;
let commandInProgress = false;

function noteField() {
  element("path-field").hidden = !element("notes").checked;
  element("note-path").required = element("notes").checked;
}

function setStatus(text) { element("status").textContent = text || ""; }

async function prepare() {
  const [tab] = await chrome.tabs.query({active: true, currentWindow: true});
  tabId = tab?.id;
  if (!tab?.url || !/^https:\/\/www\.bilibili\.com\/(video|bangumi\/play)\//.test(tab.url)) {
    element("video").textContent = "打开 B 站视频后使用此扩展。";
    return;
  }
  try {
    const result = await send({type: "prepare", tabId});
    if (result.meta) {
      metadata = result.meta;
      element("video").textContent = metadata.title;
      element("start").disabled = false;
    } else {
      element("video").textContent = "播放器尚未就绪。请等待视频加载后重新打开扩展。";
    }
  } catch {
    element("video").textContent = "无法访问当前标签页。请刷新视频页面。";
  }
}

async function refresh() {
  if (commandInProgress) return;
  const result = await send({type: "status"});
  if (result.error) { setStatus(result.error); return; }
  const busy = ["capturing", "finishing"].includes(result.status);
  element("setup").hidden = busy;
  element("stop").hidden = result.status !== "capturing";
  element("stop").textContent = result.finish_pending ? "重试生成报告" : "结束并生成报告";
  const report = element("report");
  report.hidden = !result.report_url;
  if (result.report_url) report.href = result.report_url;
  const canMakeNote = result.status === "completed" && result.note_enabled;
  const noteButton = element("make-note");
  noteButton.hidden = !canMakeNote;
  noteButton.disabled = ["queued", "running", "completed"].includes(result.note_status);
  const status = {
    capturing: result.finish_pending ? "采集已结束，恢复连接后可重试生成报告。" : "正在记录。可在原标签页继续观看。",
    finishing: "正在生成报告，必要时会进行本地语音转写。",
    completed: "报告已生成。",
    failed: result.error || "报告生成失败。"
  }[result.status];
  const note = {
    queued: "笔记已排队。", running: "正在整理笔记。", completed: `笔记已保存到 ${result.note_path || "指定位置"}。`,
    failed: result.note_error || "笔记生成失败。"
  }[result.note_status];
  const missing = result.capture_missing_count ? `有 ${result.capture_missing_count} 条采集记录缺失，报告列出了时间。` : "";
  setStatus([status, note, missing, result.capture_notice].filter(Boolean).join(" "));
  element("live").textContent = result.keyframe_count == null ? "" :
    result.keyframe_count + " 组关键画面 · " + (result.subtitle_count || 0) + " 条字幕";
  const preview = result.subtitle_preview;
  element("subtitle-preview").textContent = typeof preview === "string" ? preview : (preview?.text || "");
}

async function run(operation, status) {
  commandInProgress = true;
  element("start").disabled = true;
  element("stop").disabled = true;
  element("make-note").disabled = true;
  setStatus(status);
  try {
    const result = await operation();
    if (result?.error) throw new Error(result.error);
  } catch (error) {
    setStatus(error.message);
    setTimeout(() => { commandInProgress = false; }, 4000);
    return;
  } finally {
    element("start").disabled = !metadata;
    element("stop").disabled = false;
    element("make-note").disabled = false;
  }
  commandInProgress = false;
  await refresh();
}

element("notes").addEventListener("change", noteField);
element("setup").addEventListener("submit", event => {
  event.preventDefault();
  const token = element("token").value.trim();
  const note_path = element("notes").checked ? element("note-path").value.trim() : null;
  const mode = element("mode").value;
  if (note_path && (!/^(?:[a-z]:[\\/]|\\\\).+\.md$/i.test(note_path))) {
    setStatus("请输入以 .md 结尾的 Windows 完整文件路径。");
    return;
  }
  if (!metadata || !token || (element("notes").checked && !note_path)) return;
  run(() => {
    chrome.storage.session.set({token}).catch(() => {});
    chrome.storage.local.set({mode, notes: Boolean(note_path), notePath: note_path}).catch(() => {});
    return send({type: "start", token, options: {mode, note_path}, meta: metadata, tabId});
  }, "正在连接播放器…");
});
element("stop").addEventListener("click", () => run(() => send({type: "finish"}), "正在结束记录…"));
element("make-note").addEventListener("click", () => run(() => send({type: "note"}), "正在提交笔记任务…"));

Promise.all([chrome.storage.local.get(["mode", "notes", "notePath"]), chrome.storage.session.get("token")])
  .then(([saved, connection]) => {
    if (saved.mode) element("mode").value = saved.mode;
    element("notes").checked = Boolean(saved.notes);
    element("note-path").value = saved.notePath || "";
    element("token").value = connection.token || "";
    noteField();
  });
prepare();
refresh().catch(error => setStatus(error.message));
setInterval(() => refresh().catch(error => setStatus(error.message)), 1800);
