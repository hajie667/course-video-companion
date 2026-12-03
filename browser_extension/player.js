(() => {
  if (globalThis.courseVideoPlayer) return;
  globalThis.courseVideoPlayer = true;

  let running = false;
  let observed;
  let segment = 0;
  let lastIdentity;
  let lastTrackCheck = 0;
  let lastTrackSignature = "";
  let stationaryState;
  let lastFrameCheck;
  let lastDecodedFrame;
  let lastPresentedAt;
  const events = ["play", "playing", "pause", "waiting", "seeking", "seeked", "ended", "ratechange", "durationchange"];

  function player() {
    const candidates = [...document.querySelectorAll("video")].filter(video => {
      const box = video.getBoundingClientRect();
      return box.width >= 120 && box.height >= 80 && video.videoWidth > 0;
    });
    return candidates.sort((left, right) => {
      const area = video => video.clientWidth * video.clientHeight * (video.paused ? 1 : 2);
      return area(right) - area(left);
    })[0];
  }

  function metadata(video) {
    const url = new URL(location.href);
    const bvid = url.pathname.match(/\/video\/(BV[0-9a-zA-Z]+)/)?.[1] || "";
    const part = Math.max(1, Number(url.searchParams.get("p")) || 1);
    url.search = "";
    if (part > 1) url.searchParams.set("p", part);
    url.hash = "";
    const title = (document.querySelector("h1")?.textContent || document.title).trim();
    return { title, bvid, part, video_url: url.href,
      duration_ms: Number.isFinite(video.duration) ? Math.round(video.duration * 1000) : undefined,
      width: video.videoWidth, height: video.videoHeight };
  }

  function contentRect(video) {
    const box = video.getBoundingClientRect();
    const ratio = video.videoWidth / video.videoHeight;
    const fit = getComputedStyle(video).objectFit;
    let width = box.width;
    let height = box.height;
    if (fit !== "fill") {
      const scale = fit === "cover" ? Math.max(box.width / video.videoWidth, box.height / video.videoHeight)
        : Math.min(box.width / video.videoWidth, box.height / video.videoHeight);
      width = video.videoWidth * scale;
      height = width / ratio;
    }
    const clippedWidth = Math.min(box.width, width);
    const clippedHeight = Math.min(box.height, height);
    return { x: (box.left + (box.width - clippedWidth) / 2) / innerWidth,
      y: (box.top + (box.height - clippedHeight) / 2) / innerHeight,
      width: clippedWidth / innerWidth, height: clippedHeight / innerHeight,
      viewportWidth: innerWidth, viewportHeight: innerHeight };
  }

  function readTextTrack(video) {
    const tracks = [...video.textTracks].filter(track => ["captions", "subtitles"].includes(track.kind));
    const preferred = tracks.find(track => /^zh(?:[-_]|$)/i.test(track.language)) || tracks[0];
    if (preferred?.mode === "disabled" && !tracks.some(track => track.mode === "showing")) {
      preferred.mode = "hidden";
    }
    const track = tracks.find(item => /^zh(?:[-_]|$)/i.test(item.language) && item.cues?.length) ||
      tracks.find(item => item.cues?.length);
    if (!track) return;
    const cues = [...track.cues].map(cue => ({start_ms: Math.round(cue.startTime * 1000),
      end_ms: Math.round(cue.endTime * 1000), text: cue.getCueAsHTML?.().textContent || cue.text || ""}));
    const signature = `${track.id}|${track.language}|${cues.length}|${cues.at(-1)?.end_ms}`;
    if (signature !== lastTrackSignature) {
      lastTrackSignature = signature;
      chrome.runtime.sendMessage({to: "worker", type: "text-track", cues,
        source: "bilibili", language: track.language || ""}).catch(() => {});
    }
  }

  function state(event = "tick") {
    const video = player();
    if (!video) return null;
    const time = performance.now();
    const playback = video.getVideoPlaybackQuality?.();
    const decodedFrame = playback && playback.totalVideoFrames - playback.droppedVideoFrames;
    if (decodedFrame && decodedFrame !== lastDecodedFrame) lastPresentedAt = time;
    lastDecodedFrame = decodedFrame;
    if (lastFrameCheck !== video) {
      lastFrameCheck = video;
      lastPresentedAt = time;
    }
    if (event === "waiting") stationaryState = video;
    if (["playing", "seeked", "play"].includes(event)) stationaryState = null;
    const waiting = video.readyState < 2 || (stationaryState === video && video.readyState < 3) ||
      (decodedFrame > 0 && time - lastPresentedAt > 1250 && !video.paused && !video.seeking);
    return {...metadata(video), time_ms: Math.round(video.currentTime * 1000), paused: video.paused,
      waiting, seeking: video.seeking, ended: video.ended, rate: video.playbackRate,
      segment, rect: contentRect(video), event};
  }

  function sample(event) {
    if (!running) return;
    const value = state(event);
    if (!value) return;
    if (lastIdentity && value.video_url !== lastIdentity) {
      running = false;
      chrome.runtime.sendMessage({to: "worker", type: "player-left"}).catch(() => {});
      return;
    }
    lastIdentity = value.video_url;
    chrome.runtime.sendMessage({to: "offscreen", type: "player-state", state: value}).catch(() => {});
    if (performance.now() - lastTrackCheck > 4000) {
      lastTrackCheck = performance.now();
      readTextTrack(observed);
    }
  }

  function mediaEvent(event) {
    if (event.type === "seeking") segment += 1;
    sample(event.type);
  }

  function refresh() {
    if (!running) return;
    const video = player();
    if (video !== observed) {
      if (observed) {
        segment += 1;
        for (const event of events) observed.removeEventListener(event, mediaEvent);
      }
      observed = video;
      if (video) for (const event of events) video.addEventListener(event, mediaEvent);
    }
    if (video) sample("tick");
  }

  setInterval(refresh, 250);
  chrome.runtime.onMessage.addListener((message, _, reply) => {
    if (message.type === "player-initial") reply(state("initial"));
    if (message.type === "player-watch") {
      running = true;
      lastIdentity = null;
      lastTrackCheck = 0;
      lastTrackSignature = "";
      refresh();
      reply({ok: true});
    }
    if (message.type === "player-stop") {
      running = false;
      if (observed) for (const event of events) observed.removeEventListener(event, mediaEvent);
      observed = null;
      reply({ok: true});
    }
  });
})();
