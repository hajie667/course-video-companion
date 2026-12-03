const localService = "http://127.0.0.1:8765";
const retryableStatuses = new Set([408, 425, 429, 500, 502, 503, 504]);
const retryDelays = [250, 600, 1200, 2000];

class LocalServiceError extends Error {
  constructor(message, retry = false, status) {
    super(message);
    this.retry = retry;
    this.status = status;
  }
}

async function localRequest(token, path, payload, contentType = "application/json", captureId) {
  const headers = {Authorization: "Bearer " + token};
  if (payload !== undefined) headers["Content-Type"] = contentType;
  if (captureId) headers["X-Capture-Id"] = captureId;
  const body = contentType === "application/json" && payload !== undefined ? JSON.stringify(payload) : payload;
  for (let attempt = 0; ; attempt += 1) {
    try {
      const response = await fetch(localService + path, {
        method: payload === undefined ? "GET" : "POST", headers, body, signal: AbortSignal.timeout(3000)
      });
      const result = await response.json().catch(() => null);
      if (!response.ok) {
        throw new LocalServiceError(result?.error || result?.detail || "本地服务返回 " + response.status,
          retryableStatuses.has(response.status), response.status);
      }
      if (!result) throw new LocalServiceError("本地服务的回执未完整收到。", true);
      if (captureId && path !== "/sessions" &&
        (result.receipt?.id !== captureId || !["accepted", "duplicate"].includes(result.receipt.state))) {
        throw new LocalServiceError("未收到对应采集编号的确认。", true);
      }
      return result;
    } catch (error) {
      const retry = error instanceof LocalServiceError ? error.retry :
        error instanceof TypeError || ["TimeoutError", "AbortError"].includes(error.name);
      if (!retry || attempt >= retryDelays.length || (payload === undefined && attempt >= 1)) {
        if (!(error instanceof LocalServiceError) && retry) {
          throw new LocalServiceError("本地服务暂未回应。请确认服务已启动。", true);
        }
        throw error;
      }
      await new Promise(resolve => setTimeout(resolve, retryDelays[attempt]));
    }
  }
}
