export function isAbortError(error) {
  return Boolean(
    error &&
    ((error instanceof DOMException && error.name === "AbortError") ||
      error.name === "AbortError"),
  );
}

export function streamErrorMessage(error) {
  if (error instanceof TypeError) {
    return "Could not reach the voice service. Check your connection and try again.";
  }
  if (error instanceof Error && error.message.trim()) {
    return error.message;
  }
  return "The response was interrupted. Please try again.";
}

export async function textResponseError(response, fallback) {
  try {
    const body = await response.json();
    if (typeof body.detail === "string" && body.detail.trim()) return body.detail;
  } catch {
    // Use the status-specific fallback when the server does not return JSON.
  }

  if (response.status === 429) {
    return "The online assistant has reached its current usage limit. Please wait a moment and try again, or ask our front desk.";
  }
  if (response.status === 503) {
    return "The online assistant is temporarily unavailable. Please try again or ask our front desk.";
  }
  if (response.status === 504) {
    return "The online assistant took too long to respond. Please try again or ask our front desk.";
  }
  if (response.status === 401 || response.status === 403) {
    return "The online assistant is not configured right now. Please ask our front desk.";
  }
  if (response.status >= 500) {
    return "The server had a problem answering that message. Please try again.";
  }
  return fallback;
}

export function tryAcquireFlag(flag) {
  if (!flag || flag.current) return false;
  flag.current = true;
  return true;
}

export function isComposerBusy(status) {
  return (
    status === "connecting" ||
    status === "processing" ||
    status === "thinking" ||
    status === "generating"
  );
}

export function statusAfterStream({ turnActive, failed, playingAudio }) {
  if (!turnActive) return null;
  if (failed) return "error";
  return playingAudio ? "speaking" : "ready";
}

export async function consumeNdjsonStream(response, { onEvent, signal } = {}) {
  if (!response || !response.body) {
    throw new Error("Streaming is unavailable.");
  }
  const reader = response.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";
  let doneEventSeen = false;
  let streamClosed = false;
  let errorEvent = null;

  const handleLine = (rawLine) => {
    const line = rawLine.trim();
    if (!line) return;
    let event;
    try {
      event = JSON.parse(line);
    } catch {
      throw new Error("The server returned an invalid response. Please try again.");
    }
    if (event && typeof event === "object") {
      if (event.type === "error") errorEvent = event;
      if (event.type === "done") doneEventSeen = true;
    }
    if (typeof onEvent === "function") onEvent(event);
  };

  try {
    while (!doneEventSeen) {
      if (signal && signal.aborted) {
        throw new DOMException("Aborted", "AbortError");
      }
      const { done, value } = await reader.read();
      if (done) {
        streamClosed = true;
        buffer += decoder.decode();
        if (buffer.trim()) handleLine(buffer);
        buffer = "";
        break;
      }
      buffer += decoder.decode(value, { stream: true });
      const lines = buffer.split("\n");
      buffer = lines.pop() || "";
      for (const line of lines) {
        handleLine(line);
        if (doneEventSeen) break;
      }
    }
  } catch (error) {
    if (!streamClosed) {
      try {
        await reader.cancel();
      } catch {
        // The stream may already be closed or cancelled.
      }
    }
    throw error;
  } finally {
    if (!streamClosed) {
      // Only cancel when we stopped before the server closed the response
      // (for example right after the `done` event or after an abort).
      // Cancelling an already finished response marks it as ERR_ABORTED in
      // browser devtools even though the whole answer was received.
      try {
        await reader.cancel();
      } catch {
        // The stream may already be closed or cancelled.
      }
    }
    try {
      reader.releaseLock();
    } catch {
      // Ignore lock-release errors during teardown.
    }
  }

  return { done: doneEventSeen, errorEvent };
}

export async function runStreamedTurn({
  perform,
  onEvent,
  onErrorEvent,
  onError,
  signal,
  isActive = () => true,
}) {
  try {
    const response = await perform(signal);
    const outcome = await consumeNdjsonStream(response, { onEvent, signal });
    if (outcome.errorEvent) {
      if (isActive()) onErrorEvent?.(outcome.errorEvent);
      return { ok: false, aborted: false, errorEvent: outcome.errorEvent };
    }
    if (!outcome.done) {
      throw new Error(
        "The connection was interrupted before the response completed. Please try again.",
      );
    }
    return { ok: true, aborted: false };
  } catch (error) {
    if (isAbortError(error)) {
      return { ok: false, aborted: true };
    }
    if (isActive()) onError?.(error);
    return { ok: false, aborted: false, error };
  }
}
