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
    try {
      await reader.cancel();
    } catch {
      // The stream may already be closed or cancelled.
    }
    throw error;
  } finally {
    try {
      await reader.cancel();
    } catch {
      // The stream may already be closed or cancelled.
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
