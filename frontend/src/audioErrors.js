export async function responseError(response, fallback) {
  try {
    const body = await response.json();
    if (typeof body.detail === "string" && body.detail.trim()) return body.detail;
  } catch {
    // Use the stage-specific fallback when the server does not return JSON.
  }

  if (response.status === 413) return "The recording is too large. Please record a shorter message.";
  if (response.status === 415) return "This audio format is not supported by the browser service.";
  if (response.status === 429) return "Speech quota is temporarily exhausted. Please continue by text.";
  if (response.status === 504) return "Speech processing timed out. Please try a shorter recording or continue by text.";
  return fallback;
}

export function microphoneErrorMessage(error) {
  if (error instanceof DOMException && error.name === "NotAllowedError") {
    return "Microphone permission was denied. Allow microphone access or use text input.";
  }
  if (error instanceof DOMException && error.name === "NotFoundError") {
    return "No microphone was found. Connect a microphone or use text input.";
  }
  if (error instanceof Error) return error.message;
  return "Microphone access is unavailable or recording could not start.";
}

export function playbackErrorDetails(error) {
  if (error instanceof DOMException && error.name === "NotAllowedError") {
    return {
      needsUserGesture: true,
      message: "Automatic audio playback was blocked. Select Play spoken reply to try again.",
    };
  }
  if (error instanceof DOMException && error.name === "NotSupportedError") {
    return {
      needsUserGesture: false,
      message: "This browser cannot play the generated audio format.",
    };
  }
  return {
    needsUserGesture: false,
    message: "Audio playback failed. The text response is still available above.",
  };
}
