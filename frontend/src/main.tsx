import React, { useCallback, useEffect, useReducer, useRef, useState } from "react";
import { createRoot } from "react-dom/client";
import { GoogleGenAI, InteractionWebRTCTransport } from "@google/genai";
import { microphoneErrorMessage, playbackErrorDetails, responseError } from "./audioErrors.js";
import { audioDataUrl, createAudioUploadForm, recordingToWavBlob } from "./audioPipeline.js";
import { conversationReducer, createConversationState } from "./conversationState.js";
import {
  buildTextMessagePayload,
  createLiveVoiceController,
  DEFAULT_TEXT_VOICE_MODE,
  fetchLiveStatus,
  liveErrorMessage,
  type LiveCallStatus,
  type LiveEndedEvent,
  type LiveTranscriptEvent,
  type LiveVoiceController,
} from "./liveVoice.js";
import { isComposerBusy, runStreamedTurn, statusAfterStream, streamErrorMessage, textResponseError, tryAcquireFlag } from "./streaming.js";
import { createAudioPlayback, resolveVoiceOutputFailure } from "./voicePlayback.js";
import "./styles.css";

const LIVE_DISABLED_NOTICE =
  "Live voice is not enabled on the server. You can still use the classic microphone or text.";

type Status =
  | "connecting"
  | "ready"
  | "listening"
  | "processing"
  | "thinking"
  | "generating"
  | "speaking"
  | "interrupted"
  | "reconnecting"
  | "ended"
  | "error";

type AudioQueueItem = {
  url: string;
  turn: number;
};

const API_URL = (import.meta.env.VITE_API_URL || "http://127.0.0.1:8000").replace(/\/$/, "");

function statusLabel(status: Status): string {
  switch (status) {
    case "connecting": return "Connecting...";
    case "ready": return "Ready";
    case "listening": return "Listening...";
    case "processing": return "Processing audio...";
    case "thinking": return "Thinking...";
    case "generating": return "Preparing voice...";
    case "speaking": return "Speaking...";
    case "interrupted": return "Interrupted";
    case "reconnecting": return "Reconnecting...";
    case "ended": return "Call ended";
    case "error": return "Needs attention";
  }
}

function liveStatusToStatus(status: LiveCallStatus): Status | null {
  switch (status) {
    case "connecting": return "connecting";
    case "listening": return "listening";
    case "thinking": return "thinking";
    case "speaking": return "speaking";
    case "interrupted": return "interrupted";
    case "reconnecting": return "reconnecting";
    case "ended": return "ended";
    case "error": return "error";
    default: return null;
  }
}

function defaultGreeting(language: "en" | "hi"): string {
  return language === "hi"
    ? "नमस्ते! द पाम ग्रोव रिज़ॉर्ट में आपका स्वागत है। मैं आज आपकी कैसे मदद कर सकती हूँ?"
    : "Good afternoon! Welcome to The Palm Grove Resort. How may I assist you today?";
}

function App() {
  const [sessionId, setSessionId] = useState("");
  const [language, setLanguage] = useState<"en" | "hi">("en");
  // The greeting is created exactly once; streamed assistant text always goes
  // into a new turn-scoped bubble through the pure conversation reducer.
  const [conversation, dispatch] = useReducer(
    conversationReducer,
    defaultGreeting("en"),
    createConversationState,
  );
  const messages = conversation.messages;
  const liveNotice = conversation.liveNotice;
  const [status, setStatus] = useState<Status>("connecting");
  const [text, setText] = useState("");
  const [recording, setRecording] = useState(false);
  const [voiceMode, setVoiceMode] = useState(DEFAULT_TEXT_VOICE_MODE);
  const [manualPlaybackRequired, setManualPlaybackRequired] = useState(false);
  const [connectionError, setConnectionError] = useState(false);
  const [liveStatus, setLiveStatus] = useState({
    enabled: false,
    provider_configured: false,
    transport: "webrtc",
    model: "gemini-live-1",
  });
  const [liveActive, setLiveActive] = useState(false);
  const [liveFallback, setLiveFallback] = useState(false);

  const recorderRef = useRef<MediaRecorder | null>(null);
  const streamRef = useRef<MediaStream | null>(null);
  const chunksRef = useRef<Blob[]>([]);
  const audioRef = useRef<HTMLAudioElement | null>(null);
  const audioQueueRef = useRef<AudioQueueItem[]>([]);
  const isPlayingQueueRef = useRef(false);
  const lastAudioUrlRef = useRef<string | null>(null);
  const requestRef = useRef<AbortController | null>(null);
  const turnRef = useRef(0);
  const voiceBusyRef = useRef(false);
  const textBusyRef = useRef(false);
  const discardRecordingRef = useRef(false);
  const voiceModeRef = useRef(DEFAULT_TEXT_VOICE_MODE);
  const messagesEndRef = useRef<HTMLDivElement | null>(null);
  const firstPlaybackLoggedRef = useRef<number | null>(null);
  const turnStopTimeRef = useRef<number | null>(null);
  const lastFailedTextRef = useRef<string>("");
  const liveControllerRef = useRef<LiveVoiceController | null>(null);
  const liveActiveRef = useRef(false);
  const liveAudioRef = useRef<HTMLAudioElement | null>(null);
  const sessionRequestRef = useRef(0);

  useEffect(() => {
    messagesEndRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [messages]);

  useEffect(() => {
    let cancelled = false;
    fetchLiveStatus({ apiUrl: API_URL })
      .then((status) => {
        if (!cancelled) setLiveStatus(status as typeof liveStatus);
      })
      .catch(() => {
        // If status is unavailable the classic voice path stays available.
      });
    return () => {
      cancelled = true;
    };
  }, []);

  const stopAudioQueue = useCallback(() => {
    audioQueueRef.current = [];
    isPlayingQueueRef.current = false;
    if (audioRef.current) {
      audioRef.current.onended = null;
      audioRef.current.onerror = null;
      audioRef.current.onplay = null;
      audioRef.current.pause();
      audioRef.current.currentTime = 0;
    }
    setManualPlaybackRequired(false);
    window.speechSynthesis?.cancel();
  }, []);

  const startSession = useCallback(async (lang: "en" | "hi", resetMessages = false) => {
    const requestId = ++sessionRequestRef.current;
    setStatus("connecting");
    setConnectionError(false);
    try {
      const response = await fetch(`${API_URL}/api/conversations/start`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ language: lang }),
      });
      if (!response.ok) {
        throw new Error(await responseError(response, "Could not start the conversation."));
      }
      const data = await response.json();
      // A slow earlier start request (for example StrictMode's extra effect
      // run in development) must never overwrite the newer session id.
      if (requestId !== sessionRequestRef.current) return;
      setSessionId(data.session_id);
      setConnectionError(false);
      setStatus("ready");
      if (resetMessages) {
        dispatch({ type: "reset", greeting: data.response || defaultGreeting(lang) });
      }
    } catch {
      if (requestId !== sessionRequestRef.current) return;
      setConnectionError(true);
      setStatus("error");
      dispatch({
        type: "assistant_error",
        content: "Could not connect to the voice service. The server may be waking up - please retry.",
      });
    }
  }, []);

  useEffect(() => {
    startSession("en", false);
    return () => {
      sessionRequestRef.current += 1;
      turnRef.current += 1;
      requestRef.current?.abort();
      streamRef.current?.getTracks().forEach((track) => track.stop());
      stopAudioQueue();
      const live = liveControllerRef.current;
      liveControllerRef.current = null;
      liveActiveRef.current = false;
      if (live) void live.endCall().catch(() => undefined);
    };
  }, [startSession, stopAudioQueue]);

  const playNextInQueue = useCallback((turn: number, streamDoneRef: { current: boolean }) => {
    if (turn !== turnRef.current) {
      audioQueueRef.current = [];
      isPlayingQueueRef.current = false;
      return;
    }
    const next = audioQueueRef.current.shift();
    if (!next) {
      isPlayingQueueRef.current = false;
      if (streamDoneRef.current) {
        setStatus("ready");
      }
      return;
    }
    isPlayingQueueRef.current = true;
    lastAudioUrlRef.current = next.url;

    const audio = createAudioPlayback(next.url, {
      onPlay: () => {
        if (turn !== turnRef.current) return;
        setManualPlaybackRequired(false);
        setStatus("speaking");
        if (turnStopTimeRef.current !== null && firstPlaybackLoggedRef.current !== turn) {
          firstPlaybackLoggedRef.current = turn;
          const latencyMs = Math.round(performance.now() - turnStopTimeRef.current);
          console.debug(`[ResortVoice] time_to_first_audible_playback_ms=${latencyMs}`);
        }
      },
      onEnded: () => {
        if (turn !== turnRef.current) return;
        playNextInQueue(turn, streamDoneRef);
      },
      onError: () => {
        if (turn !== turnRef.current) return;
        setStatus("ready");
        dispatch({
          type: "assistant_error",
          content: "Audio playback failed. The text response is still available above.",
        });
        isPlayingQueueRef.current = false;
      },
      onPlaybackError: (error) => {
        if (turn !== turnRef.current) return;
        if (error instanceof DOMException && error.name === "AbortError") return;
        const details = playbackErrorDetails(error);
        isPlayingQueueRef.current = false;
        setManualPlaybackRequired(details.needsUserGesture);
        setStatus(details.needsUserGesture ? "ready" : "error");
        if (details.needsUserGesture) {
          // Put the item back at the front so the user gesture button plays it immediately.
          audioQueueRef.current.unshift(next);
        }
        dispatch({
          type: "assistant_error",
          isError: !details.needsUserGesture,
          content: `${details.message} The text response is still available above.`,
        });
      },
    });
    audioRef.current = audio;
  }, []);

  const enqueueAudio = useCallback(
    (
      payload: { audio_base64: string; mime_type?: string },
      turn: number,
      streamDoneRef: { current: boolean },
      allowed: boolean,
    ) => {
      if (!allowed || turn !== turnRef.current) return false;
      try {
        const url = audioDataUrl(payload);
        audioQueueRef.current.push({ url, turn });
        if (!isPlayingQueueRef.current) {
          playNextInQueue(turn, streamDoneRef);
        }
        return true;
      } catch (error) {
        console.debug("[ResortVoice] skipped invalid audio chunk", error);
        return false;
      }
    },
    [playNextInQueue],
  );

  function createStreamEventHandlers(
    turn: number,
    options: {
      onTranscript?: (transcript: string) => void;
      streamDoneRef: { current: boolean };
      retryableErrors?: boolean;
      allowAudio?: boolean;
      expectAudio?: boolean;
      language?: "en" | "hi";
    },
  ) {
    const retryable = Boolean(options.retryableErrors);
    const audioAllowed = options.allowAudio ?? voiceModeRef.current;
    const expectAudio = options.expectAudio ?? audioAllowed;
    const turnLanguage = options.language ?? language;
    const turnState: {
      text: string;
      audioReceived: boolean;
      audioError: { category: string; detail: string } | null;
      streamError: boolean;
      voiceResolved: boolean;
    } = {
      text: "",
      audioReceived: false,
      audioError: null,
      streamError: false,
      voiceResolved: false,
    };
    let firstText = true;

    const appendAssistantText = (delta: string) => {
      if (!delta || turn !== turnRef.current) return;
      if (firstText && turnStopTimeRef.current !== null) {
        firstText = false;
        console.debug(
          `[ResortVoice] time_to_first_text_ms=${Math.round(performance.now() - turnStopTimeRef.current)}`,
        );
      }
      turnState.text += delta;
      dispatch({ type: "assistant_delta", turnId: turn, delta });
    };

    const resolveVoiceOutput = () => {
      if (!expectAudio || turnState.streamError || turnState.voiceResolved) return;
      const failure =
        turnState.audioError ||
        (!turnState.audioReceived ? { category: "missing_audio", detail: "" } : null);
      const spokenText = turnState.text.trim();
      if (!failure || !spokenText) return;
      turnState.voiceResolved = true;
      const { fallback, notice } = resolveVoiceOutputFailure({
        failure,
        text: spokenText,
        language: turnLanguage,
        canFallback: !turnState.audioReceived,
      });
      console.debug(
        `[ResortVoice] voice_output_failed category=${failure.category} fallback_spoken=${fallback.spoken} turn=${turn}`,
      );
      dispatch({ type: "assistant_error", content: notice });
    };

    const onEvent = (event: any) => {
      if (!event || typeof event !== "object" || turn !== turnRef.current) return;
      if (event.type === "transcript" && options.onTranscript) {
        options.onTranscript(String(event.transcript || ""));
        setStatus("thinking");
        if (turnStopTimeRef.current !== null) {
          console.debug(
            `[ResortVoice] time_to_transcript_ms=${Math.round(performance.now() - turnStopTimeRef.current)}`,
          );
        }
      } else if (event.type === "text") {
        appendAssistantText(String(event.text || ""));
      } else if (event.type === "audio") {
        if (enqueueAudio(event, turn, options.streamDoneRef, audioAllowed)) {
          turnState.audioReceived = true;
        }
      } else if (event.type === "audio_error") {
        turnState.audioError = {
          category: typeof event.category === "string" ? event.category : "provider_error",
          detail: typeof event.detail === "string" ? event.detail : "",
        };
        console.debug(`[ResortVoice] audio_error category=${turnState.audioError.category}`);
      } else if (event.type === "done") {
        options.streamDoneRef.current = true;
        dispatch({ type: "assistant_done", turnId: turn });
        resolveVoiceOutput();
        if (event.timings_ms) {
          console.debug("[ResortVoice] server_timings_ms", event.timings_ms);
        }
      }
    };

    const onErrorEvent = (event: any) => {
      if (turn !== turnRef.current) return;
      turnState.streamError = true;
      const detail =
        (typeof event?.detail === "string" && event.detail.trim()) ||
        (typeof event?.message === "string" && event.message.trim()) ||
        "I am sorry, the online assistant is temporarily unavailable. Please try again or ask our front desk.";
      dispatch({
        type: "assistant_error",
        turnId: turn,
        retryable,
        content: detail,
      });
    };

    const onError = (error: unknown) => {
      if (turn !== turnRef.current) return;
      turnState.streamError = true;
      dispatch({
        type: "assistant_error",
        turnId: turn,
        retryable,
        content: streamErrorMessage(error),
      });
    };

    return { onEvent, onErrorEvent, onError };
  }

  const setLiveController = useCallback((controller: LiveVoiceController | null) => {
    liveControllerRef.current = controller;
    const active = Boolean(controller && controller.isActive());
    liveActiveRef.current = active;
    setLiveActive(active);
  }, []);

  const clearLiveController = useCallback(async (options?: { end?: boolean }) => {
    const controller = liveControllerRef.current;
    liveControllerRef.current = null;
    liveActiveRef.current = false;
    setLiveActive(false);
    if (options?.end && controller) {
      try { await controller.endCall(); } catch { /* cleanup is best effort */ }
    }
  }, []);

  const handleLiveTranscript = useCallback((event: LiveTranscriptEvent) => {
    dispatch({
      type: "transcript",
      transcriptId: event.transcript_id,
      role: event.role,
      content: event.content,
      final: event.final,
    });
  }, []);

  const handleLiveStatus = useCallback((next: LiveCallStatus) => {
    const mapped = liveStatusToStatus(next);
    if (mapped) setStatus(mapped);
    if (next === "ended" || next === "error" || next === "idle") {
      liveActiveRef.current = false;
      setLiveActive(false);
      liveControllerRef.current = null;
    }
  }, []);

  const endLiveCall = useCallback(async () => {
    const controller = liveControllerRef.current;
    if (!controller) {
      liveActiveRef.current = false;
      setLiveActive(false);
      setStatus("ready");
      return;
    }
    await clearLiveController({ end: true });
    setStatus("ended");
  }, [clearLiveController]);

  const startLiveCall = useCallback(async () => {
    if (!sessionId || liveActiveRef.current || voiceBusyRef.current || textBusyRef.current || recording) return;
    if (!liveStatus.enabled) {
      // Live voice status is a non-blocking notice, never a conversation turn.
      dispatch({ type: "live_notice", message: LIVE_DISABLED_NOTICE });
      return;
    }
    dispatch({ type: "clear_live_notice" });
    stopAudioQueue();
    requestRef.current?.abort();
    requestRef.current = null;
    setConnectionError(false);
    setManualPlaybackRequired(false);

    const audioElement = liveAudioRef.current || new Audio();
    audioElement.autoplay = true;
    audioElement.setAttribute?.("playsinline", "");
    liveAudioRef.current = audioElement;

    const controller = createLiveVoiceController({
      apiUrl: API_URL,
      fetchImpl: globalThis.fetch.bind(globalThis),
      sdkFactory: ({ apiKey, apiVersion }) => new GoogleGenAI({ apiKey, apiVersion } as any),
      transportFactory: (options) => new InteractionWebRTCTransport(options as any),
      getUserMedia: (constraints) => navigator.mediaDevices.getUserMedia(constraints),
      audioElement,
      onStatus: handleLiveStatus,
      onTranscript: handleLiveTranscript,
      onError: (message) => {
        dispatch({ type: "live_notice", message: String(message || "") });
      },
      onNotice: (message) => {
        dispatch({ type: "live_notice", message: String(message || "") });
      },
      onEnded: (event) => {
        liveActiveRef.current = false;
        setLiveActive(false);
        if (liveControllerRef.current === controller) liveControllerRef.current = null;
        if (event.message) {
          dispatch({ type: "live_notice", message: String(event.message) });
        }
        if (event.error) {
          setStatus("error");
          setLiveFallback(true);
        } else {
          setStatus("ended");
        }
      },
    });

    setLiveController(controller);
    try {
      await controller.start({ sessionId, language });
    } catch (error) {
      if (liveControllerRef.current === controller) {
        liveControllerRef.current = null;
        liveActiveRef.current = false;
        setLiveActive(false);
      }
      setStatus("error");
      dispatch({ type: "live_notice", message: liveErrorMessage(error) });
    }
  }, [sessionId, recording, liveStatus.enabled, stopAudioQueue, handleLiveStatus, handleLiveTranscript, setLiveController, language]);

  async function sendMessage(
    value: string,
    options: { appendUser?: boolean; replaceRetryableError?: boolean } = {},
  ) {
    const trimmed = value.trim();
    if (
      !trimmed ||
      !sessionId ||
      voiceBusyRef.current ||
      recording ||
      liveActiveRef.current ||
      status === "connecting"
    ) {
      return;
    }
    // Synchronous single-flight lock: a double click, double Enter, or a
    // duplicate event in the same tick still creates only one request and one
    // user message.
    if (!tryAcquireFlag(textBusyRef)) return;
    lastFailedTextRef.current = "";
    stopAudioQueue();
    requestRef.current?.abort();
    const controller = new AbortController();
    requestRef.current = controller;
    const turn = ++turnRef.current;
    turnStopTimeRef.current = performance.now();
    const streamDoneRef = { current: false };
    const handlers = createStreamEventHandlers(turn, {
      streamDoneRef,
      retryableErrors: true,
      allowAudio: voiceModeRef.current,
      expectAudio: voiceModeRef.current,
      language,
    });
    let streamFailed = false;

    if (options.replaceRetryableError) {
      dispatch({ type: "clear_retryable_error" });
    }
    if (options.appendUser !== false) {
      dispatch({ type: "user_message", content: trimmed });
    }
    setStatus("thinking");
    setText("");
    console.debug(`[ResortVoice] text_turn_start turn=${turn}`);

    try {
      const outcome = await runStreamedTurn({
        perform: async (signal) => {
          const fetchStarted = performance.now();
          const response = await fetch(`${API_URL}/api/conversations/message/stream`, {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify(
              buildTextMessagePayload({
                sessionId,
                message: trimmed,
                language,
                voiceMode: voiceModeRef.current,
              }),
            ),
            signal,
          });
          console.debug(
            `[ResortVoice] text_response_headers_ms=${Math.round(performance.now() - fetchStarted)} status=${response.status}`,
          );
          if (!response.ok) {
            throw new Error(
              await textResponseError(response, "The receptionist could not process your request."),
            );
          }
          return response;
        },
        onEvent: handlers.onEvent,
        onErrorEvent: handlers.onErrorEvent,
        onError: handlers.onError,
        signal: controller.signal,
        isActive: () => turn === turnRef.current,
      });
      streamFailed = !outcome.ok && !outcome.aborted;
    } finally {
      if (requestRef.current === controller) {
        requestRef.current = null;
        textBusyRef.current = false;
        const nextStatus = statusAfterStream({
          turnActive: turn === turnRef.current,
          failed: streamFailed,
          playingAudio: isPlayingQueueRef.current,
        });
        if (nextStatus) setStatus(nextStatus);
        lastFailedTextRef.current = streamFailed ? trimmed : "";
        if (turnStopTimeRef.current !== null) {
          console.debug(
            `[ResortVoice] text_turn_total_visible_ms=${Math.round(performance.now() - turnStopTimeRef.current)} failed=${streamFailed}`,
          );
        }
      }
    }
  }

  function replayResponse() {
    const turn = turnRef.current;
    const streamDoneRef = { current: true };
    if (audioQueueRef.current.length > 0) {
      playNextInQueue(turn, streamDoneRef);
      return;
    }
    if (lastAudioUrlRef.current) {
      audioQueueRef.current.push({ url: lastAudioUrlRef.current, turn });
      playNextInQueue(turn, streamDoneRef);
    }
  }

  function stopPlayback() {
    if (liveActiveRef.current) {
      liveControllerRef.current?.stopPlayback();
      return;
    }
    turnRef.current += 1;
    requestRef.current?.abort();
    requestRef.current = null;
    textBusyRef.current = false;
    voiceBusyRef.current = false;
    stopAudioQueue();
    setStatus("ready");
  }

  function toggleVoiceMode() {
    const enabled = !voiceModeRef.current;
    voiceModeRef.current = enabled;
    setVoiceMode(enabled);
    if (!enabled && (status === "generating" || status === "speaking")) {
      stopPlayback();
    }
  }

  async function toggleRecording() {
    if (recording) {
      turnStopTimeRef.current = performance.now();
      recorderRef.current?.stop();
      setRecording(false);
      setStatus("processing");
      return;
    }
    if (voiceBusyRef.current || textBusyRef.current || liveActiveRef.current || status === "connecting") return;
    stopAudioQueue();
    requestRef.current?.abort();
    voiceBusyRef.current = true;
    let stream: MediaStream | null = null;
    try {
      if (!navigator.mediaDevices?.getUserMedia || typeof MediaRecorder === "undefined") {
        throw new Error("Microphone recording is not supported in this browser or connection.");
      }
      stream = await navigator.mediaDevices.getUserMedia({ audio: true });
      streamRef.current = stream;
      const mimeType = ["audio/webm;codecs=opus", "audio/webm", "audio/mp4"]
        .find((candidate) => MediaRecorder.isTypeSupported(candidate));
      const recorder = new MediaRecorder(stream, mimeType ? { mimeType } : undefined);
      chunksRef.current = [];
      recorder.ondataavailable = (event) => {
        if (event.data.size) chunksRef.current.push(event.data);
      };
      recorder.onerror = () => {
        discardRecordingRef.current = true;
        stream?.getTracks().forEach((track) => track.stop());
        streamRef.current = null;
        voiceBusyRef.current = false;
        setRecording(false);
        setStatus("error");
        dispatch({
          type: "assistant_error",
          content: "The microphone recording failed. Please try again or use text input.",
        });
      };
      recorder.onstop = async () => {
        const turn = ++turnRef.current;
        const streamDoneRef = { current: false };
        stream?.getTracks().forEach((track) => track.stop());
        streamRef.current = null;
        if (discardRecordingRef.current) {
          discardRecordingRef.current = false;
          voiceBusyRef.current = false;
          return;
        }
        if (!sessionId) {
          voiceBusyRef.current = false;
          setStatus("error");
          dispatch({
            type: "assistant_error",
            content: "The conversation is not connected yet. Please wait and try again.",
          });
          return;
        }
        const recordingType =
          recorder.mimeType ||
          chunksRef.current.find((chunk) => chunk.type)?.type ||
          "audio/webm";
        const rawBlob = new Blob(chunksRef.current, { type: recordingType });
        let form: FormData;
        try {
          const wavBlob = await recordingToWavBlob(rawBlob);
          const wavReadyMs = turnStopTimeRef.current !== null ? Math.round(performance.now() - turnStopTimeRef.current) : null;
          console.debug(`[ResortVoice] browser_recording_to_wav_ms=${wavReadyMs} bytes=${wavBlob.size}`);
          // The classic recorded-voice route always enables spoken replies.
          // The text voice toggle only affects text-only turns.
          form = createAudioUploadForm(sessionId, language, wavBlob, "audio/wav", {
            voiceMode: true,
          });
        } catch (error) {
          if (turn === turnRef.current) {
            voiceBusyRef.current = false;
            setStatus("error");
            dispatch({
              type: "assistant_error",
              content: error instanceof Error ? error.message : "The recording could not be prepared for upload.",
            });
          }
          return;
        }
        if (turn !== turnRef.current) {
          voiceBusyRef.current = false;
          return;
        }
        const controller = new AbortController();
        requestRef.current = controller;
        setStatus("processing");
        const handlers = createStreamEventHandlers(turn, {
          streamDoneRef,
          allowAudio: true,
          expectAudio: true,
          language,
          onTranscript: (transcript) => {
            dispatch({ type: "user_message", content: transcript });
          },
        });
        let streamFailed = false;
        try {
          const outcome = await runStreamedTurn({
            perform: async (signal) => {
              const response = await fetch(`${API_URL}/api/conversations/audio/stream`, {
                method: "POST",
                body: form,
                signal,
              });
              if (!response.ok) {
                throw new Error(
                  await responseError(
                    response,
                    "The voice assistant could not complete your request.",
                  ),
                );
              }
              return response;
            },
            onEvent: handlers.onEvent,
            onErrorEvent: handlers.onErrorEvent,
            onError: handlers.onError,
            signal: controller.signal,
            isActive: () => turn === turnRef.current,
          });
          streamFailed = !outcome.ok && !outcome.aborted;
        } finally {
          if (requestRef.current === controller) {
            requestRef.current = null;
            voiceBusyRef.current = false;
            const nextStatus = statusAfterStream({
              turnActive: turn === turnRef.current,
              failed: streamFailed,
              playingAudio: isPlayingQueueRef.current,
            });
            if (nextStatus) setStatus(nextStatus);
            if (turnStopTimeRef.current !== null) {
              console.debug(
                `[ResortVoice] voice_turn_total_visible_ms=${Math.round(performance.now() - turnStopTimeRef.current)} failed=${streamFailed}`,
              );
            }
          }
        }
      };
      recorder.start();
      recorderRef.current = recorder;
      setRecording(true);
      setStatus("listening");
    } catch (error) {
      stream?.getTracks().forEach((track) => track.stop());
      streamRef.current = null;
      voiceBusyRef.current = false;
      setStatus("error");
      const message = microphoneErrorMessage(error);
      dispatch({
        type: "assistant_error",
        content: `${message} Please use the text input instead if needed.`,
      });
    }
  }

  function endConversation() {
    void clearLiveController({ end: true });
    stopPlayback();
    if (recording) {
      discardRecordingRef.current = true;
      recorderRef.current?.stop();
      setRecording(false);
    }
    voiceBusyRef.current = false;
    textBusyRef.current = false;
    startSession(language, true);
  }

  const isBusy = isComposerBusy(status);

  return (
    <main className="app-shell">
      <header className="brand">
        <div>
          <span className="eyebrow">THE PALM GROVE RESORT</span>
          <h1>ResortVoice <em>AI</em></h1>
        </div>
        <div className="brand-actions">
          <button
            type="button"
            className={`end-button ${voiceMode ? "active-toggle" : ""}`}
            onClick={toggleVoiceMode}
            aria-pressed={voiceMode}
            aria-label={voiceMode ? "Turn voice responses off" : "Turn voice responses on"}
            disabled={liveActive}
            title={liveActive ? "End the live call before changing classic text voice mode" : undefined}
          >
            Voice {voiceMode ? "on" : "off"}
          </button>
          <button
            type="button"
            className={`end-button ${liveActive ? "active-toggle live-toggle" : ""}`}
            onClick={liveActive ? endLiveCall : startLiveCall}
            disabled={status === "connecting" || (!liveActive && (recording || textBusyRef.current || voiceBusyRef.current))}
            aria-pressed={liveActive}
            aria-label={liveActive ? "End live call" : "Start live call"}
            title={
              liveStatus.enabled
                ? (liveActive ? "End the live Gemini voice call" : "Start a live Gemini voice call")
                : "Live Gemini voice is not enabled on the server"
            }
          >
            {liveActive ? "End live call" : "Start live call"}
          </button>
          <button type="button" className="end-button" onClick={stopPlayback}>
            Stop audio
          </button>
          <button type="button" className="end-button" onClick={endConversation}>
            New conversation
          </button>
        </div>
      </header>

      <section className="conversation" aria-label="Hotel receptionist conversation">
        <div className="conversation-header">
          <div className="status-group" role="status" aria-live="polite">
            <span className={`status-dot ${status}`} />
            <span className="status-label">{statusLabel(status)}</span>
          </div>
          <select
            aria-label="Conversation language"
            value={language}
            onChange={(event) => setLanguage(event.target.value as "en" | "hi")}
          >
            <option value="en">English</option>
            <option value="hi">Hindi</option>
          </select>
        </div>

        <div className="messages" aria-live="polite">
          {messages.map((message, index) => (
            <div className={`message ${message.role} ${message.isError ? "error" : ""}`} key={index}>
              <div className="avatar" aria-hidden="true">{message.role === "assistant" ? "R" : "G"}</div>
              <div className="message-body">
                <p>{message.content}</p>
                {message.isError && connectionError && index === messages.length - 1 && (
                  <button
                    type="button"
                    className="retry-button"
                    onClick={() => startSession(language, false)}
                  >
                    Retry connection
                  </button>
                )}
                {message.isError && message.retryable && !connectionError && index === messages.length - 1 && lastFailedTextRef.current && (
                  <button
                    type="button"
                    className="retry-button"
                    onClick={() =>
                      sendMessage(lastFailedTextRef.current, {
                        appendUser: false,
                        replaceRetryableError: true,
                      })
                    }
                  >
                    Retry message
                  </button>
                )}
              </div>
            </div>
          ))}
          <div ref={messagesEndRef} />
        </div>

        {liveActive && (
          <div className="live-call-banner" role="status" aria-live="polite">
            <div>
              <strong>Live call active</strong>
              <p>Speak naturally. The receptionist can hear you and may be interrupted.</p>
            </div>
            <button type="button" className="end-button live-stop" onClick={endLiveCall}>
              End call
            </button>
          </div>
        )}
        {liveNotice ? (
          <p className="live-call-note" role="status" aria-live="polite">{liveNotice}</p>
        ) : !liveStatus.enabled && !liveFallback ? (
          <p className="live-call-note" role="status">Live Gemini voice is off on the server. The classic microphone and text chat still work.</p>
        ) : liveFallback ? (
          <p className="live-call-note" role="status">Live voice is unavailable right now. Use the classic microphone or continue by text.</p>
        ) : null}
        <form
          className="composer"
          onSubmit={(event) => {
            event.preventDefault();
            sendMessage(text);
          }}
        >
          {manualPlaybackRequired && (
            <button type="button" className="play-audio" onClick={replayResponse}>
              Play reply
            </button>
          )}
          <button
            type="button"
            className={`mic ${recording ? "active" : ""}`}
            onClick={toggleRecording}
            disabled={!sessionId || textBusyRef.current || status === "connecting" || liveActive}
            aria-pressed={recording}
            aria-label={recording ? "Stop recording" : "Start voice recording"}
            title={recording ? "Stop recording" : "Speak to the receptionist"}
          >
            <span>{recording ? "Stop" : "Mic"}</span>
          </button>
          <input
            value={text}
            onChange={(event) => setText(event.target.value)}
            disabled={recording || status === "connecting" || liveActive}
            placeholder={
              liveActive
                ? "Live call active... speak naturally or end the call to type"
                : recording
                ? "Listening... tap stop when done"
                : status === "connecting"
                  ? "Connecting to receptionist..."
                  : "Type a message or tap the microphone"
            }
          />
          <button
            type="submit"
            className="send"
            disabled={!text.trim() || !sessionId || isBusy || recording || liveActive}
          >
            Send
          </button>
        </form>
      </section>
    </main>
  );
}

createRoot(document.getElementById("root")!).render(
  <React.StrictMode><App /></React.StrictMode>,
);
