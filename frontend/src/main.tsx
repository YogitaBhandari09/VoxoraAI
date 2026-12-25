import React, { useCallback, useEffect, useRef, useState } from "react";
import { createRoot } from "react-dom/client";
import { microphoneErrorMessage, playbackErrorDetails, responseError } from "./audioErrors.js";
import { audioDataUrl, createAudioUploadForm, recordingToWavBlob } from "./audioPipeline.js";
import { isComposerBusy, runStreamedTurn, statusAfterStream, streamErrorMessage } from "./streaming.js";
import "./styles.css";

type Message = {
  role: "assistant" | "user";
  content: string;
  isError?: boolean;
};

type Status =
  | "connecting"
  | "ready"
  | "listening"
  | "processing"
  | "thinking"
  | "generating"
  | "speaking"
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
    case "error": return "Needs attention";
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
  const [messages, setMessages] = useState<Message[]>([
    { role: "assistant", content: defaultGreeting("en") },
  ]);
  const [status, setStatus] = useState<Status>("connecting");
  const [text, setText] = useState("");
  const [recording, setRecording] = useState(false);
  const [voiceMode, setVoiceMode] = useState(true);
  const [manualPlaybackRequired, setManualPlaybackRequired] = useState(false);
  const [connectionError, setConnectionError] = useState(false);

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
  const voiceModeRef = useRef(true);
  const messagesEndRef = useRef<HTMLDivElement | null>(null);
  const firstPlaybackLoggedRef = useRef<number | null>(null);
  const turnStopTimeRef = useRef<number | null>(null);

  useEffect(() => {
    messagesEndRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [messages]);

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
      setSessionId(data.session_id);
      setConnectionError(false);
      setStatus("ready");
      if (resetMessages) {
        setMessages([{ role: "assistant", content: data.response || defaultGreeting(lang) }]);
      }
    } catch {
      setConnectionError(true);
      setStatus("error");
      setMessages((old) => [
        ...old,
        {
          role: "assistant",
          isError: true,
          content: "Could not connect to the voice service. The server may be waking up — please retry.",
        },
      ]);
    }
  }, []);

  useEffect(() => {
    startSession("en", false);
    return () => {
      turnRef.current += 1;
      requestRef.current?.abort();
      streamRef.current?.getTracks().forEach((track) => track.stop());
      stopAudioQueue();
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

    const audio = new Audio(next.url);
    audioRef.current = audio;

    audio.onplay = () => {
      if (turn !== turnRef.current) return;
      setManualPlaybackRequired(false);
      setStatus("speaking");
      if (turnStopTimeRef.current !== null && firstPlaybackLoggedRef.current !== turn) {
        firstPlaybackLoggedRef.current = turn;
        const latencyMs = Math.round(performance.now() - turnStopTimeRef.current);
        console.debug(`[ResortVoice] time_to_first_audible_playback_ms=${latencyMs}`);
      }
    };
    audio.onended = () => {
      if (turn !== turnRef.current) return;
      playNextInQueue(turn, streamDoneRef);
    };
    audio.onerror = () => {
      if (turn !== turnRef.current) return;
      setStatus("ready");
      setMessages((old) => [
        ...old,
        {
          role: "assistant",
          isError: true,
          content: "Audio playback failed. The text response is still available above.",
        },
      ]);
      isPlayingQueueRef.current = false;
    };

    audio.play().catch((error) => {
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
      setMessages((old) => [
        ...old,
        {
          role: "assistant",
          isError: !details.needsUserGesture,
          content: `${details.message} The text response is still available above.`,
        },
      ]);
    });
  }, []);

  const enqueueAudio = useCallback(
    (payload: { audio_base64: string; mime_type?: string }, turn: number, streamDoneRef: { current: boolean }) => {
      if (!voiceModeRef.current || turn !== turnRef.current) return;
      try {
        const url = audioDataUrl(payload);
        audioQueueRef.current.push({ url, turn });
        if (!isPlayingQueueRef.current) {
          playNextInQueue(turn, streamDoneRef);
        }
      } catch (error) {
        console.debug("[ResortVoice] skipped invalid audio chunk", error);
      }
    },
    [playNextInQueue],
  );

  function createStreamEventHandlers(
    turn: number,
    options: {
      onTranscript?: (transcript: string) => void;
      streamDoneRef: { current: boolean };
    },
  ) {
    let firstText = true;
    let assistantMessageCreated = false;

    const appendAssistantText = (delta: string) => {
      if (!delta || turn !== turnRef.current) return;
      if (firstText && turnStopTimeRef.current !== null) {
        firstText = false;
        console.debug(
          `[ResortVoice] time_to_first_text_ms=${Math.round(performance.now() - turnStopTimeRef.current)}`,
        );
      }
      setMessages((old) => {
        if (!assistantMessageCreated) {
          assistantMessageCreated = true;
          return [...old, { role: "assistant", content: delta }];
        }
        const next = [...old];
        for (let i = next.length - 1; i >= 0; i -= 1) {
          if (next[i].role === "assistant") {
            next[i] = { ...next[i], content: next[i].content + delta };
            break;
          }
        }
        return next;
      });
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
        enqueueAudio(event, turn, options.streamDoneRef);
      } else if (event.type === "audio_error") {
        console.debug("[ResortVoice] audio chunk error", event.category);
      } else if (event.type === "done") {
        options.streamDoneRef.current = true;
        if (event.timings_ms) {
          console.debug("[ResortVoice] server_timings_ms", event.timings_ms);
        }
      }
    };

    const onErrorEvent = (event: any) => {
      if (turn !== turnRef.current) return;
      const detail =
        (typeof event?.detail === "string" && event.detail.trim()) ||
        (typeof event?.message === "string" && event.message.trim()) ||
        "The assistant is temporarily unavailable. Please try again.";
      setMessages((old) => [
        ...old,
        { role: "assistant", isError: true, content: detail },
      ]);
    };

    const onError = (error: unknown) => {
      if (turn !== turnRef.current) return;
      setMessages((old) => [
        ...old,
        { role: "assistant", isError: true, content: streamErrorMessage(error) },
      ]);
    };

    return { onEvent, onErrorEvent, onError };
  }

  async function sendMessage(value: string) {
    const trimmed = value.trim();
    if (
      !trimmed ||
      !sessionId ||
      voiceBusyRef.current ||
      textBusyRef.current ||
      recording ||
      status === "connecting"
    ) {
      return;
    }
    textBusyRef.current = true;
    stopAudioQueue();
    requestRef.current?.abort();
    const controller = new AbortController();
    requestRef.current = controller;
    const turn = ++turnRef.current;
    turnStopTimeRef.current = performance.now();
    const streamDoneRef = { current: false };
    const handlers = createStreamEventHandlers(turn, { streamDoneRef });
    let streamFailed = false;

    setMessages((old) => [...old, { role: "user", content: trimmed }]);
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
            body: JSON.stringify({
              session_id: sessionId,
              message: trimmed,
              language,
              voice_mode: voiceModeRef.current,
            }),
            signal,
          });
          console.debug(
            `[ResortVoice] text_response_headers_ms=${Math.round(performance.now() - fetchStarted)} status=${response.status}`,
          );
          if (!response.ok) {
            throw new Error(
              await responseError(response, "The receptionist could not process your request."),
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
    if (voiceBusyRef.current || textBusyRef.current || status === "connecting") return;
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
        setMessages((old) => [
          ...old,
          {
            role: "assistant",
            isError: true,
            content: "The microphone recording failed. Please try again or use text input.",
          },
        ]);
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
          setMessages((old) => [
            ...old,
            {
              role: "assistant",
              isError: true,
              content: "The conversation is not connected yet. Please wait and try again.",
            },
          ]);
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
          form = createAudioUploadForm(sessionId, language, wavBlob, "audio/wav");
          form.append("voice_mode", String(voiceModeRef.current));
        } catch (error) {
          if (turn === turnRef.current) {
            voiceBusyRef.current = false;
            setStatus("error");
            setMessages((old) => [
              ...old,
              {
                role: "assistant",
                isError: true,
                content: error instanceof Error ? error.message : "The recording could not be prepared for upload.",
              },
            ]);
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
          onTranscript: (transcript) => {
            setMessages((old) => [...old, { role: "user", content: transcript }]);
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
      setMessages((old) => [
        ...old,
        {
          role: "assistant",
          isError: true,
          content: `${message} Please use the text input instead if needed.`,
        },
      ]);
    }
  }

  function endConversation() {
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
          >
            Voice {voiceMode ? "on" : "off"}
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
              </div>
            </div>
          ))}
          <div ref={messagesEndRef} />
        </div>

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
            disabled={!sessionId || textBusyRef.current || status === "connecting"}
            aria-pressed={recording}
            aria-label={recording ? "Stop recording" : "Start voice recording"}
            title={recording ? "Stop recording" : "Speak to the receptionist"}
          >
            <span>{recording ? "■" : "●"}</span>
          </button>
          <input
            value={text}
            onChange={(event) => setText(event.target.value)}
            disabled={recording || status === "connecting"}
            placeholder={
              recording
                ? "Listening... tap stop when done"
                : status === "connecting"
                  ? "Connecting to receptionist..."
                  : "Type a message or tap the microphone"
            }
          />
          <button
            type="submit"
            className="send"
            disabled={!text.trim() || !sessionId || isBusy || recording}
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
