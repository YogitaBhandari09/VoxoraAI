import React, { useEffect, useRef, useState } from "react";
import { createRoot } from "react-dom/client";
import { microphoneErrorMessage, playbackErrorDetails, responseError } from "./audioErrors.js";
import { audioDataUrl, createAudioUploadForm } from "./audioPipeline.js";
import "./styles.css";

type Message = { role: "assistant" | "user"; content: string };
type Status = "ready" | "listening" | "processing" | "generating" | "speaking" | "error";
const API_URL = import.meta.env.VITE_API_URL || "http://127.0.0.1:8000";

function App() {
  const [sessionId, setSessionId] = useState("");
  const [language, setLanguage] = useState<"en" | "hi">("en");
  const [messages, setMessages] = useState<Message[]>([
    { role: "assistant", content: "Good afternoon! Welcome to The Palm Grove Resort. How may I assist you today?" },
  ]);
  const [status, setStatus] = useState<Status>("ready");
  const [text, setText] = useState("");
  const [recording, setRecording] = useState(false);
  const [voiceMode, setVoiceMode] = useState(true);
  const [manualPlaybackRequired, setManualPlaybackRequired] = useState(false);
  const recorderRef = useRef<MediaRecorder | null>(null);
  const chunksRef = useRef<Blob[]>([]);
  const audioRef = useRef<HTMLAudioElement | null>(null);
  const requestRef = useRef<AbortController | null>(null);
  const turnRef = useRef(0);
  const voiceBusyRef = useRef(false);
  const textBusyRef = useRef(false);
  const discardRecordingRef = useRef(false);
  const voiceModeRef = useRef(true);

  useEffect(() => {
    fetch(`${API_URL}/api/conversations/start`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ language }),
    })
      .then(async (response) => {
        if (!response.ok) {
          throw new Error(await responseError(response, "Could not start the conversation."));
        }
        return response.json();
      })
      .then((data) => setSessionId(data.session_id))
      .catch(() => {
        setStatus("error");
        setMessages((old) => [...old, {
          role: "assistant",
          content: "Could not connect to the voice service. Check your connection and try again.",
        }]);
      });
  }, []);

  async function sendMessage(value: string) {
    if (!value.trim() || !sessionId || voiceBusyRef.current || textBusyRef.current ||
      status === "processing" || status === "generating" || status === "listening" ||
      status === "speaking") return;
    textBusyRef.current = true;
    requestRef.current?.abort();
    setManualPlaybackRequired(false);
    const controller = new AbortController();
    requestRef.current = controller;
    const turn = ++turnRef.current;
    setMessages((old) => [
      ...old,
      { role: "user", content: value.trim() },
      { role: "assistant", content: "" },
    ]);
    setStatus("processing");
    setText("");
    try {
      const response = await fetch(`${API_URL}/api/conversations/message/stream`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ session_id: sessionId, message: value.trim(), language }),
        signal: controller.signal,
      });
      if (!response.ok) {
        throw new Error(await responseError(response, "The receptionist could not process your request."));
      }
      if (!response.body) throw new Error("Streaming is unavailable.");
      const reader = response.body.getReader();
      const decoder = new TextDecoder();
      let buffer = "";
      let completed = false;
      let responseText = "";
      while (!completed) {
        const { done, value: chunk } = await reader.read();
        if (done) break;
        buffer += decoder.decode(chunk, { stream: true });
        const lines = buffer.split("\n");
        buffer = lines.pop() || "";
        for (const line of lines) {
          if (!line.trim()) continue;
          const event = JSON.parse(line);
          if (turn !== turnRef.current) continue;
          if (event.type === "text") {
            responseText += event.text;
            setMessages((old) => {
              const next = [...old];
              for (let index = next.length - 1; index >= 0; index -= 1) {
                if (next[index].role === "assistant") {
                  next[index] = { role: "assistant", content: next[index].content + event.text };
                  break;
                }
              }
              return next;
            });
          } else if (event.type === "done") {
            completed = true;
          }
        }
      }
      if (turn === turnRef.current) {
        if (completed && voiceModeRef.current && responseText.trim()) {
          await playResponse(responseText.trim(), turn);
        } else {
          setStatus("ready");
        }
      }
    } catch (error) {
      if (error instanceof DOMException && error.name === "AbortError") return;
      setStatus("error");
      setMessages((old) => [...old, {
        role: "assistant",
        content: error instanceof Error ? error.message : "An unexpected error occurred.",
      }]);
    } finally {
      textBusyRef.current = false;
    }
  }

  async function playResponse(responseText: string, turn: number) {
    setStatus("generating");
    setManualPlaybackRequired(false);
    const controller = new AbortController();
    requestRef.current = controller;
    let playbackAttempted = false;
    let playbackErrorReported = false;
    const reportPlaybackFailure = (message: string, needsUserGesture = false) => {
      if (playbackErrorReported || turn !== turnRef.current) return;
      playbackErrorReported = true;
      setManualPlaybackRequired(needsUserGesture);
      setStatus(needsUserGesture ? "ready" : "error");
      setMessages((old) => [...old, {
        role: "assistant",
        content: `${message} The text response is still available above.`,
      }]);
    };
    try {
      const response = await fetch(`${API_URL}/api/speech/synthesize`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ text: responseText, language }),
        signal: controller.signal,
      });
      if (!response.ok) {
        throw new Error(await responseError(response, "Speech generation is temporarily unavailable."));
      }
      const data = await response.json();
      if (turn !== turnRef.current) return;
      const audio = new Audio(audioDataUrl(data));
      audioRef.current = audio;
      audio.onerror = () => reportPlaybackFailure(
        "Audio playback failed.",
      );
      audio.onplay = () => {
        if (turn !== turnRef.current) return;
        setManualPlaybackRequired(false);
        setStatus("speaking");
      };
      audio.onended = () => {
        if (turn !== turnRef.current) return;
        setManualPlaybackRequired(false);
        setStatus("ready");
      };
      playbackAttempted = true;
      await audio.play();
    } catch (error) {
      if (turn !== turnRef.current) return;
      if (error instanceof DOMException && error.name === "AbortError") return;
      if (playbackAttempted) {
        const details = playbackErrorDetails(error);
        reportPlaybackFailure(details.message, details.needsUserGesture);
      } else {
        const detail = error instanceof TypeError
          ? "Could not reach the speech service."
          : error instanceof Error ? error.message : "Speech generation failed.";
        setStatus("ready");
        setMessages((old) => [...old, {
          role: "assistant",
          content: `I couldn't generate the spoken reply. ${detail} The text response is still available above.`,
        }]);
      }
    }
  }

  async function replayResponse() {
    if (!audioRef.current) return;
    try {
      await audioRef.current.play();
    } catch (error) {
      const details = playbackErrorDetails(error);
      setManualPlaybackRequired(details.needsUserGesture);
      setStatus(details.needsUserGesture ? "ready" : "error");
      setMessages((old) => [...old, {
        role: "assistant",
        content: `${details.message} The text response is still available above.`,
      }]);
    }
  }

  function stopPlayback() {
    turnRef.current += 1;
    requestRef.current?.abort();
    if (audioRef.current) {
      audioRef.current.pause();
      audioRef.current.currentTime = 0;
    }
    setManualPlaybackRequired(false);
    window.speechSynthesis?.cancel();
    setStatus("ready");
  }

  function toggleVoiceMode() {
    const enabled = !voiceModeRef.current;
    voiceModeRef.current = enabled;
    setVoiceMode(enabled);
    if (!enabled) {
      setManualPlaybackRequired(false);
      if (status === "generating" || status === "speaking") stopPlayback();
    }
  }

  async function toggleRecording() {
    if (recording) {
      recorderRef.current?.stop();
      setRecording(false);
      setStatus("processing");
      return;
    }
    if (voiceBusyRef.current || textBusyRef.current ||
      status === "processing" || status === "generating" || status === "speaking") return;
    setManualPlaybackRequired(false);
    voiceBusyRef.current = true;
    let stream: MediaStream | null = null;
    try {
      if (!navigator.mediaDevices?.getUserMedia || typeof MediaRecorder === "undefined") {
        throw new Error("Microphone recording is not supported in this browser or connection.");
      }
      stream = await navigator.mediaDevices.getUserMedia({ audio: true });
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
        voiceBusyRef.current = false;
        setRecording(false);
        setStatus("error");
        setMessages((old) => [...old, {
          role: "assistant",
          content: "The microphone recording failed. Please try again or use text input.",
        }]);
      };
      recorder.onstop = async () => {
        const turn = ++turnRef.current;
        stream?.getTracks().forEach((track) => track.stop());
        if (discardRecordingRef.current) {
          discardRecordingRef.current = false;
          voiceBusyRef.current = false;
          return;
        }
        if (!sessionId) {
          voiceBusyRef.current = false;
          setStatus("error");
          setMessages((old) => [...old, {
            role: "assistant",
            content: "The conversation is not connected yet. Please wait and try again.",
          }]);
          return;
        }
        const recordingType = recorder.mimeType ||
          chunksRef.current.find((chunk) => chunk.type)?.type ||
          "audio/webm";
        const blob = new Blob(chunksRef.current, { type: recordingType });
        let form: FormData;
        try {
          form = createAudioUploadForm(sessionId, language, blob, recordingType);
        } catch (error) {
          voiceBusyRef.current = false;
          setStatus("error");
          setMessages((old) => [...old, {
            role: "assistant",
            content: error instanceof Error ? error.message : "The recording could not be prepared for upload.",
          }]);
          return;
        }
        const controller = new AbortController();
        requestRef.current = controller;
        setStatus("processing");
        try {
          const response = await fetch(`${API_URL}/api/conversations/audio`, {
            method: "POST",
            body: form,
            signal: controller.signal,
          });
          if (!response.ok) {
            throw new Error(await responseError(response, "The voice assistant could not complete your request."));
          }
          const data = await response.json();
          if (turn !== turnRef.current) return;
          setMessages((old) => [
            ...old,
            { role: "user", content: data.transcript },
            { role: "assistant", content: data.response },
          ]);
          if (voiceModeRef.current) await playResponse(data.response, turn);
          else setStatus("ready");
        } catch (error) {
          if (error instanceof DOMException && error.name === "AbortError") return;
          const detail = error instanceof TypeError
            ? "Could not reach the voice service. Check your connection and try again."
            : error instanceof Error ? error.message : "Audio processing failed.";
          setStatus("error");
          setMessages((old) => [...old, {
            role: "assistant",
            content: detail,
          }]);
        } finally {
          voiceBusyRef.current = false;
        }
      };
      recorder.start();
      recorderRef.current = recorder;
      setRecording(true);
      setStatus("listening");
    } catch (error) {
      stream?.getTracks().forEach((track) => track.stop());
      voiceBusyRef.current = false;
      setStatus("error");
      const message = microphoneErrorMessage(error);
      setMessages((old) => [...old, {
        role: "assistant",
        content: `${message} Please use the text input instead if needed.`,
      }]);
    }
  }

  function endConversation() {
    stopPlayback();
    if (recording) {
      discardRecordingRef.current = true;
      recorderRef.current?.stop();
      setRecording(false);
    }
    setMessages([{ role: "assistant", content: "Thank you for visiting The Palm Grove Resort. We look forward to welcoming you." }]);
  }

  return (
    <main className="app-shell">
      <header className="brand">
        <div>
          <span className="eyebrow">THE PALM GROVE RESORT</span>
          <h1>ResortVoice <em>AI</em></h1>
        </div>
        <div>
          <div className="brand-actions">
            <button
              className="end-button"
              onClick={toggleVoiceMode}
              aria-pressed={voiceMode}
              aria-label={voiceMode ? "Turn voice responses off" : "Turn voice responses on"}
            >
              Voice {voiceMode ? "on" : "off"}
            </button>
            <button className="end-button" onClick={stopPlayback}>Stop audio</button>
            <button className="end-button" onClick={endConversation}>End conversation</button>
          </div>
        </div>
      </header>

      <section className="conversation">
        <div className="conversation-header">
          <div>
            <span className={`status-dot ${status}`} />
            <span className="status-label">{status}</span>
          </div>
          <select value={language} onChange={(event) => setLanguage(event.target.value as "en" | "hi")}>
            <option value="en">English</option>
            <option value="hi">Hindi</option>
          </select>
        </div>

        <div className="messages" aria-live="polite">
          {messages.map((message, index) => (
            <div className={`message ${message.role}`} key={index}>
              <div className="avatar">{message.role === "assistant" ? "R" : "G"}</div>
              <p>{message.content}</p>
            </div>
          ))}
        </div>

        <form className="composer" onSubmit={(event) => { event.preventDefault(); sendMessage(text); }}>
          {manualPlaybackRequired && (
            <button type="button" className="play-audio" onClick={replayResponse}>
              Play spoken reply
            </button>
          )}
          <button type="button" className={`mic ${recording ? "active" : ""}`} onClick={toggleRecording} aria-label="Toggle microphone">
            <span>●</span>
          </button>
          <input
            value={text}
            onChange={(event) => setText(event.target.value)}
            placeholder={recording ? "Listening..." : "Type a message or tap the microphone"}
          />
          <button type="submit" className="send">Send</button>
        </form>
      </section>
    </main>
  );
}

createRoot(document.getElementById("root")!).render(<React.StrictMode><App /></React.StrictMode>);
