import React, { useEffect, useRef, useState } from "react";
import { createRoot } from "react-dom/client";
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
  const recorderRef = useRef<MediaRecorder | null>(null);
  const chunksRef = useRef<Blob[]>([]);
  const audioRef = useRef<HTMLAudioElement | null>(null);
  const turnRef = useRef(0);

  useEffect(() => {
    fetch(`${API_URL}/api/conversations/start`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ language }),
    })
      .then((r) => r.json())
      .then((data) => setSessionId(data.session_id));
  }, []);

  async function sendMessage(value: string) {
    if (!value.trim() || !sessionId) return;
    const turn = ++turnRef.current;
    setMessages((old) => [...old, { role: "user", content: value.trim() }]);
    setStatus("processing");
    setText("");
    try {
      const response = await fetch(`${API_URL}/api/conversations/message`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ session_id: sessionId, message: value.trim(), language }),
      });
      if (!response.ok) throw new Error("The receptionist could not process your request.");
      const data = await response.json();
      if (turn !== turnRef.current) return;
      setMessages((old) => [...old, { role: "assistant", content: data.response }]);
      await playResponse(data.response, turn);
    } catch (error) {
      setStatus("error");
      setMessages((old) => [...old, {
        role: "assistant",
        content: error instanceof Error ? error.message : "An unexpected error occurred.",
      }]);
    }
  }

  async function playResponse(responseText: string, turn: number) {
    setStatus("generating");
    try {
      const response = await fetch(`${API_URL}/api/speech/synthesize`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ text: responseText, language }),
      });
      if (!response.ok) {
        setStatus("ready");
        return;
      }
      const data = await response.json();
      if (turn !== turnRef.current) return;
      const audio = new Audio(`data:${data.mime_type || "audio/wav"};base64,${data.audio_base64}`);
      audioRef.current = audio;
      audio.onplay = () => setStatus("speaking");
      audio.onended = () => setStatus("ready");
      audio.onerror = () => setStatus("error");
      await audio.play();
    } catch {
      setStatus("ready");
    }
  }

  function stopPlayback() {
    turnRef.current += 1;
    if (audioRef.current) {
      audioRef.current.pause();
      audioRef.current.currentTime = 0;
    }
    window.speechSynthesis?.cancel();
    setStatus("ready");
  }

  async function toggleRecording() {
    if (recording) {
      recorderRef.current?.stop();
      setRecording(false);
      setStatus("processing");
      return;
    }
    try {
      const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
      const recorder = new MediaRecorder(stream);
      chunksRef.current = [];
      recorder.ondataavailable = (event) => {
        if (event.data.size) chunksRef.current.push(event.data);
      };
      recorder.onstop = async () => {
        const turn = ++turnRef.current;
        stream.getTracks().forEach((track) => track.stop());
        const blob = new Blob(chunksRef.current, { type: recorder.mimeType || "audio/webm" });
        const form = new FormData();
        form.append("session_id", sessionId);
        form.append("language", language);
        form.append("audio", blob, "guest-recording.webm");
        setStatus("processing");
        try {
          const response = await fetch(`${API_URL}/api/conversations/audio`, { method: "POST", body: form });
          if (!response.ok) throw new Error("The recording could not be transcribed.");
          const data = await response.json();
          setMessages((old) => [
            ...old,
            { role: "user", content: data.transcript },
            { role: "assistant", content: data.response },
          ]);
          await playResponse(data.response, turn);
        } catch (error) {
          setStatus("error");
          setMessages((old) => [...old, {
            role: "assistant",
            content: error instanceof Error ? error.message : "Audio processing failed.",
          }]);
        }
      };
      recorder.start();
      recorderRef.current = recorder;
      setRecording(true);
      setStatus("listening");
    } catch {
      setStatus("error");
      setMessages((old) => [...old, {
        role: "assistant",
        content: "Microphone access is unavailable. Please use the text input instead.",
      }]);
    }
  }

  function endConversation() {
    stopPlayback();
    if (recording) recorderRef.current?.stop();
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
          <button className="end-button" onClick={stopPlayback}>Stop audio</button>
          <button className="end-button" onClick={endConversation}>End conversation</button>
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
