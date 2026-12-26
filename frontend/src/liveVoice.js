export const DEFAULT_TEXT_VOICE_MODE = false;
export const LIVE_CONNECT_TIMEOUT_MS = 30000;

export function buildTextMessagePayload({ sessionId, message, language, voiceMode = DEFAULT_TEXT_VOICE_MODE }) {
  return {
    session_id: sessionId,
    message,
    language,
    voice_mode: Boolean(voiceMode),
  };
}

export class LiveVoiceError extends Error {
  constructor(message, code = "live_voice_error", status = 0) {
    super(message);
    this.name = "LiveVoiceError";
    this.code = code;
    this.status = status;
  }
}

export function liveErrorMessage(error, fallback = "Live voice could not start. Please try again or use classic voice or text.") {
  if (error instanceof LiveVoiceError) return error.message;
  if (error && typeof error === "object" && typeof error.message === "string" && error.message.trim()) {
    if (error.name === "NotAllowedError") {
      return "Microphone permission was denied. Allow microphone access or use the classic microphone or text input.";
    }
    if (error.name === "NotFoundError") {
      return "No microphone was found. Connect a microphone or use text input.";
    }
    if (error.name === "NotReadableError" || error.name === "AbortError") {
      return "The microphone is busy or unavailable. Close other microphone apps and try again.";
    }
    return error.message;
  }
  return fallback;
}

export async function fetchLiveStatus({ apiUrl, fetchImpl = globalThis.fetch?.bind(globalThis) } = {}) {
  const disabled = { enabled: false, provider_configured: false, transport: "webrtc", model: "gemini-live-1" };
  if (!apiUrl || typeof fetchImpl !== "function") return disabled;
  try {
    const response = await fetchImpl(`${apiUrl}/api/live/status`, { method: "GET" });
    if (!response.ok) return disabled;
    const data = await response.json();
    return {
      ...disabled,
      ...data,
      enabled: data?.enabled === true,
      provider_configured: data?.provider_configured === true,
    };
  } catch {
    return disabled;
  }
}

export function createLiveVoiceController(options) {
  return new LiveVoiceController(options);
}

async function readErrorDetail(response, fallback) {
  try {
    const data = await response.json();
    if (data && typeof data.detail === "string" && data.detail.trim()) return data.detail.trim();
    if (data && typeof data.message === "string" && data.message.trim()) return data.message.trim();
  } catch {
    // Not JSON: keep the caller's safe fallback message.
  }
  if (response?.status === 429) return "Live voice is temporarily rate-limited. Please wait a moment, use classic voice, or continue by text.";
  if (response?.status === 503) return "Live voice is unavailable right now. Please use classic voice or continue by text.";
  if (response?.status === 504) return "Live voice setup timed out. Please try again or use classic voice or text.";
  return fallback;
}

export class LiveVoiceController {
  constructor({
    apiUrl,
    fetchImpl = globalThis.fetch?.bind(globalThis),
    sdkFactory,
    transportFactory,
    getUserMedia = globalThis.navigator?.mediaDevices?.getUserMedia?.bind(globalThis.navigator.mediaDevices),
    audioElement,
    createAudioElement,
    now = () => (globalThis.performance?.now ? globalThis.performance.now() : Date.now()),
    dateNow = () => Date.now(),
    setTimeoutFn = globalThis.setTimeout?.bind(globalThis),
    clearTimeoutFn = globalThis.clearTimeout?.bind(globalThis),
    maxReconnects = 5,
    connectTimeoutMs = LIVE_CONNECT_TIMEOUT_MS,
    onStatus,
    onTranscript,
    onError,
    onNotice,
    onEnded,
  } = {}) {
    this.apiUrl = String(apiUrl || "").replace(/\/$/, "");
    this.fetchImpl = fetchImpl;
    this.sdkFactory = sdkFactory;
    this.transportFactory = transportFactory;
    this.getUserMedia = getUserMedia;
    this.audioElement = audioElement || (typeof createAudioElement === "function" ? createAudioElement() : null);
    this.now = now;
    this.dateNow = dateNow;
    this.setTimeoutFn = setTimeoutFn;
    this.clearTimeoutFn = clearTimeoutFn;
    this.maxReconnects = maxReconnects;
    this.connectTimeoutMs = connectTimeoutMs;
    this.onStatus = onStatus;
    this.onTranscript = onTranscript;
    this.onError = onError;
    this.onNotice = onNotice;
    this.onEnded = onEnded;

    this.ended = true;
    this.status = "idle";
    this.call = null;
    this.apiVersion = "v1beta";
    this.client = null;
    this.transport = null;
    this.session = null;
    this.mediaStream = null;
    this.generation = 0;
    this.reconnectCount = 0;
    this.hasConnectedOnce = false;
    this.reconnectPromise = null;
    this.endPromise = null;
    this.reconnectRequested = false;
    this.timers = { maxDuration: null, tokenExpiry: null };
    this.timersActive = false;

    this.startFlowAt = null;
    this.callStartedAt = null;
    this.connectStartedAt = null;
    this.currentTurnId = null;
    this.turnSeq = 0;
    this.userTurnOpen = false;
    this.turnMetrics = null;
    this.transcripts = new Map();
    this.transcriptSeq = 0;
    this.pendingTranscriptFetches = new Set();
    this.interruptionAt = null;
    this.awaitingPostInterruptionResponse = false;

    this.telemetryQueue = [];
    this.telemetryFlushScheduled = false;
    this.telemetryFlushPromise = null;
    this.telemetryStopped = false;

    this.audioListenersAttached = false;
    this.handleAudioPlaying = this.handleAudioPlaying.bind(this);
  }

  isActive() {
    return !this.ended && Boolean(this.call);
  }

  getCallId() {
    return this.call?.call_id || null;
  }

  async start({ sessionId, language = "en" } = {}) {
    if (!this.ended || this.call) {
      throw new LiveVoiceError("A live call is already active.", "already_active", 409);
    }
    if (!sessionId) {
      throw new LiveVoiceError("Start a conversation before starting a live call.", "missing_session", 400);
    }
    if (typeof this.fetchImpl !== "function") {
      throw new LiveVoiceError("Live voice networking is unavailable in this browser.", "no_fetch", 0);
    }
    this.ended = false;
    this.status = "idle";
    this.call = null;
    this.generation = 0;
    this.reconnectCount = 0;
    this.hasConnectedOnce = false;
    this.reconnectRequested = false;
    this.telemetryQueue = [];
    this.telemetryStopped = false;
    this.startFlowAt = this.now();
    this.currentTurnId = null;
    this.turnSeq = 0;
    this.turnMetrics = null;
    this.transcripts.clear();
    this.pendingTranscriptFetches.clear();
    this.attachAudioListeners();
    this.setStatus("connecting");
    this.emitTelemetry("call_button_click", { status: "connecting", category: "frontend" });

    let data;
    try {
      const response = await this.fetchImpl(`${this.apiUrl}/api/live/calls`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ session_id: sessionId, language }),
      });
      if (!response.ok) {
        const detail = await readErrorDetail(response, "Live voice could not start. Please use classic voice or text.");
        throw new LiveVoiceError(detail, "call_create_failed", response.status);
      }
      data = await response.json();
      if (!data || !data.call_id || !data.call_token || !data.interaction_id || !data.auth_token) {
        throw new LiveVoiceError("The live voice service returned an incomplete response.", "invalid_call_response", 502);
      }
    } catch (error) {
      this.failStart(error);
      throw error instanceof LiveVoiceError ? error : new LiveVoiceError(liveErrorMessage(error), "call_create_failed");
    }

    const created = this.now();
    this.call = {
      call_id: data.call_id,
      call_token: data.call_token,
      interaction_id: data.interaction_id,
      auth_token: data.auth_token,
      expires_at: data.expires_at || null,
      max_call_seconds: Number(data.max_call_seconds) || 3600,
      language: data.language || language,
      session_id: data.session_id || sessionId,
    };
    this.apiVersion = data.api_version || "v1beta";
    this.callStartedAt = created;
    this.scheduleCallTimers();
    this.emitTelemetry("interaction_created", {
      duration_ms: Math.max(0, created - this.startFlowAt),
      category: "backend_tool",
      status: "connected",
    });
    this.emitTelemetry("backend_token_created", {
      duration_ms: Math.max(0, created - this.startFlowAt),
      category: "backend_tool",
      status: "connected",
    });
    this.scheduleTelemetryFlush();

    let stream;
    try {
      if (typeof this.getUserMedia !== "function") {
        throw new LiveVoiceError("Microphone access is not supported in this browser or connection.", "mic_unsupported", 0);
      }
      stream = await this.getUserMedia({
        audio: { echoCancellation: true, noiseSuppression: true, autoGainControl: true },
      });
      const tracks = stream?.getAudioTracks?.() || [];
      if (!stream || tracks.length === 0) {
        throw new LiveVoiceError("No microphone audio track is available. Connect a microphone or use text input.", "mic_missing", 0);
      }
      if (this.ended) {
        stream.getTracks?.().forEach((track) => track.stop?.());
        throw new LiveVoiceError("Live voice was cancelled.", "cancelled", 0);
      }
    } catch (error) {
      if (stream) stream.getTracks?.().forEach((track) => track.stop?.());
      await this.finalizeCall({ reason: "mic_failed", notify: false });
      throw error instanceof LiveVoiceError ? error : new LiveVoiceError(liveErrorMessage(error), "mic_failed");
    }

    this.mediaStream = stream;
    this.attachAudioListeners();
    this.connectStartedAt = this.now();
    try {
      await this.openConnection(++this.generation);
    } catch (error) {
      await this.finalizeCall({ reason: "start_failure", notify: false });
      throw error instanceof LiveVoiceError
        ? error
        : new LiveVoiceError(liveErrorMessage(error, "Could not establish the live voice connection. Please try classic voice or text."), "connect_failed");
    }

    return this.call;
  }

  failStart(error) {
    if (!this.call) {
      this.ended = true;
      this.generation += 1;
      this.clearCallTimers();
      this.detachAudioListeners();
      this.stopAudioPlayback();
      if (this.mediaStream) this.stopMediaTracks();
    }
    this.lastStartError = error;
  }

  async endCall() {
    return this.finalizeCall({ reason: "user", notify: true });
  }

  stopPlayback() {
    if (!this.isActive()) return;
    this.audioElement?.pause?.();
    this.setStatus("interrupted");
    this.emitTelemetry("playback_stopped", { status: "interrupted", category: "playback" });
  }

  finalizeCall({ reason, message, error = false, notify = true } = {}) {
    if (this.endPromise) return this.endPromise;
    this.endPromise = this.finalizeCallInner({ reason, message, error, notify });
    return this.endPromise;
  }

  async finalizeCallInner({ reason, message, error, notify }) {
    const call = this.call;
    const wasActive = !this.ended;
    this.ended = true;
    this.generation += 1;
    this.reconnectRequested = false;
    this.clearCallTimers();
    this.teardownConnection();
    this.stopMediaTracks();
    this.stopAudioPlayback();
    this.detachAudioListeners();
    this.transcripts.clear();

    if (!call) {
      if (notify) this.setStatus("idle");
      return;
    }

    const durationMs = Math.max(0, this.now() - (this.callStartedAt || this.startFlowAt || this.now()));
    this.emitTelemetry("call_duration", { duration_ms: durationMs, status: "ended", category: "frontend" });
    if (this.pendingTranscriptFetches.size) {
      await Promise.allSettled([...this.pendingTranscriptFetches]);
    }
    await this.flushTelemetry();
    this.telemetryStopped = true;

    try {
      await this.fetchImpl(`${this.apiUrl}/api/live/calls/${call.call_id}/end`, {
        method: "POST",
        headers: { "X-Call-Token": call.call_token },
      });
    } catch {
      // Local cleanup already happened; ending backend state is best effort.
    }

    if (notify) {
      if (message && error) this.onError?.(message);
      this.setStatus(error ? "error" : "ended");
      this.onEnded?.({
        reason,
        message: message && !error ? message : undefined,
        error: Boolean(error),
        wasActive,
      });
    }
  }

  async openConnection(gen) {
    this.teardownConnection();
    if (this.ended || gen !== this.generation) {
      throw new LiveVoiceError("Live voice was cancelled.", "cancelled", 0);
    }
    if (typeof this.sdkFactory !== "function" || typeof this.transportFactory !== "function") {
      throw new LiveVoiceError("Live voice is not available in this browser.", "sdk_unavailable", 0);
    }
    const client = this.sdkFactory({ apiKey: this.call.auth_token, apiVersion: this.apiVersion });
    const transport = this.transportFactory({
      mediaStream: this.mediaStream,
      audioElement: this.audioElement,
      onPeerConnection: (peerConnection) => this.configurePeerConnection(peerConnection),
    });
    this.client = client;
    this.transport = transport;
    const connectStarted = this.now();
    let session;
    try {
      session = await client.interactions.connect(
        this.call.interaction_id,
        { transport, api_version: this.apiVersion },
        { timeout_ms: this.connectTimeoutMs },
      );
    } catch (error) {
      try {
        transport?.close?.();
      } catch {
        // Closing the failed transport is best effort.
      }
      if (this.client === client) this.client = null;
      if (this.transport === transport) this.transport = null;
      throw error;
    }
    if (this.ended || gen !== this.generation) {
      try {
        session?.detach?.();
      } catch {
        // Ignore stale session teardown errors.
      }
      try {
        transport?.close?.();
      } catch {
        // Ignore stale transport teardown errors.
      }
      return;
    }
    this.session = session;
    this.configurePeerConnection(transport?.peerConnection || session?.transport?.peerConnection);
    const readyAt = this.now();
    this.emitTelemetry("webrtc_established", {
      duration_ms: Math.max(0, readyAt - connectStarted),
      status: "connected",
      category: "network",
    });
    if (!this.hasConnectedOnce) {
      this.hasConnectedOnce = true;
      this.emitTelemetry("live_session_ready", {
        duration_ms: Math.max(0, readyAt - (this.startFlowAt || readyAt)),
        status: "connected",
        category: "frontend",
      });
      this.emitTelemetry("first_mic_audio", {
        duration_ms: Math.max(0, readyAt - (this.startFlowAt || readyAt)),
        status: "listening",
        category: "frontend",
      });
    }
    this.setStatus("listening");
    this.ensureAudioPlaying();
    this.consumeEvents(gen, session);
  }

  async startReconnect(gen, reason) {
    if (this.ended || gen !== this.generation) return;
    if (this.reconnectPromise) return this.reconnectPromise;
    this.reconnectRequested = false;
    this.teardownConnection();
    this.audioElement?.pause?.();
    this.setStatus("reconnecting");
    if (reason !== "provider_requested") {
      this.emitTelemetry("session_reconnection", { status: "reconnecting", category: "network" });
    }
    const startedAt = this.now();
    this.reconnectPromise = (async () => {
      try {
        this.reconnectCount += 1;
        if (this.reconnectCount > this.maxReconnects) {
          throw new LiveVoiceError("This live call reconnected too many times. Please start a new call.", "reconnect_limit", 429);
        }
        const response = await this.fetchImpl(`${this.apiUrl}/api/live/calls/${this.call.call_id}/reconnect-token`, {
          method: "POST",
          headers: { "X-Call-Token": this.call.call_token },
        });
        if (!response.ok) {
          const detail = await readErrorDetail(response, "Could not reconnect the live call. Please start a new call or use classic voice.");
          throw new LiveVoiceError(detail, "reconnect_failed", response.status);
        }
        const data = await response.json();
        if (this.ended || gen !== this.generation || !data?.auth_token) return;
        this.call.auth_token = data.auth_token;
        if (data.expires_at) this.call.expires_at = data.expires_at;
        if (data.interaction_id) this.call.interaction_id = data.interaction_id;
        this.scheduleTokenExpiry();
        const newGen = ++this.generation;
        await this.openConnection(newGen);
        if (this.ended) return;
        this.emitTelemetry("session_reconnection_complete", {
          duration_ms: Math.max(0, this.now() - startedAt),
          status: "connected",
          category: "network",
        });
      } catch (error) {
        if (!this.ended) {
          const message = liveErrorMessage(error, "The live call disconnected and could not reconnect. Please start a new call or use classic voice.");
          await this.finalizeCall({ reason: "connection_error", message, error: true });
        }
      }
    })().finally(() => {
      this.reconnectPromise = null;
    });
    return this.reconnectPromise;
  }

  async consumeEvents(gen, session) {
    try {
      for await (const event of session.receive()) {
        if (this.ended || gen !== this.generation) return;
        const stop = this.handleEvent(event, gen);
        if (stop) return;
        if (this.reconnectRequested) break;
      }
    } catch {
      if (this.ended || gen !== this.generation) return;
      await this.startReconnect(gen, this.reconnectRequested ? "provider_requested" : "connection_error");
      return;
    }
    if (this.ended || gen !== this.generation) return;
    if (this.reconnectRequested) {
      await this.startReconnect(gen, "provider_requested");
    } else {
      await this.startReconnect(gen, "connection_closed");
    }
  }

  handleEvent(event, gen) {
    if (!event || typeof event !== "object") return false;
    const type = String(event.event_type || "");
    switch (type) {
      case "interaction.requires_reconnection":
        this.reconnectRequested = true;
        this.setStatus("reconnecting");
        this.emitTelemetry("session_reconnection", { status: "reconnecting", category: "network" });
        return false;
      case "interaction.completed":
      case "interaction.cancelled":
      case "interaction.canceled":
        this.reconnectRequested = false;
        void this.finalizeCall({
          reason: "server_completed",
          message: "The live call ended. You can start a new call or continue by text.",
          error: false,
        });
        return true;
      case "error":
        this.emitTelemetry("provider_error", { status: "error", category: "provider" });
        return false;
      case "output.interrupted":
        this.handleInterrupted();
        return false;
      case "output.audio.start":
        this.handleModelAudioStart();
        return false;
      case "output.audio.stop":
        if (this.status === "speaking") this.setStatus("listening");
        return false;
      case "output.transcript.start":
        this.handleTranscriptStart(event, gen);
        return false;
      case "output.transcript.delta":
        this.handleTranscriptDelta(event, gen);
        return false;
      case "output.transcript.stop":
        this.handleTranscriptStop(event, gen);
        return false;
      case "function_call":
        this.ensureTurn();
        this.markPostInterruptionResponse();
        this.setStatus("thinking");
        void this.handleFunctionCall(event);
        return false;
      default:
        return false;
    }
  }

  ensureTurn() {
    if (this.currentTurnId) return;
    this.turnSeq += 1;
    this.currentTurnId = `turn-${this.turnSeq}`;
    this.resetTurnMetrics();
  }

  beginUserTurn() {
    this.turnSeq += 1;
    this.currentTurnId = `turn-${this.turnSeq}`;
    this.userTurnOpen = true;
    this.resetTurnMetrics();
  }

  resetTurnMetrics() {
    this.turnMetrics = {
      turnStartedAt: this.now(),
      speechStartedAt: null,
      speechEndedAt: null,
      firstModelAudio: false,
      firstPlayback: false,
    };
  }

  handleInterrupted() {
    this.ensureTurn();
    this.audioElement?.pause?.();
    this.interruptionAt = this.now();
    this.awaitingPostInterruptionResponse = true;
    this.setStatus("interrupted");
    this.emitTelemetry("interruption_detected", { status: "interrupted", category: "provider" });
  }

  markPostInterruptionResponse() {
    if (!this.awaitingPostInterruptionResponse) return;
    this.awaitingPostInterruptionResponse = false;
    const started = this.interruptionAt ?? this.now();
    this.interruptionAt = null;
    this.emitTelemetry("interruption_to_new_response", {
      duration_ms: Math.max(0, this.now() - started),
      status: "speaking",
      category: "provider",
    });
  }

  handleModelAudioStart() {
    this.ensureTurn();
    this.markPostInterruptionResponse();
    const metrics = this.turnMetrics;
    if (metrics && !metrics.firstModelAudio) {
      metrics.firstModelAudio = true;
      const base = metrics.speechEndedAt ?? metrics.turnStartedAt ?? this.now();
      this.emitTelemetry("first_model_audio", {
        duration_ms: Math.max(0, this.now() - base),
        status: "speaking",
        category: "provider",
      });
    }
    this.setStatus("speaking");
    this.ensureAudioPlaying();
  }

  handleAudioPlaying() {
    if (this.ended || !this.isActive()) return;
    this.ensureTurn();
    this.setStatus("speaking");
    const metrics = this.turnMetrics;
    if (metrics && !metrics.firstPlayback) {
      metrics.firstPlayback = true;
      const base = metrics.speechEndedAt ?? metrics.turnStartedAt ?? this.now();
      this.emitTelemetry("first_audible_playback", {
        duration_ms: Math.max(0, this.now() - base),
        status: "speaking",
        category: "playback",
      });
    }
  }

  ensureAudioPlaying() {
    if (this.ended || !this.audioElement || typeof this.audioElement.play !== "function") return;
    try {
      const attempt = this.audioElement.play();
      if (attempt && typeof attempt.catch === "function") {
        attempt.catch((error) => {
          if (this.ended || error?.name === "AbortError") return;
          if (error?.name === "NotAllowedError") {
            this.setStatus("interrupted");
            this.emitTelemetry("playback_blocked", { status: "error", category: "playback" });
            this.onNotice?.("The browser blocked live audio playback. Allow audio for this site or tap Start live call again.");
          }
        });
      }
    } catch {
      // Playback errors are surfaced through the audio element's play promise.
    }
  }

  transcriptKey(gen, event) {
    if (event && typeof event.transcript_id === "string" && event.transcript_id) {
      return `${gen}:${event.transcript_id}`;
    }
    const entries = [...this.transcripts.entries()];
    for (let index = entries.length - 1; index >= 0; index -= 1) {
      if (entries[index][0].startsWith(`${gen}:`)) return entries[index][0];
    }
    return "";
  }

  handleTranscriptStart(event, gen) {
    const source = event.source === "user" ? "user" : "model";
    if (source === "user") {
      this.beginUserTurn();
    } else {
      this.ensureTurn();
      this.markPostInterruptionResponse();
    }
    const serverId = typeof event.transcript_id === "string" && event.transcript_id ? event.transcript_id : `local-${this.transcriptSeq + 1}`;
    const key = `${gen}:${serverId}`;
    const seq = ++this.transcriptSeq;
    const safeServerId = serverId.replace(/[^A-Za-z0-9_.:-]/g, "_").slice(0, 48);
    const callPrefix = this.call?.call_id || "call";
    const builder = {
      key,
      source,
      seq,
      turnId: this.currentTurnId,
      clientId: `${callPrefix}:${gen}:${seq}:${safeServerId}`.slice(0, 128),
      committed: "",
      interim: "",
    };
    this.transcripts.set(key, builder);
    if (source === "user") {
      if (this.turnMetrics) this.turnMetrics.speechStartedAt = this.now();
      this.setStatus("listening");
      this.emitTelemetry("guest_speech_start", { status: "listening", category: "frontend" });
    }
  }

  handleTranscriptDelta(event, gen) {
    const key = this.transcriptKey(gen, event);
    const builder = key ? this.transcripts.get(key) : null;
    if (!builder) return;
    const text = typeof event.text === "string" ? event.text : "";
    if (event.transcription_type === "interim") {
      if (text === "") builder.interim = "";
      else builder.interim += text;
    } else {
      builder.committed += text;
      builder.interim = "";
    }
    const content = (builder.committed + builder.interim).trim();
    if (content) {
      this.emitTranscript(builder, content, false);
    }
  }

  handleTranscriptStop(event, gen) {
    const key = this.transcriptKey(gen, event);
    const builder = key ? this.transcripts.get(key) : null;
    if (!builder) return;
    this.transcripts.delete(key);
    if (builder.source === "user") {
      this.userTurnOpen = false;
      if (this.turnMetrics) this.turnMetrics.speechEndedAt = this.now();
      this.emitTelemetry("guest_speech_end", {
        duration_ms: this.turnMetrics?.speechStartedAt != null ? Math.max(0, this.now() - this.turnMetrics.speechStartedAt) : undefined,
        status: "thinking",
        category: "frontend",
      });
      if (this.status !== "speaking") this.setStatus("thinking");
    }
    const content = (builder.committed + builder.interim).trim();
    if (!content) return;
    this.emitTranscript(builder, content, true);
    this.persistTranscript({
      transcript_id: builder.clientId,
      role: builder.source === "user" ? "user" : "assistant",
      content,
      turn_id: builder.turnId || undefined,
    });
  }

  emitTranscript(builder, content, final) {
    this.onTranscript?.({
      transcript_id: builder.clientId,
      role: builder.source === "user" ? "user" : "assistant",
      content,
      final,
      turn_id: builder.turnId || undefined,
    });
  }

  persistTranscript(message) {
    if (!this.call) return;
    const call = this.call;
    const task = (async () => {
      try {
        await this.fetchImpl(`${this.apiUrl}/api/live/calls/${call.call_id}/transcripts`, {
          method: "POST",
          headers: {
            "Content-Type": "application/json",
            "X-Call-Token": call.call_token,
          },
          body: JSON.stringify({ messages: [message] }),
        });
      } catch {
        // Transcript persistence is best effort; the live audio path must not fail.
      }
    })();
    this.pendingTranscriptFetches.add(task);
    task.finally(() => this.pendingTranscriptFetches.delete(task));
  }

  async handleFunctionCall(event) {
    const callId = typeof event.call_id === "string" ? event.call_id : "";
    const name = typeof event.name === "string" ? event.name : "";
    if (!callId || !name || !this.call) return;
    const startedAt = this.now();
    let result = { error: "Tool service unavailable. Please try again or ask a receptionist." };
    let isError = true;
    try {
      const response = await this.fetchImpl(`${this.apiUrl}/api/live/calls/${this.call.call_id}/tools/${encodeURIComponent(name)}`, {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
          "X-Call-Token": this.call.call_token,
        },
        body: JSON.stringify({
          tool_call_id: callId,
          arguments: event.arguments && typeof event.arguments === "object" ? event.arguments : {},
        }),
      });
      let payload = null;
      try {
        payload = await response.json();
      } catch {
        payload = null;
      }
      if (response.ok && payload && typeof payload === "object") {
        result = payload.result;
        isError = Boolean(payload.is_error);
      } else {
        const detail = payload && typeof payload.detail === "string" ? payload.detail : "The tool request was rejected.";
        result = { error: detail };
        isError = true;
      }
    } catch {
      result = { error: "Tool service unavailable. Please try again or ask a receptionist." };
      isError = true;
    }
    this.emitTelemetry("function_call_duration", {
      duration_ms: Math.max(0, this.now() - startedAt),
      status: this.status,
      category: "backend_tool",
    });
    if (this.ended) return;
    await this.sendClientEvent({
      event_type: "function_result",
      call_id: callId,
      name,
      is_error: isError,
      result,
    });
  }

  async sendClientEvent(payload) {
    if (this.reconnectPromise) {
      try {
        await this.reconnectPromise;
      } catch {
        // Reconnect failures end the call and are reported separately.
      }
    }
    if (this.ended) return false;
    const send = async () => {
      if (this.ended || !this.session || typeof this.session.send !== "function") return false;
      try {
        await this.session.send(payload);
        return true;
      } catch {
        return false;
      }
    };
    if (await send()) return true;
    if (this.ended) return false;
    await this.startReconnect(this.generation, "connection_error");
    if (this.reconnectPromise) {
      try {
        await this.reconnectPromise;
      } catch {
        // Ignore; ended state is checked next.
      }
    }
    return send();
  }

  configurePeerConnection(peerConnection) {
    if (!peerConnection || typeof peerConnection.getReceivers !== "function") return;
    try {
      const receivers = peerConnection.getReceivers() || [];
      for (const receiver of receivers) {
        if (!receiver) continue;
        try {
          receiver.playoutDelayHint = 0;
        } catch {
          // Not supported by every browser.
        }
        try {
          receiver.jitterBufferTarget = 50;
        } catch {
          // Not supported by every browser.
        }
      }
    } catch {
      // Low-latency hints are optional.
    }
  }

  setStatus(status) {
    if (this.status === status) return;
    this.status = status;
    this.onStatus?.(status);
  }

  emitTelemetry(event, { duration_ms, status, category } = {}) {
    const record = { event };
    if (this.currentTurnId) record.turn_id = this.currentTurnId;
    if (typeof duration_ms === "number" && Number.isFinite(duration_ms)) {
      record.duration_ms = Math.max(0, Math.round(duration_ms));
    }
    if (typeof status === "string" && status) record.status = status;
    if (typeof category === "string" && category) record.category = category;
    this.telemetryQueue.push(record);
    if (this.telemetryQueue.length >= 8) {
      void this.flushTelemetry();
    } else {
      this.scheduleTelemetryFlush();
    }
  }

  scheduleTelemetryFlush() {
    if (!this.call || this.telemetryFlushScheduled || this.telemetryStopped) return;
    this.telemetryFlushScheduled = true;
    queueMicrotask(() => {
      this.telemetryFlushScheduled = false;
      void this.flushTelemetry();
    });
  }

  async flushTelemetry() {
    if (this.telemetryFlushPromise) {
      await this.telemetryFlushPromise;
      if (this.telemetryQueue.length && !this.telemetryStopped && this.call) {
        await this.flushTelemetry();
      }
      return;
    }
    if (!this.call || !this.telemetryQueue.length || this.telemetryStopped) return;
    const call = this.call;
    const batch = this.telemetryQueue.splice(0, 40);
    this.telemetryFlushPromise = (async () => {
      try {
        await this.fetchImpl(`${this.apiUrl}/api/live/calls/${call.call_id}/telemetry`, {
          method: "POST",
          headers: {
            "Content-Type": "application/json",
            "X-Call-Token": call.call_token,
          },
          body: JSON.stringify({ events: batch }),
        });
      } catch {
        // Telemetry is safe metadata only and must never break the call.
      }
    })();
    try {
      await this.telemetryFlushPromise;
    } finally {
      this.telemetryFlushPromise = null;
    }
    if (this.telemetryQueue.length && !this.telemetryStopped && this.call) {
      await this.flushTelemetry();
    }
  }

  attachAudioListeners() {
    if (this.audioListenersAttached || !this.audioElement) return;
    this.audioElement.autoplay = true;
    this.audioElement.playsInline = true;
    if (typeof this.audioElement.addEventListener === "function") {
      this.audioElement.addEventListener("playing", this.handleAudioPlaying);
      this.audioListenersAttached = true;
    }
  }

  detachAudioListeners() {
    if (!this.audioListenersAttached || !this.audioElement) return;
    if (typeof this.audioElement.removeEventListener === "function") {
      this.audioElement.removeEventListener("playing", this.handleAudioPlaying);
    }
    this.audioListenersAttached = false;
  }

  stopAudioPlayback() {
    this.audioElement?.pause?.();
    if (this.audioElement && "srcObject" in this.audioElement) {
      try {
        this.audioElement.srcObject = null;
      } catch {
        // Some test doubles use a read-only srcObject.
      }
    }
  }

  teardownConnection() {
    const session = this.session;
    const transport = this.transport;
    this.session = null;
    this.transport = null;
    this.client = null;
    if (session && typeof session.detach === "function") {
      try {
        session.detach();
      } catch {
        // Ignore teardown errors while reconnecting or ending.
      }
    }
    if (transport && typeof transport.close === "function") {
      try {
        transport.close();
      } catch {
        // Ignore teardown errors while reconnecting or ending.
      }
    }
  }

  stopMediaTracks() {
    const stream = this.mediaStream;
    this.mediaStream = null;
    if (!stream) return;
    try {
      const tracks = stream.getTracks?.() || [];
      for (const track of tracks) track.stop?.();
    } catch {
      // Stopping local tracks is best effort.
    }
  }

  scheduleCallTimers() {
    this.clearCallTimers();
    this.timersActive = true;
    const maxMs = Math.max(1000, (Number(this.call?.max_call_seconds) || 3600) * 1000);
    this.timers.maxDuration = this.setTimeoutFn(() => {
      void this.finalizeCall({
        reason: "time_limit",
        message: "The live call reached its time limit. Start a new call to continue by voice, or continue by text.",
        error: false,
      });
    }, maxMs);
    this.scheduleTokenExpiry();
  }

  scheduleTokenExpiry() {
    if (this.timers.tokenExpiry != null) {
      this.clearTimeoutFn(this.timers.tokenExpiry);
      this.timers.tokenExpiry = null;
    }
    if (!this.timersActive || !this.call?.expires_at) return;
    const expiresAt = Date.parse(this.call.expires_at);
    if (!Number.isFinite(expiresAt)) return;
    const remaining = Math.max(0, expiresAt - this.dateNow());
    this.timers.tokenExpiry = this.setTimeoutFn(() => {
      void this.finalizeCall({
        reason: "session_expired",
        message: "The live voice session expired. Start a new call to continue, or use classic voice or text.",
        error: false,
      });
    }, remaining);
  }

  clearCallTimers() {
    this.timersActive = false;
    if (this.timers.maxDuration != null) {
      this.clearTimeoutFn(this.timers.maxDuration);
      this.timers.maxDuration = null;
    }
    if (this.timers.tokenExpiry != null) {
      this.clearTimeoutFn(this.timers.tokenExpiry);
      this.timers.tokenExpiry = null;
    }
  }
}
