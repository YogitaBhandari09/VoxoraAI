import test from 'node:test';
import assert from 'node:assert/strict';
import { buildTextMessagePayload, createLiveVoiceController, LiveVoiceError, fetchLiveStatus } from '../src/liveVoice.js';

function createMockAudioElement() {
  const listeners = new Map();
  return {
    autoplay: false,
    playsInline: false,
    srcObject: null,
    paused: true,
    playCalls: 0,
    pauseCalls: 0,
    addEventListener(name, fn) { listeners.set(name, fn); },
    removeEventListener(name) { listeners.delete(name); },
    emit(name) { const fn = listeners.get(name); if (fn) fn(); },
    async play() { this.playCalls += 1; this.paused = false; this.emit('playing'); },
    pause() { this.pauseCalls += 1; this.paused = true; },
  };
}

function createMockMediaStream() {
  const track = { stopped: false, stop() { this.stopped = true; } };
  return { getAudioTracks() { return [track]; }, getTracks() { return [track]; }, _track: track };
}

test('buildTextMessagePayload defaults to no TTS for text-only messages', () => {
  assert.deepEqual(
    buildTextMessagePayload({ sessionId: 's1', message: 'hello', language: 'en' }),
    { session_id: 's1', message: 'hello', language: 'en', voice_mode: false },
  );
  assert.deepEqual(
    buildTextMessagePayload({ sessionId: 's1', message: 'hello', language: 'en', voiceMode: true }),
    { session_id: 's1', message: 'hello', language: 'en', voice_mode: true },
  );
});

test('fetchLiveStatus fails closed when unavailable', async () => {
  const status = await fetchLiveStatus({ apiUrl: 'http://x', fetchImpl: async () => { throw new Error('nope'); } });
  assert.equal(status.enabled, false);
});

test('live controller starts, handles function call, transcript, interruption and ends cleanly', async () => {
  const calls = [];
  const fetchImpl = async (url, options = {}) => {
    calls.push({ url: String(url), method: options.method || 'GET', headers: options.headers || {}, body: options.body });
    if (String(url).endsWith('/api/live/calls') && (options.method === 'POST')) {
      return { ok: true, status: 201, json: async () => ({
        call_id: 'c1', session_id: 's1', interaction_id: 'int1', auth_token: 'auth_tokens/tok1', expires_at: '2099-01-01T00:00:00Z', transport: 'webrtc', api_version: 'v1beta', model: 'gemini-live-1', max_call_seconds: 3600, language: 'en', call_token: 'secret-call-token'
      }) };
    }
    if (String(url).includes('/tools/search_hotel_information')) {
      return { ok: true, status: 200, json: async () => ({ tool_call_id: 'tool-1', name: 'search_hotel_information', is_error: false, result: { ok: true, answer: 'Check-in is from 2:00 PM.' } }) };
    }
    if (String(url).includes('/transcripts') || String(url).includes('/telemetry') || String(url).includes('/end')) {
      return { ok: true, status: 200, json: async () => ({ ok: true, accepted: 1, saved: 1, deduped: 0, ended: true }) };
    }
    throw new Error('unexpected ' + url);
  };

  let sessionSend;
  const events = [];
  let resolveReceive;
  const receiveDone = new Promise((r) => { resolveReceive = r; });
  const session = {
    async send(payload) { sessionSend = payload; sent.push(payload); },
    async *receive() {
      yield { event_type: 'output.transcript.start', source: 'user', transcript_id: 'u1' };
      yield { event_type: 'output.transcript.delta', source: 'user', transcript_id: 'u1', transcription_type: 'final', text: 'What time is check-in?' };
      yield { event_type: 'output.transcript.stop', source: 'user', transcript_id: 'u1' };
      yield { event_type: 'function_call', call_id: 'tool-1', name: 'search_hotel_information', arguments: { question: 'check-in time' } };
      yield { event_type: 'output.audio.start' };
      yield { event_type: 'output.transcript.start', source: 'model', transcript_id: 'm1' };
      yield { event_type: 'output.transcript.delta', source: 'model', transcript_id: 'm1', transcription_type: 'final', text: 'Check-in is from 2:00 PM.' };
      yield { event_type: 'output.transcript.stop', source: 'model', transcript_id: 'm1' };
      yield { event_type: 'output.audio.stop' };
      await receiveDone;
    },
    detach() { detached = true; },
  };
  const sent = [];
  let detached = false;
  const audio = createMockAudioElement();
  const stream = createMockMediaStream();
  let transportClosed = false;
  const statuses = [];
  const transcripts = [];

  const controller = createLiveVoiceController({
    apiUrl: 'http://localhost:8000',
    fetchImpl,
    sdkFactory: ({ apiKey, apiVersion }) => {
      assert.equal(apiKey, 'auth_tokens/tok1');
      assert.equal(apiVersion, 'v1beta');
      return { interactions: { connect: async (id, opts) => { assert.equal(id, 'int1'); assert.equal(opts.transport.mediaStream, stream); assert.equal(opts.api_version, 'v1beta'); return session; } } };
    },
    transportFactory: (options) => ({ mediaStream: options.mediaStream, audioElement: options.audioElement, peerConnection: { getReceivers() { return [{ playoutDelayHint: 1, jitterBufferTarget: 200 }]; } }, close() { transportClosed = true; } }),
    getUserMedia: async () => stream,
    audioElement: audio,
    now: (() => { let n = 0; return () => (n += 10); })(),
    dateNow: () => Date.parse('2026-01-01T00:00:00Z'),
    setTimeoutFn: () => 1,
    clearTimeoutFn: () => {},
    onStatus: (s) => statuses.push(s),
    onTranscript: (t) => transcripts.push(t),
  });

  await controller.start({ sessionId: 's1', language: 'en' });
  // allow async event loop to consume yielded events
  await new Promise((r) => setTimeout(r, 20));

  assert.ok(statuses.includes('connecting'));
  assert.ok(statuses.includes('listening'));
  assert.ok(statuses.includes('speaking'));
  assert.ok(transcripts.some((t) => t.role === 'user' && t.final && t.content.includes('check-in')));
  assert.ok(transcripts.some((t) => t.role === 'assistant' && t.final && t.content.includes('2:00 PM')));
  assert.ok(sent.some((p) => p.event_type === 'function_result' && p.call_id === 'tool-1' && p.name === 'search_hotel_information' && p.is_error === false));

  // interruption should pause audio
  await controller.handleEvent({ event_type: 'output.interrupted' }, controller.generation);
  assert.equal(audio.pauseCalls > 0, true);

  resolveReceive();
  await controller.endCall();
  await new Promise((r) => setTimeout(r, 10));

  assert.equal(stream._track.stopped, true);
  assert.equal(transportClosed, true);
  assert.equal(detached, true);
  assert.ok(calls.some((c) => c.url.includes('/api/live/calls/c1/end')));
  const toolCall = calls.find((c) => c.url.includes('/tools/search_hotel_information'));
  assert.equal(toolCall.headers['X-Call-Token'], 'secret-call-token');
});

test("live controller reconnects using refreshed ephemeral token and keeps media stream alive", async () => {
  const calls = [];
  const fetchImpl = async (url, options = {}) => {
    calls.push({ url: String(url), method: options.method || 'GET', headers: options.headers || {}, body: options.body });
    if (String(url).endsWith('/api/live/calls') && options.method === 'POST') {
      return { ok: true, status: 201, json: async () => ({
        call_id: 'c2', session_id: 's2', interaction_id: 'int2', auth_token: 'auth_tokens/first',
        expires_at: '2099-01-01T00:00:00Z', max_call_seconds: 3600, language: 'en', call_token: 'call-secret'
      }) };
    }
    if (String(url).includes('/reconnect-token')) {
      return { ok: true, status: 200, json: async () => ({ auth_token: 'auth_tokens/second', interaction_id: 'int2', expires_at: '2099-01-01T00:00:00Z' }) };
    }
    if (String(url).includes('/end') || String(url).includes('/telemetry')) return { ok: true, status: 200, json: async () => ({}) };
    throw new Error('unexpected ' + url);
  };

  let releaseSecond;
  const secondDone = new Promise((r) => { releaseSecond = r; });
  let connectCount = 0;
  const sdkKeys = [];
  const session1 = { async *receive() { yield { event_type: 'interaction.requires_reconnection' }; }, detach() {}, async send() {} };
  const session2 = { async *receive() { await secondDone; }, detach() {}, async send() {} };
  const audio = createMockAudioElement();
  const stream = createMockMediaStream();
  const statuses = [];
  const controller = createLiveVoiceController({
    apiUrl: 'http://localhost:8000',
    fetchImpl,
    sdkFactory: ({ apiKey }) => { sdkKeys.push(apiKey); return { interactions: { connect: async () => (++connectCount === 1 ? session1 : session2) } }; },
    transportFactory: () => ({ close() {} }),
    getUserMedia: async () => stream,
    audioElement: audio,
    now: () => 100,
    dateNow: () => Date.parse('2026-01-01T00:00:00Z'),
    setTimeoutFn: () => 1,
    clearTimeoutFn: () => {},
    onStatus: (s) => statuses.push(s),
  });

  await controller.start({ sessionId: 's2' });
  await new Promise((r) => setTimeout(r, 30));
  assert.equal(connectCount, 2);
  assert.deepEqual(sdkKeys, ['auth_tokens/first', 'auth_tokens/second']);
  assert.ok(statuses.includes('reconnecting'));
  assert.ok(['listening', 'speaking'].includes(statuses.at(-1)));
  assert.equal(stream._track.stopped, false);
  const telemetryBodies = calls.filter((c) => c.url.includes('/telemetry')).flatMap((c) => JSON.parse(c.body).events);
  const serialized = JSON.stringify(telemetryBodies);
  assert.equal(serialized.includes('call-secret'), false);
  assert.equal(serialized.includes('auth_tokens/'), false);
  releaseSecond();
  await controller.endCall();
  assert.equal(stream._track.stopped, true);
});

test("live controller ends call on token expiry and rejects duplicate start", async () => {
  const calls = [];
  let expiryHandler;
  const fetchImpl = async (url, options = {}) => {
    calls.push(String(url));
    if (String(url).endsWith('/api/live/calls') && options.method === 'POST') {
      return { ok: true, status: 201, json: async () => ({
        call_id: 'c3', session_id: 's3', interaction_id: 'int3', auth_token: 'auth_tokens/tok3',
        expires_at: '2026-01-01T00:10:00Z', max_call_seconds: 3600, language: 'en', call_token: 'c3-secret'
      }) };
    }
    return { ok: true, status: 200, json: async () => ({}) };
  };
  const session = { async *receive() { await new Promise(() => {}); }, detach() {}, async send() {} };
  const controller = createLiveVoiceController({
    apiUrl: 'http://localhost:8000',
    fetchImpl,
    sdkFactory: () => ({ interactions: { connect: async () => session } }),
    transportFactory: () => ({ close() {} }),
    getUserMedia: async () => createMockMediaStream(),
    audioElement: createMockAudioElement(),
    now: () => 100,
    dateNow: () => Date.parse('2026-01-01T00:00:00Z'),
    setTimeoutFn: (fn, timeout) => { if (timeout === 600000) expiryHandler = fn; return 1; },
    clearTimeoutFn: () => {},
  });
  await controller.start({ sessionId: 's3' });
  await assert.rejects(() => controller.start({ sessionId: 's3' }), (e) => e instanceof LiveVoiceError && e.code === 'already_active');
  assert.ok(typeof expiryHandler === 'function');
  expiryHandler();
  await new Promise((r) => setTimeout(r, 20));
  assert.equal(controller.isActive(), false);
  assert.ok(calls.some((u) => u.includes('/api/live/calls/c3/end')));
});
