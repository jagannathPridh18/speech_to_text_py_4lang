# Speech-to-Text API

HTTP + WebSocket API for concurrent streaming and file transcription.
Served by `server.py` (see [SERVING.md](SERVING.md) to run it).

- **Base URL:** `http://<host>:8000` (or `https://<host>:8443` with TLS enabled)
- **WebSocket:** `ws://…` over HTTP, `wss://…` over HTTPS
- **Auth:** none (add a reverse proxy / API key for public deployments)
- **Models:** `english`, `hindi`, `tamil`, `telugu` (whichever have model files present)
- **Interactive docs:** `GET /docs` (Swagger UI), `GET /redoc`, `GET /openapi.json`
  — these cover the REST endpoints; the WebSocket is documented here.
  Swagger UI is pinned to a known-good version; run `./fetch_docs_assets.sh`
  once to self-host the assets so `/docs` also works offline / behind a proxy.

All models expect **16 kHz, mono** audio internally. File uploads are resampled
automatically; streaming clients must send 16 kHz PCM (the browser demo does this).

---

## GET /healthz

Liveness probe.

**200**
```json
{ "status": "ok" }
```

---

## GET /models

List models available on disk and currently loaded in memory.

**200**
```json
{
  "available": ["english", "hindi", "tamil", "telugu"],
  "loaded": ["english"],
  "default": "english"
}
```

| Field | Meaning |
|-------|---------|
| `available` | Models whose encoder file exists on disk |
| `loaded` | Models resident in memory (preloaded or lazy-loaded on first use) |
| `default` | Model used when a request omits `model` |

---

## POST /transcribe

Transcribe a complete audio file (non-streaming). The file is fed through the
same batching scheduler as live sessions, so it may be batched with them.

**Query params**

| Param | Default | Description |
|-------|---------|-------------|
| `model` | `english` | Language model to use |

**Body:** `multipart/form-data` with a `file` field. Any format `soundfile`
can read (WAV/FLAC/OGG…), any sample rate (resampled to 16 kHz), mono or stereo
(downmixed).

**Example**
```bash
curl -X POST "http://localhost:8000/transcribe?model=english" \
     -F "file=@audio.wav"
```

**200**
```json
{
  "model": "english",
  "audio_seconds": 12.4,
  "transcript": "full transcript as one string",
  "segments": ["first utterance", "second utterance"]
}
```

| Field | Meaning |
|-------|---------|
| `transcript` | All segments joined into one string |
| `segments` | Per-utterance texts (split on detected pauses/endpoints) |

**Errors**

| Status | Body | Cause |
|--------|------|-------|
| 400 | `{"error":"empty upload"}` | No bytes uploaded |
| 400 | `{"error":"could not decode audio: …"}` | Unreadable/corrupt audio |
| 400 | `{"error":"unknown model 'x'","available":[…]}` | Bad `model` |
| 503 | `{"error":"server at capacity (N concurrent sessions)"}` | Over `S2T_MAX_SESSIONS` |
| 504 | `{"error":"transcription timed out"}` | Decode exceeded the time budget |

---

## WS /ws/stream

Live streaming recognition. One WebSocket connection = one recognition session.

**Query params**

| Param | Default | Description |
|-------|---------|-------------|
| `model` | `english` | Language model to use |

**Connect:** `ws://localhost:8000/ws/stream?model=english`
(use `wss://` when the server runs with TLS)

### Client → server

| Frame | Payload | Meaning |
|-------|---------|---------|
| **binary** | raw **16-bit little-endian PCM, mono, 16 kHz** | audio chunk (any length; ~100 ms recommended) |
| **text** | `"eof"` | signal no more audio (optional) |

To end the session, close the socket.

### Server → client (JSON text frames)

| `type` | Fields | When |
|--------|--------|------|
| `ready` | `model`, `session` | once, right after connect |
| `partial` | `utterance`, `text` | evolving hypothesis for the current utterance (updates rapidly) |
| `final` | `utterance`, `text` | utterance committed at a detected pause/endpoint |
| `error` | `error`, `available?` | fatal problem; socket then closes |

`utterance` is a 0-based index that increments on each `final`. A `partial`
belongs to the utterance currently being spoken. Utterance boundaries come from
endpoint detection (trailing silence). Live sessions do **not** emit a terminal
`eof` event — commit trailing speech with a natural pause, or just close.

### Example — Python client

```python
import asyncio, json, wave, websockets

async def stream_wav(path, model="english"):
    wf = wave.open(path, "rb")           # must be 16 kHz mono 16-bit PCM
    async with websockets.connect(f"ws://localhost:8000/ws/stream?model={model}") as ws:
        print(await ws.recv())           # {"type":"ready",...}
        async def send():
            while (chunk := wf.readframes(1600)):   # 100 ms
                await ws.send(chunk)
                await asyncio.sleep(0.1)            # pace like real time
            await ws.send("eof")
        async def recv():
            try:
                async for msg in ws:
                    e = json.loads(msg)
                    if e["type"] == "final":
                        print("FINAL:", e["text"])
            except websockets.ConnectionClosed:
                pass
        await asyncio.gather(send(), recv())

asyncio.run(stream_wav("audio_16k_mono.wav"))
```

### Example — browser (JavaScript)

```js
const ws = new WebSocket(`wss://${location.host}/ws/stream?model=english`);
ws.binaryType = "arraybuffer";
ws.onmessage = e => {
  const m = JSON.parse(e.data);
  if (m.type === "partial") updateLive(m.text);
  if (m.type === "final")   appendFinal(m.text);
};
// send Int16 16 kHz PCM frames:  ws.send(int16Array.buffer)
```

(The demo page at `/` already captures the mic and resamples to 16 kHz.)

---

## GET /stats

Scheduler and throughput counters as JSON.

**200**
```json
{
  "active_sessions": { "english": 3 },
  "active_total": 3,
  "sessions_total": { "english": 128 },
  "decode_batches_total": 940,
  "decoded_streams_total": 5760,
  "avg_batch_size": 6.13,
  "audio_seconds_total": 1734.5,
  "decode_seconds_total": 18.2,
  "rejected_total": 0,
  "prometheus": true,
  "loaded_models": ["english"],
  "max_sessions": 64,
  "max_batch": 16,
  "provider": "cpu",
  "num_threads": 2
}
```

`avg_batch_size` > 1 means concurrent sessions are being batched into shared
inference calls (the core efficiency win).

---

## GET /metrics

Prometheus exposition (`text/plain; version=0.0.4`). Returns **501** if
`prometheus-client` is not installed.

Key series (all labeled by `model`, some also by `mode` = `stream`/`file`):

| Metric | Type | Meaning |
|--------|------|---------|
| `s2t_active_sessions` | gauge | Current live sessions |
| `s2t_sessions_total` | counter | Sessions opened |
| `s2t_rejected_total` | counter | Sessions refused at capacity |
| `s2t_decode_batches_total` | counter | Batched `decode_streams()` calls |
| `s2t_decode_batch_size` | histogram | Streams per batched decode |
| `s2t_decode_seconds` | histogram | Wall time per batched decode |
| `s2t_audio_seconds_total` | counter | Seconds of audio ingested |

```bash
curl http://localhost:8000/metrics
```

---

## GET /

Browser demo page: live microphone streaming + file upload. Handy for manual
testing and multi-user demos.
