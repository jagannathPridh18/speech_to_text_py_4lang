# Serving layer — concurrent streaming + file transcription

Turns the CLI recognizer into an HTTP/WebSocket service that handles many
simultaneous users, using a **dynamic-batching scheduler** built on
sherpa-onnx's native `decode_streams()`. This gives you request scheduling and
concurrent execution (the things NVIDIA Triton would provide) without Triton,
and adds Prometheus metrics.

## Files

| File | Role |
|------|------|
| `scheduler.py` | `SchedulerHub` + one `ModelWorker` thread per model. Every ~10 ms it ingests queued audio, collects all `is_ready()` streams, and decodes them in **one batched call**. Live and file requests batch together. |
| `server.py` | FastAPI app: WebSocket streaming, file upload, `/metrics`, `/stats`, and a browser demo page at `/`. |
| `requirements-server.txt` | Serving deps (FastAPI, uvicorn, soundfile, prometheus-client, …). |

## Install & run

```bash
cd python_app
./.new_venv/bin/python -m pip install -r requirements-server.txt
./.new_venv/bin/python server.py          # http://localhost:8000
```

Open `http://localhost:8000` in a browser (multiple devices/tabs at once — they
all share one server). Pick a model, hit **Start** for live mic, or upload a
file.

## HTTPS (required for mic from other devices)

Browsers only allow microphone capture (`getUserMedia`) in a **secure context**:
`localhost` over HTTP, or **any host over HTTPS**. So to open the demo from
another laptop/phone on the LAN and use the mic, serve over TLS. The demo page
auto-switches the WebSocket to `wss://`, so no client change is needed.

```bash
cd python_app
./gen_cert.sh                                   # self-signed cert incl. your LAN IP as a SAN
S2T_SSL_CERT=certs/cert.pem S2T_SSL_KEY=certs/key.pem S2T_PORT=8443 \
  ./.new_venv/bin/python server.py
```

Then on another device open `https://<your-lan-ip>:8443`, accept the
self-signed warning once — the origin is then a secure context and the mic is
allowed. `certs/` is git-ignored so keys are never committed.

For a public demo, use a real cert instead (e.g. put nginx/Caddy in front for
Let's Encrypt termination, or pass `S2T_SSL_CERT`/`S2T_SSL_KEY` from certbot).

## Endpoints

| Method | Path | Purpose |
|--------|------|---------|
| GET | `/` | Browser demo (mic streaming + file upload) |
| WS | `/ws/stream?model=english` | Live streaming. Send 16-bit PCM mono 16 kHz binary frames; receive `partial`/`final` JSON events. Send text `"eof"` to flush. |
| POST | `/transcribe?model=english` | Non-streaming. `multipart/form-data` with `file=`; returns `{transcript, segments, audio_seconds}`. |
| GET | `/models` | Available + loaded models |
| GET | `/stats` | Throughput/scheduler stats (JSON) |
| GET | `/metrics` | Prometheus exposition |
| GET | `/healthz` | Liveness |

```bash
curl -X POST "http://localhost:8000/transcribe?model=english" -F "file=@audio.wav"
curl "http://localhost:8000/stats"
```

## Configuration (env vars)

| Var | Default | Meaning |
|-----|---------|---------|
| `S2T_PROVIDER` | `cpu` | `cpu` or `cuda` |
| `S2T_NUM_THREADS` | `2` | ONNX threads per model |
| `S2T_MAX_SESSIONS` | `64` | Concurrent session cap (excess rejected) |
| `S2T_MAX_BATCH` | `16` | Max streams per batched decode |
| `S2T_PRELOAD` | `english` | Comma-list of models to load at startup |
| `S2T_HOST` / `S2T_PORT` | `0.0.0.0` / `8000` | Bind address |
| `S2T_SSL_CERT` / `S2T_SSL_KEY` | _(unset)_ | Set both to serve HTTPS/WSS (see above) |

Each model is loaded once and shared across all sessions; unlisted models
load lazily on first request.

## Key Prometheus metrics

- `s2t_active_sessions{model}` — live sessions
- `s2t_sessions_total{model,mode}` — opened, by `stream`/`file`
- `s2t_decode_batch_size{model}` — histogram of streams per batched decode (batching efficiency)
- `s2t_decode_seconds{model}` — decode latency per batch
- `s2t_audio_seconds_total{model}` — audio ingested
- `s2t_rejected_total` — sessions refused at capacity

## Scaling notes

- **CPU** (current default) already batches many streams per inference; measured
  ~95× real-time throughput with 24 concurrent streams on 2 threads.
- **GPU**: set `S2T_PROVIDER=cuda` (needs the CUDA build of sherpa-onnx). Raise
  `S2T_MAX_BATCH` so the scheduler packs more streams per GPU forward-pass.
- For multiple processes/replicas, run several `server.py` behind a load
  balancer and scrape each `/metrics`. Keep one model resident per process to
  bound memory (each encoder is ~70 MB).
