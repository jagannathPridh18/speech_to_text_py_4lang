"""
server.py
=========
FastAPI serving layer for the sherpa-onnx streaming recognizers, with a
dynamic-batching request scheduler (see scheduler.py) so a single box can
handle many simultaneous users in a demo.

Endpoints
---------
  GET  /               Browser demo page (mic streaming + file upload)
  GET  /healthz        Liveness probe
  GET  /models         Available + loaded models
  GET  /stats          Scheduler/throughput stats as JSON
  GET  /metrics        Prometheus exposition (if prometheus_client installed)
  WS   /ws/stream      Live streaming recognition
  POST /transcribe     Offline file transcription (non-streaming)

Both the WebSocket and the file endpoint feed the SAME scheduler, so live and
offline requests are batched together.

Run
---
    cd python_app
    ../.new_venv/bin/python server.py                 # http://localhost:8000
    # or: ../.new_venv/bin/uvicorn server:app --host 0.0.0.0 --port 8000

Config via env vars
-------------------
    S2T_PROVIDER      cpu | cuda            (default cpu)
    S2T_NUM_THREADS   ONNX threads/model    (default 2)
    S2T_MAX_SESSIONS  concurrent cap        (default 64)
    S2T_MAX_BATCH     max streams/batch     (default 16)
    S2T_PRELOAD       csv of models to load at startup (default "english")
    S2T_HOST          bind host             (default 0.0.0.0)
    S2T_PORT          bind port             (default 8000)
"""

import os
import io
import asyncio
import logging
import tempfile

import numpy as np
from fastapi import (
    FastAPI, WebSocket, WebSocketDisconnect, UploadFile, File, Query,
)
from fastapi.responses import HTMLResponse, JSONResponse, PlainTextResponse, Response
from fastapi.openapi.docs import get_swagger_ui_html, get_redoc_html
from fastapi.staticfiles import StaticFiles

from scheduler import (
    SchedulerHub, MODEL_NAME_TO_TYPE, SAMPLE_RATE, CHUNK_SIZE, METRICS,
)
from streaming_recognize import get_model_config
from wave_reader import WaveReader

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("pramiteeh.server")


# ---------------------------------------------------------------------------
# Configuration from environment
# ---------------------------------------------------------------------------

def _env_int(name: str, default: int) -> int:
    try:
        return int(os.environ.get(name, default))
    except (TypeError, ValueError):
        return default


PROVIDER = os.environ.get("S2T_PROVIDER", "cpu")
NUM_THREADS = _env_int("S2T_NUM_THREADS", 2)
MAX_SESSIONS = _env_int("S2T_MAX_SESSIONS", 64)
MAX_BATCH = _env_int("S2T_MAX_BATCH", 16)
PRELOAD = [m.strip().lower() for m in os.environ.get("S2T_PRELOAD", "english").split(",")
           if m.strip()]

hub = SchedulerHub(
    num_threads=NUM_THREADS,
    provider=PROVIDER,
    max_sessions=MAX_SESSIONS,
    max_batch=MAX_BATCH,
    preload=PRELOAD,
)

# Disable the built-in /docs and /redoc so we can serve them with a PINNED
# Swagger UI version. FastAPI's defaults load the floating "swagger-ui-dist@5"
# CDN tag, whose current build has a regression that renders
# "Could not render responses_Responses" for every endpoint under OpenAPI 3.1.
app = FastAPI(title="Pramiteeh Speech-to-Text serving layer",
              docs_url=None, redoc_url=None)

# -- API docs assets: self-hosted if present, else a pinned CDN version -------
_HERE = os.path.dirname(os.path.abspath(__file__))
_STATIC_DIR = os.path.join(_HERE, "static")
os.makedirs(os.path.join(_STATIC_DIR, "swagger"), exist_ok=True)
app.mount("/static", StaticFiles(directory=_STATIC_DIR), name="static")

_SWAGGER_VER = "5.17.14"     # known-good Swagger UI (renders OpenAPI 3.1 responses)
_REDOC_VER = "2.1.5"


def _doc_asset(local_rel: str, cdn_url: str) -> str:
    """Prefer a locally downloaded asset (offline-safe); fall back to pinned CDN.
    Run ./fetch_docs_assets.sh to self-host and avoid the CDN entirely."""
    if os.path.exists(os.path.join(_STATIC_DIR, local_rel)):
        return f"/static/{local_rel}"
    return cdn_url


_SWAGGER_JS = _doc_asset(
    "swagger/swagger-ui-bundle.js",
    f"https://cdn.jsdelivr.net/npm/swagger-ui-dist@{_SWAGGER_VER}/swagger-ui-bundle.js")
_SWAGGER_CSS = _doc_asset(
    "swagger/swagger-ui.css",
    f"https://cdn.jsdelivr.net/npm/swagger-ui-dist@{_SWAGGER_VER}/swagger-ui.css")
_REDOC_JS = _doc_asset(
    "swagger/redoc.standalone.js",
    f"https://cdn.jsdelivr.net/npm/redoc@{_REDOC_VER}/bundles/redoc.standalone.js")


@app.get("/docs", include_in_schema=False)
async def swagger_ui_html():
    return get_swagger_ui_html(
        openapi_url=app.openapi_url,
        title=f"{app.title} — Swagger UI",
        swagger_js_url=_SWAGGER_JS,
        swagger_css_url=_SWAGGER_CSS,
    )


@app.get("/redoc", include_in_schema=False)
async def redoc_html():
    return get_redoc_html(
        openapi_url=app.openapi_url,
        title=f"{app.title} — ReDoc",
        redoc_js_url=_REDOC_JS,
    )


def _available_models() -> "list[str]":
    """Model names whose encoder file actually exists on disk."""
    names = []
    for name, idx in MODEL_NAME_TO_TYPE.items():
        try:
            mc = get_model_config(idx)
            if mc.transducer.encoder and os.path.exists(mc.transducer.encoder):
                names.append(name)
        except Exception:
            pass
    return sorted(names)


AVAILABLE_MODELS = _available_models()
DEFAULT_MODEL = "english" if "english" in AVAILABLE_MODELS else (
    AVAILABLE_MODELS[0] if AVAILABLE_MODELS else "english")


# ---------------------------------------------------------------------------
# Plain endpoints
# ---------------------------------------------------------------------------

@app.get("/healthz")
async def healthz():
    return {"status": "ok"}


@app.get("/models")
async def models():
    return {
        "available": AVAILABLE_MODELS,
        "loaded": hub.stats()["loaded_models"],
        "default": DEFAULT_MODEL,
    }


@app.get("/stats")
async def stats():
    return JSONResponse(hub.stats())


@app.get("/metrics")
async def metrics():
    if not METRICS.prometheus:
        return PlainTextResponse(
            "prometheus_client not installed; run: pip install prometheus-client\n",
            status_code=501,
        )
    from prometheus_client import generate_latest, CONTENT_TYPE_LATEST
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)


@app.on_event("shutdown")
async def _shutdown():
    hub.shutdown()


# ---------------------------------------------------------------------------
# WebSocket streaming endpoint
# ---------------------------------------------------------------------------
# Protocol (client -> server):
#   binary frame : raw 16-bit little-endian PCM, mono, 16 kHz
#   text  "eof"  : flush and finish input (optional; live mode relies on endpointing)
# Server -> client: JSON events
#   {"type":"ready","model":...,"session":...}
#   {"type":"partial","utterance":n,"text":...}
#   {"type":"final","utterance":n,"text":...}
#   {"type":"error","error":...}

@app.websocket("/ws/stream")
async def ws_stream(ws: WebSocket, model: str = Query(DEFAULT_MODEL)):
    await ws.accept()
    loop = asyncio.get_running_loop()
    async_out: asyncio.Queue = asyncio.Queue()
    model = (model or DEFAULT_MODEL).lower()

    try:
        worker, session = hub.open_session(model, loop, async_out, mode="stream")
    except KeyError:
        await ws.send_json({"type": "error", "error": f"unknown model '{model}'",
                            "available": AVAILABLE_MODELS})
        await ws.close()
        return
    except RuntimeError as exc:
        await ws.send_json({"type": "error", "error": str(exc)})
        await ws.close()
        return
    except Exception as exc:   # model files missing / corrupt — don't 500 the socket
        log.exception("Failed to load model '%s'", model)
        await ws.send_json({"type": "error",
                            "error": f"model '{model}' failed to load: {exc}"})
        await ws.close()
        return

    await ws.send_json({"type": "ready", "model": model, "session": session.sid})

    async def sender():
        while True:
            event = await async_out.get()
            await ws.send_json(event)

    send_task = asyncio.create_task(sender())
    try:
        while True:
            msg = await ws.receive()
            if msg.get("type") == "websocket.disconnect":
                break
            data = msg.get("bytes")
            if data:
                samples = (np.frombuffer(data, dtype=np.int16)
                           .astype(np.float32) / 32768.0)
                if samples.size:
                    session.feed(samples)
                continue
            text = msg.get("text")
            if text == "eof":
                session.end_input()
    except WebSocketDisconnect:
        pass
    except Exception as exc:
        log.warning("ws session %s error: %s", session.sid, exc)
    finally:
        send_task.cancel()
        hub.close_session(worker, session)


# ---------------------------------------------------------------------------
# File (non-streaming) endpoint
# ---------------------------------------------------------------------------

def _read_upload_to_16k(raw: bytes) -> np.ndarray:
    """Decode uploaded audio bytes to mono float32 @ 16 kHz using WaveReader."""
    suffix = ".wav"
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
        tmp.write(raw)
        tmp_path = tmp.name
    try:
        wave = WaveReader.read_wave(tmp_path, target_sample_rate=SAMPLE_RATE)
        return np.asarray(wave.samples, dtype=np.float32)
    finally:
        try:
            os.unlink(tmp_path)
        except OSError:
            pass


@app.post("/transcribe")
async def transcribe(
    file: UploadFile = File(...),
    model: str = Query(DEFAULT_MODEL),
):
    model = (model or DEFAULT_MODEL).lower()
    raw = await file.read()
    if not raw:
        return JSONResponse({"error": "empty upload"}, status_code=400)

    try:
        samples = await asyncio.to_thread(_read_upload_to_16k, raw)
    except Exception as exc:
        return JSONResponse(
            {"error": f"could not decode audio: {exc}"}, status_code=400)

    audio_seconds = len(samples) / SAMPLE_RATE
    loop = asyncio.get_running_loop()
    async_out: asyncio.Queue = asyncio.Queue()

    try:
        worker, session = hub.open_session(model, loop, async_out, mode="file")
    except KeyError:
        return JSONResponse(
            {"error": f"unknown model '{model}'", "available": AVAILABLE_MODELS},
            status_code=400)
    except RuntimeError as exc:
        return JSONResponse({"error": str(exc)}, status_code=503)
    except Exception as exc:   # model files missing / corrupt
        log.exception("Failed to load model '%s'", model)
        return JSONResponse(
            {"error": f"model '{model}' failed to load: {exc}"}, status_code=500)

    # Feed the whole file in 100 ms chunks through the shared scheduler,
    # then signal end-of-input and await the eof event.
    for start in range(0, len(samples), CHUNK_SIZE):
        session.feed(samples[start:start + CHUNK_SIZE])
    session.end_input()

    segments: list = []
    transcript = ""
    timeout = 30.0 + audio_seconds * 2.0
    try:
        while True:
            event = await asyncio.wait_for(async_out.get(), timeout=timeout)
            if event["type"] == "final":
                segments.append(event["text"])
            elif event["type"] == "eof":
                transcript = event["transcript"]
                break
    except asyncio.TimeoutError:
        hub.close_session(worker, session)
        return JSONResponse({"error": "transcription timed out"}, status_code=504)

    hub.close_session(worker, session)
    return {
        "model": model,
        "audio_seconds": round(audio_seconds, 2),
        "transcript": transcript,
        "segments": segments,
    }


# ---------------------------------------------------------------------------
# Browser demo page
# ---------------------------------------------------------------------------

@app.get("/", response_class=HTMLResponse)
async def index():
    options = "\n".join(
        f'<option value="{m}">{m}</option>' for m in AVAILABLE_MODELS
    ) or f'<option value="{DEFAULT_MODEL}">{DEFAULT_MODEL}</option>'
    return HTMLResponse(_INDEX_HTML.replace("__MODEL_OPTIONS__", options)
                        .replace("__DEFAULT_MODEL__", DEFAULT_MODEL))


_INDEX_HTML = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width, initial-scale=1"/>
<title>Speech-to-Text demo</title>
<style>
  :root { color-scheme: light dark; }
  body { font-family: system-ui, sans-serif; max-width: 820px; margin: 2rem auto;
         padding: 0 1rem; line-height: 1.5; }
  h1 { font-size: 1.4rem; }
  .row { display: flex; gap: .6rem; align-items: center; flex-wrap: wrap; margin: .8rem 0; }
  button { padding: .5rem 1rem; font-size: 1rem; border-radius: .5rem; border: 1px solid #8888;
           cursor: pointer; background: #2563eb; color: #fff; }
  button.stop { background: #dc2626; }
  button:disabled { opacity: .5; cursor: not-allowed; }
  select, input[type=file] { padding: .4rem; font-size: 1rem; }
  #status { font-size: .9rem; opacity: .8; }
  .dot { display:inline-block; width:.7rem; height:.7rem; border-radius:50%; background:#999;
         margin-right:.4rem; vertical-align: middle; }
  .dot.live { background:#16a34a; } .dot.err { background:#dc2626; }
  #transcript, #fileOut { white-space: pre-wrap; border: 1px solid #8884; border-radius: .5rem;
         padding: 1rem; min-height: 4rem; margin-top: .4rem; background: #8881; }
  .partial { opacity: .6; }
  fieldset { border: 1px solid #8884; border-radius: .6rem; margin: 1.2rem 0; }
  legend { padding: 0 .4rem; font-weight: 600; }
  small { opacity: .7; }
</style>
</head>
<body>
<h1>🎙️ Speech-to-Text — live demo</h1>
<p><small>Streaming + file transcription served through a batching scheduler.
Open this page on several devices at once — they all share one server.</small></p>

<div class="row">
  <label>Model:
    <select id="model">__MODEL_OPTIONS__</select>
  </label>
</div>

<fieldset>
  <legend>Live microphone (streaming)</legend>
  <div class="row">
    <button id="start">Start</button>
    <button id="stop" class="stop" disabled>Stop</button>
    <span id="status"><span class="dot" id="dot"></span>idle</span>
  </div>
  <div id="transcript"></div>
</fieldset>

<fieldset>
  <legend>File upload (non-streaming)</legend>
  <div class="row">
    <input type="file" id="file" accept="audio/*"/>
    <button id="upload">Transcribe file</button>
  </div>
  <div id="fileOut"><small>Pick a WAV (or other audio) file and press Transcribe.</small></div>
</fieldset>

<script>
const TARGET_SR = 16000;
let ws=null, audioCtx=null, node=null, source=null, stream=null;
const $ = id => document.getElementById(id);
const finals = [];

function setStatus(text, cls){ $('status').innerHTML =
  '<span class="dot '+(cls||'')+'" id="dot"></span>'+text; }

function render(partial){
  let html = finals.map((t,i)=>(i)+': '+t).join('\n');
  if(partial){ html += (html?'\n':'') + '<span class="partial">'+finals.length+': '+partial+'</span>'; }
  $('transcript').innerHTML = html || '<small>Listening…</small>';
}

// Downsample a Float32 buffer from srIn to 16 kHz, return Int16 PCM.
function toInt16_16k(f32, srIn){
  const ratio = srIn / TARGET_SR;
  const outLen = Math.floor(f32.length / ratio);
  const out = new Int16Array(outLen);
  for(let i=0;i<outLen;i++){
    const s = f32[Math.floor(i*ratio)] || 0;
    out[i] = Math.max(-1, Math.min(1, s)) * 0x7fff;
  }
  return out;
}

async function start(){
  finals.length = 0; render('');
  const model = $('model').value;
  const proto = location.protocol === 'https:' ? 'wss' : 'ws';
  ws = new WebSocket(proto+'://'+location.host+'/ws/stream?model='+encodeURIComponent(model));
  ws.binaryType = 'arraybuffer';

  ws.onopen = async () => {
    try {
      stream = await navigator.mediaDevices.getUserMedia({audio:{channelCount:1}});
    } catch(e){ setStatus('mic denied: '+e.message,'err'); ws.close(); return; }
    audioCtx = new (window.AudioContext||window.webkitAudioContext)();
    source = audioCtx.createMediaStreamSource(stream);
    node = audioCtx.createScriptProcessor(4096, 1, 1);
    const srIn = audioCtx.sampleRate;
    node.onaudioprocess = e => {
      if(!ws || ws.readyState!==1) return;
      const pcm = toInt16_16k(e.inputBuffer.getChannelData(0), srIn);
      ws.send(pcm.buffer);
    };
    source.connect(node);
    const sink = audioCtx.createGain(); sink.gain.value = 0;
    node.connect(sink); sink.connect(audioCtx.destination);
    setStatus('recording','live');
    $('start').disabled = true; $('stop').disabled = false;
  };

  ws.onmessage = ev => {
    const m = JSON.parse(ev.data);
    if(m.type==='partial'){ render(m.text); }
    else if(m.type==='final'){ finals.push(m.text); render(''); }
    else if(m.type==='error'){ setStatus('error: '+m.error,'err'); }
    else if(m.type==='ready'){ setStatus('recording ('+m.model+')','live'); }
  };
  ws.onerror = () => setStatus('connection error','err');
  ws.onclose = () => { setStatus('stopped'); $('start').disabled=false; $('stop').disabled=true; };
}

function stop(){
  try { if(node){node.disconnect(); node.onaudioprocess=null;} } catch(e){}
  try { if(source) source.disconnect(); } catch(e){}
  try { if(stream) stream.getTracks().forEach(t=>t.stop()); } catch(e){}
  try { if(audioCtx) audioCtx.close(); } catch(e){}
  try { if(ws && ws.readyState===1){ ws.send('eof'); ws.close(); } } catch(e){}
  $('start').disabled=false; $('stop').disabled=true;
}

$('start').onclick = start;
$('stop').onclick = stop;

$('upload').onclick = async () => {
  const f = $('file').files[0];
  if(!f){ $('fileOut').textContent = 'Choose a file first.'; return; }
  const model = $('model').value;
  $('fileOut').textContent = 'Uploading & transcribing…';
  const fd = new FormData(); fd.append('file', f);
  try {
    const res = await fetch('/transcribe?model='+encodeURIComponent(model),
                            {method:'POST', body:fd});
    const j = await res.json();
    if(j.error){ $('fileOut').textContent = 'Error: '+j.error; return; }
    $('fileOut').textContent =
      '['+j.audio_seconds+'s @ '+j.model+']\n\n'+(j.transcript || '(no speech recognised)');
  } catch(e){ $('fileOut').textContent = 'Request failed: '+e.message; }
};
</script>
</body>
</html>
"""


if __name__ == "__main__":
    import uvicorn
    host = os.environ.get("S2T_HOST", "0.0.0.0")
    port = _env_int("S2T_PORT", 8000)

    # TLS: set S2T_SSL_CERT + S2T_SSL_KEY to serve HTTPS/WSS. Required for
    # microphone capture from any device other than localhost, because browsers
    # only allow getUserMedia in a "secure context". Generate a self-signed
    # pair with ./gen_cert.sh (includes this machine's LAN IP as a SAN).
    ssl_cert = os.environ.get("S2T_SSL_CERT", "").strip()
    ssl_key = os.environ.get("S2T_SSL_KEY", "").strip()

    run_kwargs = dict(host=host, port=port, log_level="info")
    scheme = "http"
    if ssl_cert or ssl_key:
        if not (ssl_cert and ssl_key):
            log.error("Set BOTH S2T_SSL_CERT and S2T_SSL_KEY to enable HTTPS.")
            raise SystemExit(1)
        if not (os.path.exists(ssl_cert) and os.path.exists(ssl_key)):
            log.error("TLS cert/key not found: %s / %s (run ./gen_cert.sh)",
                      ssl_cert, ssl_key)
            raise SystemExit(1)
        run_kwargs["ssl_certfile"] = ssl_cert
        run_kwargs["ssl_keyfile"] = ssl_key
        scheme = "https"

    log.info("Available models: %s | default: %s", AVAILABLE_MODELS, DEFAULT_MODEL)
    log.info("Serving %s://%s:%d", scheme, host, port)
    if scheme == "http":
        log.warning("HTTP mode: microphone works only on localhost. For other "
                    "devices, enable TLS (./gen_cert.sh then set S2T_SSL_CERT/KEY).")
    uvicorn.run(app, **run_kwargs)
