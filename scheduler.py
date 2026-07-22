"""
scheduler.py
============
Dynamic-batching request scheduler for concurrent streaming + non-streaming ASR.

Design
------
Every request — whether a live WebSocket session or an uploaded file — becomes a
``Session`` that owns exactly one sherpa-onnx ``OnlineStream``. All streams for a
given model are owned by a single ``ModelWorker`` background thread. On every tick
(~10 ms) that worker:

    1. drains any audio queued by request handlers into its streams,
    2. collects every stream that is ``is_ready()``,
    3. runs them together in ONE batched ``decode_streams()`` inference call,
    4. emits partial / final / eof events back to each handler.

This is the "request scheduling + concurrent execution" layer: many simultaneous
speakers share the same encoder forward-pass, instead of one pass per speaker.

Handlers never touch streams directly (sherpa streams are not safe to mutate from
multiple threads). They only:
    - push audio via ``Session.feed()`` / ``Session.end_input()``   (thread-safe queue)
    - receive result events via ``Session.async_out``               (asyncio.Queue)

The worker delivers events onto the handler's asyncio loop via
``loop.call_soon_threadsafe`` so the async server code can simply ``await`` them.
"""

import time
import uuid
import queue
import logging
import threading
from collections import defaultdict

import numpy as np

from config import (
    OnlineRecognizerConfig,
    EndpointConfig,
    EndpointRule,
    OnlineLMConfig,
    get_feature_config,
)
from streaming_recognize import (
    OnlineRecognizer,
    OnlineStream,
    get_model_config,
    _MODEL_TYPES,
)

log = logging.getLogger("pramiteeh.scheduler")

SAMPLE_RATE = 16000              # models are trained at 16 kHz
CHUNK_SIZE = 1600                # 100 ms — the granularity we feed audio in
_TICK = 0.01                     # scheduler wake interval when idle (seconds)

# name -> integer model type index (inverse of streaming_recognize._MODEL_TYPES)
MODEL_NAME_TO_TYPE = {name: idx for idx, name in _MODEL_TYPES.items()}


# ---------------------------------------------------------------------------
# Metrics — Prometheus if available, always-on plain counters for /stats JSON
# ---------------------------------------------------------------------------

class _Metrics:
    """Thread-safe counters. Mirrors to Prometheus when prometheus_client exists."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.active_by_model: dict = defaultdict(int)
        self.sessions_total_by_model: dict = defaultdict(int)
        self.batches_total = 0
        self.decoded_streams_total = 0
        self.audio_seconds_total = 0.0
        self.decode_seconds_total = 0.0
        self.rejected_total = 0

        self.prometheus = False
        try:
            from prometheus_client import Counter, Gauge, Histogram

            self._p_active = Gauge(
                "s2t_active_sessions", "Currently active sessions", ["model"]
            )
            self._p_sessions = Counter(
                "s2t_sessions_total", "Sessions opened", ["model", "mode"]
            )
            self._p_rejected = Counter(
                "s2t_rejected_total", "Sessions rejected (at capacity)"
            )
            self._p_batches = Counter(
                "s2t_decode_batches_total", "Batched decode_streams() calls", ["model"]
            )
            self._p_batch_size = Histogram(
                "s2t_decode_batch_size", "Streams per batched decode call",
                ["model"], buckets=(1, 2, 4, 8, 12, 16, 24, 32, 48, 64),
            )
            self._p_decode_latency = Histogram(
                "s2t_decode_seconds", "Wall time per batched decode call", ["model"],
                buckets=(0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1.0),
            )
            self._p_audio = Counter(
                "s2t_audio_seconds_total", "Seconds of audio ingested", ["model"]
            )
            self.prometheus = True
        except Exception as exc:  # prometheus_client not installed
            log.info("prometheus_client unavailable (%s); /metrics disabled.", exc)

    def session_started(self, model: str, mode: str) -> None:
        with self._lock:
            self.active_by_model[model] += 1
            self.sessions_total_by_model[model] += 1
        if self.prometheus:
            self._p_active.labels(model).inc()
            self._p_sessions.labels(model, mode).inc()

    def session_ended(self, model: str) -> None:
        with self._lock:
            self.active_by_model[model] = max(0, self.active_by_model[model] - 1)
        if self.prometheus:
            self._p_active.labels(model).dec()

    def rejected(self) -> None:
        with self._lock:
            self.rejected_total += 1
        if self.prometheus:
            self._p_rejected.inc()

    def batch(self, model: str, size: int, seconds: float) -> None:
        with self._lock:
            self.batches_total += 1
            self.decoded_streams_total += size
            self.decode_seconds_total += seconds
        if self.prometheus:
            self._p_batches.labels(model).inc()
            self._p_batch_size.labels(model).observe(size)
            self._p_decode_latency.labels(model).observe(seconds)

    def audio(self, model: str, seconds: float) -> None:
        with self._lock:
            self.audio_seconds_total += seconds
        if self.prometheus:
            self._p_audio.labels(model).inc(seconds)

    def snapshot(self) -> dict:
        with self._lock:
            return {
                "active_sessions": dict(self.active_by_model),
                "active_total": sum(self.active_by_model.values()),
                "sessions_total": dict(self.sessions_total_by_model),
                "decode_batches_total": self.batches_total,
                "decoded_streams_total": self.decoded_streams_total,
                "avg_batch_size": (
                    round(self.decoded_streams_total / self.batches_total, 2)
                    if self.batches_total else 0.0
                ),
                "audio_seconds_total": round(self.audio_seconds_total, 1),
                "decode_seconds_total": round(self.decode_seconds_total, 3),
                "rejected_total": self.rejected_total,
                "prometheus": self.prometheus,
            }


METRICS = _Metrics()


# ---------------------------------------------------------------------------
# Recognizer construction (independent of the mic app — no sounddevice import)
# ---------------------------------------------------------------------------

def build_recognizer(
    model_type: int,
    *,
    num_threads: int,
    provider: str,
    decoding_method: str = "greedy_search",
    max_active_paths: int = 4,
    hotwords_file: str = "",
    hotwords_score: float = 1.5,
    enable_endpoint: bool = True,
) -> OnlineRecognizer:
    """Build an OnlineRecognizer for a model index. Mirrors main.init_model()
    defaults (Telugu/English/Hindi/Tamil Zipformer2 transducers) but without
    pulling in the microphone/sounddevice code path, so it is safe on a headless
    server."""
    feat = get_feature_config(sample_rate=SAMPLE_RATE, feature_dim=80)

    model_config = get_model_config(type=model_type)
    model_config.num_threads = num_threads
    model_config.provider = provider

    endpoint_config = EndpointConfig(
        rule1=EndpointRule(must_contain_nonsilence=False, min_trailing_silence=2.4,
                           min_utterance_length=0.0),
        rule2=EndpointRule(must_contain_nonsilence=True, min_trailing_silence=1.4,
                           min_utterance_length=0.0),
        rule3=EndpointRule(must_contain_nonsilence=False, min_trailing_silence=0.0,
                           min_utterance_length=20.0),
    )

    config = OnlineRecognizerConfig(
        feat_config=feat,
        model_config=model_config,
        lm_config=OnlineLMConfig(),
        endpoint_config=endpoint_config,
        enable_endpoint=enable_endpoint,
        decoding_method=decoding_method,
        max_active_paths=max_active_paths,
        hotwords_file=hotwords_file,
        hotwords_score=hotwords_score,
    )
    return OnlineRecognizer(config=config)


# ---------------------------------------------------------------------------
# Session — one request (stream or file), owns one OnlineStream
# ---------------------------------------------------------------------------

class Session:
    """A single recognition request. Handlers feed audio and receive events;
    the ModelWorker owns the actual stream and does all decoding."""

    def __init__(self, sid: str, model: str, stream: OnlineStream,
                 loop, async_out, mode: str) -> None:
        self.sid = sid
        self.model = model
        self.stream = stream
        self.mode = mode                 # "stream" (live) | "file" (offline)
        self._loop = loop                # asyncio loop of the owning handler
        self._async_out = async_out      # asyncio.Queue the handler awaits

        self.in_q: "queue.Queue" = queue.Queue()   # audio chunks; None = input done
        self.input_finished = False
        self.finalized = False
        self.closed = False

        self.idx = 0                     # utterance index
        self.segments: list = []         # committed final texts
        self.last_partial = ""           # last emitted partial (dedupe)
        self.created = time.monotonic()

    # -- handler side (any thread / async) ---------------------------------
    def feed(self, samples: np.ndarray) -> None:
        self.in_q.put(samples)

    def end_input(self) -> None:
        self.in_q.put(None)

    # -- worker side -------------------------------------------------------
    def emit(self, event: dict) -> None:
        """Deliver an event onto the handler's asyncio loop, thread-safely."""
        try:
            self._loop.call_soon_threadsafe(self._async_out.put_nowait, event)
        except RuntimeError:
            pass  # loop already closed (handler gone)


# ---------------------------------------------------------------------------
# ModelWorker — one background thread per model, does the batched scheduling
# ---------------------------------------------------------------------------

class ModelWorker:
    def __init__(self, model_name: str, recognizer: OnlineRecognizer,
                 max_batch: int = 16, tick: float = _TICK) -> None:
        self.model = model_name
        self.rec = recognizer
        self.max_batch = max_batch
        self.tick = tick

        self._sessions: dict = {}                 # sid -> Session
        self._lock = threading.Lock()
        self._wake = threading.Event()
        self._running = True
        self._thread = threading.Thread(
            target=self._run, name=f"sched-{model_name}", daemon=True
        )
        self._thread.start()

    # -- membership --------------------------------------------------------
    def add_session(self, session: Session) -> None:
        with self._lock:
            self._sessions[session.sid] = session
        self._wake.set()

    def remove_session(self, sid: str) -> None:
        with self._lock:
            self._sessions.pop(sid, None)

    def stop(self) -> None:
        self._running = False
        self._wake.set()
        self._thread.join(timeout=2.0)

    # -- main loop ---------------------------------------------------------
    def _run(self) -> None:
        rec = self.rec
        while self._running:
            self._wake.wait(timeout=self.tick)
            self._wake.clear()

            with self._lock:
                sessions = list(self._sessions.values())
            if not sessions:
                continue

            # 1) ingest queued audio into each stream
            for s in sessions:
                self._ingest(s)

            # 2) collect streams that have frames ready to decode
            ready = [s for s in sessions
                     if not s.finalized and rec.is_ready(s.stream)]

            # 3) batched decode — the scheduling / concurrent-execution core
            for i in range(0, len(ready), self.max_batch):
                batch = ready[i:i + self.max_batch]
                t0 = time.monotonic()
                rec.decode_streams([s.stream for s in batch])
                METRICS.batch(self.model, len(batch), time.monotonic() - t0)

            # 4) emit partial/final results and handle endpoints
            for s in ready:
                self._process(s)

            # 5) finalize offline (file) sessions whose audio is fully decoded
            for s in sessions:
                if (s.mode == "file" and s.input_finished
                        and not s.finalized and not rec.is_ready(s.stream)):
                    self._finalize(s)

            # keep spinning while there is decoding work or pending audio
            if ready or any(not s.in_q.empty() for s in sessions):
                self._wake.set()

    # -- per-session steps (worker thread only) ----------------------------
    def _ingest(self, s: Session) -> None:
        while True:
            try:
                chunk = s.in_q.get_nowait()
            except queue.Empty:
                break
            if chunk is None:
                if not s.input_finished:
                    s.input_finished = True
                    s.stream.input_finished()
                break
            s.stream.accept_waveform(chunk, sample_rate=SAMPLE_RATE)
            METRICS.audio(self.model, len(chunk) / SAMPLE_RATE)

    def _process(self, s: Session) -> None:
        rec = self.rec
        is_endpoint = rec.is_endpoint(s.stream)
        text = rec.get_result(s.stream).text

        if text.strip() and text != s.last_partial:
            s.last_partial = text
            s.emit({"type": "partial", "utterance": s.idx, "text": text})

        if is_endpoint:
            rec.reset(s.stream)
            if text.strip():
                s.segments.append(text)
                s.emit({"type": "final", "utterance": s.idx, "text": text})
                s.idx += 1
            s.last_partial = ""

    def _finalize(self, s: Session) -> None:
        rec = self.rec
        text = rec.get_result(s.stream).text
        if text.strip() and (not s.segments or s.segments[-1] != text):
            s.segments.append(text)
            s.emit({"type": "final", "utterance": s.idx, "text": text})
            s.idx += 1
        s.finalized = True
        transcript = " ".join(seg.strip() for seg in s.segments).strip()
        s.emit({"type": "eof", "transcript": transcript})


# ---------------------------------------------------------------------------
# SchedulerHub — manages workers, lazy model loading, capacity limits
# ---------------------------------------------------------------------------

class SchedulerHub:
    def __init__(self, *, num_threads: int = 2, provider: str = "cpu",
                 max_sessions: int = 64, max_batch: int = 16,
                 preload: "list[str]" = ()) -> None:
        self.num_threads = num_threads
        self.provider = provider
        self.max_sessions = max_sessions
        self.max_batch = max_batch

        self._workers: dict = {}          # model_name -> ModelWorker
        self._load_lock = threading.Lock()
        self._slot_lock = threading.Lock()
        self._active = 0

        for name in preload:
            try:
                self.get_worker(name)
            except Exception as exc:
                log.error("Preload of model '%s' failed: %s", name, exc)

    # -- model loading -----------------------------------------------------
    def get_worker(self, model_name: str) -> ModelWorker:
        model_name = model_name.lower()
        if model_name not in MODEL_NAME_TO_TYPE:
            raise KeyError(model_name)

        worker = self._workers.get(model_name)
        if worker is not None:
            return worker

        with self._load_lock:
            worker = self._workers.get(model_name)   # double-checked
            if worker is not None:
                return worker
            log.info("Loading model '%s' (provider=%s, threads=%d) ...",
                     model_name, self.provider, self.num_threads)
            rec = build_recognizer(
                MODEL_NAME_TO_TYPE[model_name],
                num_threads=self.num_threads,
                provider=self.provider,
            )
            worker = ModelWorker(model_name, rec, max_batch=self.max_batch)
            self._workers[model_name] = worker
            log.info("Model '%s' ready.", model_name)
            return worker

    # -- capacity ----------------------------------------------------------
    def _acquire_slot(self) -> bool:
        with self._slot_lock:
            if self._active >= self.max_sessions:
                return False
            self._active += 1
            return True

    def _release_slot(self) -> None:
        with self._slot_lock:
            self._active = max(0, self._active - 1)

    # -- session lifecycle -------------------------------------------------
    def open_session(self, model_name: str, loop, async_out, mode: str):
        """Load the model if needed, reserve a slot, create a stream & session.

        Raises KeyError for an unknown model, RuntimeError when at capacity."""
        worker = self.get_worker(model_name)   # may raise KeyError
        if not self._acquire_slot():
            METRICS.rejected()
            raise RuntimeError(
                f"server at capacity ({self.max_sessions} concurrent sessions)"
            )
        try:
            sid = uuid.uuid4().hex[:12]
            stream = worker.rec.create_stream()
            session = Session(sid, model_name, stream, loop, async_out, mode)
            worker.add_session(session)
            METRICS.session_started(model_name, mode)
            return worker, session
        except Exception:
            self._release_slot()
            raise

    def close_session(self, worker: ModelWorker, session: Session) -> None:
        if session.closed:
            return
        session.closed = True
        worker.remove_session(session.sid)
        self._release_slot()
        METRICS.session_ended(session.model)

    def stats(self) -> dict:
        snap = METRICS.snapshot()
        snap.update({
            "loaded_models": sorted(self._workers.keys()),
            "max_sessions": self.max_sessions,
            "max_batch": self.max_batch,
            "provider": self.provider,
            "num_threads": self.num_threads,
        })
        return snap

    def shutdown(self) -> None:
        for worker in list(self._workers.values()):
            worker.stop()
