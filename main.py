"""
main.py
=======
Python equivalent of MainActivity.kt.

Kotlin original:
  - AudioRecord for microphone capture (AudioSource.MIC, 16kHz, MONO, PCM_16BIT)
  - processSamples()     — runs in a background thread, feeds audio to recognizer
  - initMicrophone()     — opens the AudioRecord with computed minimum buffer size
  - initModel()          — builds OnlineRecognizerConfig and creates OnlineRecognizer
  - onRecordButtonClick()— start / stop toggle

Python replacement:
  - sounddevice.InputStream for microphone capture (same parameters)
  - process_samples()    — runs in a background thread (threading.Thread)
  - init_model()         — same config logic as Kotlin initModel()
  - CLI argument --model to select language (replaces the UI button)

Run:
    cd python_app
    python main.py                    # default: telugu
    python main.py --model 1          # english
    python main.py --model 2          # hindi
    python main.py --model 3          # tamil
    python main.py --model 0 --decoding modified_beam_search --beam 4
    python main.py --file /path/to/audio.wav    # process a file instead of mic
"""

import sys
import queue
import logging
import argparse
import threading

import numpy as np
import sounddevice as sd

from config import OnlineRecognizerConfig
from streaming_recognize import (
    OnlineRecognizer,
    get_feature_config,
    get_model_config,
    get_endpoint_config,
    get_online_lm_config,
)
from wave_reader import WaveReader

# ---------------------------------------------------------------------------
# Logging — equivalent of Android's Log.i / Log.e / Log.w
# ---------------------------------------------------------------------------

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("pramiteeh.main")


# ---------------------------------------------------------------------------
# Audio constants — mirrors MainActivity.kt private val fields exactly
# ---------------------------------------------------------------------------

AUDIO_SOURCE       = "microphone"              # MediaRecorder.AudioSource.MIC
SAMPLE_RATE_IN_HZ  = 16000                     # sampleRateInHz = 16000
CHANNEL_CONFIG     = 1                         # AudioFormat.CHANNEL_IN_MONO (1 channel)
# AudioFormat.ENCODING_PCM_16BIT → we capture float32 and normalise, same net result
AUDIO_FORMAT       = "float32"

# Chunk duration in seconds — equivalent of interval = 0.1 in processSamples()
CHUNK_INTERVAL_SEC = 0.1
CHUNK_SIZE         = int(SAMPLE_RATE_IN_HZ * CHUNK_INTERVAL_SEC)  # 1600 samples = 100 ms


# ---------------------------------------------------------------------------
# initModel() — equivalent of MainActivity.kt private fun initModel()
# ---------------------------------------------------------------------------

def init_model(
    model_type:      int   = 0,
    decoding_method: str   = "greedy_search",
    max_active_paths: int  = 4,
    num_threads:     int   = 1,
    provider:        str   = "cpu",
    hotwords_file:   str   = "",
    hotwords_score:  float = 1.5,
    rule_fsts:       str   = "",
    rule_fars:       str   = "",
    blank_penalty:   float = 0.0,
    enable_lm:       bool  = False,
    enable_endpoint: bool  = True,
    # Endpoint rule overrides (mirrors EndpointRule defaults in Kotlin)
    ep_rule1_must_contain_nonsilence: bool  = False,
    ep_rule1_min_trailing_silence:    float = 2.4,
    ep_rule1_min_utterance_length:    float = 0.0,
    ep_rule2_must_contain_nonsilence: bool  = True,
    ep_rule2_min_trailing_silence:    float = 1.4,
    ep_rule2_min_utterance_length:    float = 0.0,
    ep_rule3_must_contain_nonsilence: bool  = False,
    ep_rule3_min_trailing_silence:    float = 0.0,
    ep_rule3_min_utterance_length:    float = 20.0,
) -> OnlineRecognizer:
    """
    Initialise the recognizer with full config control.
    Equivalent to Kotlin: private fun initModel()

    All parameters are exposed so they can be overridden from the CLI
    or by calling init_model() programmatically.
    """
    log.info(f"Selecting model type {model_type}...")

    # Feature config — getFeatureConfig(sampleRate, featureDim)
    feat_config = get_feature_config(
        sample_rate=SAMPLE_RATE_IN_HZ,
        feature_dim=80,
    )

    # Model config — getModelConfig(type)
    model_config = get_model_config(type=model_type)
    model_config.num_threads = num_threads
    model_config.provider    = provider

    # Endpoint config — getEndpointConfig() with optional overrides
    from config import EndpointConfig, EndpointRule
    endpoint_config = EndpointConfig(
        rule1=EndpointRule(
            must_contain_nonsilence=ep_rule1_must_contain_nonsilence,
            min_trailing_silence=ep_rule1_min_trailing_silence,
            min_utterance_length=ep_rule1_min_utterance_length,
        ),
        rule2=EndpointRule(
            must_contain_nonsilence=ep_rule2_must_contain_nonsilence,
            min_trailing_silence=ep_rule2_min_trailing_silence,
            min_utterance_length=ep_rule2_min_utterance_length,
        ),
        rule3=EndpointRule(
            must_contain_nonsilence=ep_rule3_must_contain_nonsilence,
            min_trailing_silence=ep_rule3_min_trailing_silence,
            min_utterance_length=ep_rule3_min_utterance_length,
        ),
    )

    # LM config — getOnlineLMConfig(type) — disabled by default
    lm_config = get_online_lm_config(model_type) if enable_lm else None
    from config import OnlineLMConfig
    lm_config = lm_config or OnlineLMConfig()

    # Assemble master config — equivalent of OnlineRecognizerConfig(...) in Kotlin
    config = OnlineRecognizerConfig(
        feat_config=feat_config,
        model_config=model_config,
        lm_config=lm_config,
        endpoint_config=endpoint_config,
        enable_endpoint=enable_endpoint,
        decoding_method=decoding_method,
        max_active_paths=max_active_paths,
        hotwords_file=hotwords_file,
        hotwords_score=hotwords_score,
        rule_fsts=rule_fsts,
        rule_fars=rule_fars,
        blank_penalty=blank_penalty,
    )

    log.info("Initialising model...")
    recognizer = OnlineRecognizer(config=config)
    log.info("Model initialisation finished.")
    return recognizer


# ---------------------------------------------------------------------------
# process_samples() — equivalent of MainActivity.kt private fun processSamples()
# ---------------------------------------------------------------------------

def process_samples(
    recognizer:  OnlineRecognizer,
    audio_queue: queue.Queue,
    sample_rate: int = SAMPLE_RATE_IN_HZ,
) -> None:
    """
    Runs in a background thread.
    Reads audio chunks from audio_queue, feeds them to the recognizer,
    and prints partial + final results to stdout.

    Equivalent to Kotlin: private fun processSamples()

    Stops when it receives None from the queue (stop signal).
    """
    log.info("Audio processing thread started.")

    stream = recognizer.create_stream()

    idx       = 0        # utterance index — equivalent of var idx: Int = 0
    last_text = ""       # last committed text — equivalent of var lastText: String = ""

    while True:
        # Block until a chunk arrives (or a stop signal)
        try:
            samples = audio_queue.get(timeout=1.0)
        except queue.Empty:
            continue

        # None is the stop signal — equivalent of checking isRecording == false
        if samples is None:
            break

        # Feed samples to stream — equivalent of stream.acceptWaveform(samples, sampleRateInHz)
        stream.accept_waveform(samples, sample_rate=sample_rate)

        # Decode all ready frames — equivalent of while (recognizer.isReady(stream)) { recognizer.decode(stream) }
        while recognizer.is_ready(stream):
            recognizer.decode(stream)

        is_endpoint = recognizer.is_endpoint(stream)
        result      = recognizer.get_result(stream)
        text        = result.text

        # Paraformer tail padding — equivalent of Kotlin lines 152–158
        # Flushes the encoder when an endpoint fires with a Paraformer model
        if is_endpoint and recognizer.config.model_config.paraformer.encoder:
            tail_samples = np.zeros(int(0.8 * sample_rate), dtype=np.float32)
            stream.accept_waveform(tail_samples, sample_rate=sample_rate)
            while recognizer.is_ready(stream):
                recognizer.decode(stream)
            result = recognizer.get_result(stream)
            text   = result.text

        # Build display text — equivalent of Kotlin lines 160–177
        text_to_display = last_text

        if text.strip():
            if last_text:
                text_to_display = f"{last_text}\n{idx}: {text}"
            else:
                text_to_display = f"{idx}: {text}"

        # Print partial result in-place (overwrite same line)
        # Equivalent of runOnUiThread { resultTextView.text = textToDisplay }
        if text_to_display != last_text:
            print(f"\r{text_to_display}", end="", flush=True)

        # Endpoint reached — commit result and reset stream
        if is_endpoint:
            recognizer.reset(stream)
            if text.strip():
                last_text = f"{last_text}\n{idx}: {text}" if last_text else f"{idx}: {text}"
                print(f"\n[Utterance {idx}] {text}", flush=True)
                idx += 1
            else:
                print()  # newline after blank endpoint

    stream.release()
    log.info("Audio processing thread finished.")


# ---------------------------------------------------------------------------
# process_file() — bonus: process a WAV file instead of microphone
# (No direct Kotlin equivalent — added for convenience in Python)
# ---------------------------------------------------------------------------

def process_file(recognizer: OnlineRecognizer, filepath: str) -> str:
    """
    Transcribe a WAV file and return the full recognised text.

    Simulates the streaming process by feeding the file in 100 ms chunks,
    exactly as the microphone path does.
    """
    log.info(f"Processing file: {filepath}")

    wave = WaveReader.read_wave(filepath, target_sample_rate=SAMPLE_RATE_IN_HZ)
    log.info(f"Loaded: {wave}")

    stream    = recognizer.create_stream()
    idx       = 0
    last_text = ""
    results   = []

    # Feed in 100 ms chunks — mirrors processSamples() chunk loop
    for start in range(0, len(wave.samples), CHUNK_SIZE):
        chunk = wave.samples[start: start + CHUNK_SIZE]
        stream.accept_waveform(chunk, sample_rate=wave.sample_rate)

        while recognizer.is_ready(stream):
            recognizer.decode(stream)

        is_endpoint = recognizer.is_endpoint(stream)
        result      = recognizer.get_result(stream)
        text        = result.text

        if text.strip():
            print(f"\r{idx}: {text}", end="", flush=True)

        if is_endpoint:
            recognizer.reset(stream)
            if text.strip():
                print(f"\n[Utterance {idx}] {text}", flush=True)
                results.append(text)
                idx += 1

    # Flush remaining audio
    stream.input_finished()
    while recognizer.is_ready(stream):
        recognizer.decode(stream)

    result = recognizer.get_result(stream)
    if result.text.strip():
        print(f"\n[Utterance {idx}] {result.text}", flush=True)
        results.append(result.text)

    stream.release()
    return "\n".join(results)


# ---------------------------------------------------------------------------
# Microphone recording — equivalent of initMicrophone() + onRecordButtonClick()
# ---------------------------------------------------------------------------

def start_microphone(recognizer: OnlineRecognizer) -> None:
    """
    Open the microphone and start streaming recognition.
    Equivalent to Kotlin: initMicrophone() + the recording branch of onRecordButtonClick()

    Audio parameters:
        channels    = 1          (AudioFormat.CHANNEL_IN_MONO)
        samplerate  = 16000      (sampleRateInHz)
        dtype       = float32    (normalised equivalent of PCM_16BIT / 32768.0f)
        blocksize   = 1600       (100 ms chunks at 16 kHz)
    """
    log.info(f"Minimum buffer equivalent: {CHUNK_SIZE} samples ({CHUNK_INTERVAL_SEC*1000:.0f} ms)")

    audio_queue:   queue.Queue = queue.Queue()
    is_recording:  list        = [True]   # mutable flag for the callback closure

    # Audio callback — runs on sounddevice's internal thread
    # Equivalent of AudioRecord.read() loop inside processSamples()
    def audio_callback(indata, frames, time_info, status):
        if status:
            log.warning(f"Audio status: {status}")

        # Normalise int16 range to float32 [-1, 1]
        # Kotlin equivalent: FloatArray(ret) { buffer[it] / 32768.0f }
        samples = indata[:, 0].astype(np.float32).copy()
        audio_queue.put(samples)

    # Start processing thread — equivalent of Kotlin recordingThread = thread(true) { processSamples() }
    processing_thread = threading.Thread(
        target=process_samples,
        args=(recognizer, audio_queue, SAMPLE_RATE_IN_HZ),
        daemon=True,
    )
    processing_thread.start()
    log.info("Started recording. Press Ctrl+C to stop.\n")
    print("-" * 60)

    try:
        with sd.InputStream(
            channels=CHANNEL_CONFIG,          # CHANNEL_IN_MONO = 1
            samplerate=SAMPLE_RATE_IN_HZ,    # 16000 Hz
            dtype=AUDIO_FORMAT,              # float32
            blocksize=CHUNK_SIZE,            # 1600 samples = 100 ms
            callback=audio_callback,
        ):
            while True:
                sd.sleep(100)   # keep main thread alive

    except KeyboardInterrupt:
        print()
        log.info("Stopped recording.")

    finally:
        is_recording[0] = False
        audio_queue.put(None)           # send stop signal to processing thread
        processing_thread.join()        # wait for it to finish — equivalent of recordingThread?.join()
        log.info("Processing thread joined.")


# ---------------------------------------------------------------------------
# CLI argument parser + main entry point
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Pramiteeh Speech-to-Text — Python equivalent of the Android app",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Model types:
  0 = telugu  (default)
  1 = english
  2 = hindi
  3 = tamil

Examples:
  python main.py
  python main.py --model 1
  python main.py --model 3 --decoding modified_beam_search --beam 4
  python main.py --file /path/to/audio.wav
  python main.py --hotwords ../hotwords.txt --hotwords-score 2.0
  python main.py --ep-rule2-silence 2.0   # longer pause before endpoint
        """,
    )

    # Model selection
    parser.add_argument("--model",   type=int, default=0,
                        choices=[0, 1, 2, 3],
                        help="Model type index (0=telugu, 1=english, 2=hindi, 3=tamil)")

    # Decoding
    parser.add_argument("--decoding", type=str, default="greedy_search",
                        choices=["greedy_search", "modified_beam_search"],
                        help="Decoding method (default: greedy_search)")
    parser.add_argument("--beam",     type=int, default=4,
                        help="Beam size for modified_beam_search (default: 4)")
    parser.add_argument("--blank-penalty", type=float, default=0.0,
                        help="CTC blank token penalty (default: 0.0)")

    # Hardware
    parser.add_argument("--threads",  type=int, default=1,
                        help="Number of CPU inference threads (default: 1)")
    parser.add_argument("--provider", type=str, default="cpu",
                        choices=["cpu", "cuda", "coreml"],
                        help="Execution provider (default: cpu)")

    # Hotwords
    parser.add_argument("--hotwords",       type=str,   default="",
                        help="Path to hotwords.txt file")
    parser.add_argument("--hotwords-score", type=float, default=1.5,
                        help="Hotword boost score (default: 1.5, higher = stronger boost)")

    # Post-processing
    parser.add_argument("--rule-fsts", type=str, default="",
                        help="Comma-separated .fst rule files for text normalisation")
    parser.add_argument("--rule-fars", type=str, default="",
                        help="Comma-separated .far rule archives")

    # Endpoint detection — all three rules are individually configurable
    parser.add_argument("--enable-endpoint", action="store_true", default=True,
                        help="Enable endpoint detection (default: True)")
    parser.add_argument("--no-endpoint",     action="store_false", dest="enable_endpoint",
                        help="Disable endpoint detection")

    parser.add_argument("--ep-rule1-silence", type=float, default=2.4,
                        help="rule1 min_trailing_silence in seconds (default: 2.4)")
    parser.add_argument("--ep-rule2-silence", type=float, default=1.4,
                        help="rule2 min_trailing_silence in seconds (default: 1.4)")
    parser.add_argument("--ep-rule3-length",  type=float, default=20.0,
                        help="rule3 min_utterance_length in seconds (default: 20.0)")

    # Language model
    parser.add_argument("--enable-lm", action="store_true", default=False,
                        help="Enable language model rescoring if available")

    # File mode
    parser.add_argument("--file", type=str, default=None,
                        help="Path to an audio file to transcribe (instead of microphone)")

    return parser.parse_args()


def main() -> None:
    args = parse_args()

    # Build and initialise the recognizer
    recognizer = init_model(
        model_type=args.model,
        decoding_method=args.decoding,
        max_active_paths=args.beam,
        num_threads=args.threads,
        provider=args.provider,
        hotwords_file=args.hotwords,
        hotwords_score=args.hotwords_score,
        rule_fsts=args.rule_fsts,
        rule_fars=args.rule_fars,
        blank_penalty=args.blank_penalty,
        enable_lm=args.enable_lm,
        enable_endpoint=args.enable_endpoint,
        # Endpoint rule parameters
        ep_rule1_min_trailing_silence=args.ep_rule1_silence,
        ep_rule2_min_trailing_silence=args.ep_rule2_silence,
        ep_rule3_min_utterance_length=args.ep_rule3_length,
    )

    if args.file:
        # File mode — transcribe a WAV file
        text = process_file(recognizer, args.file)
        print("\n" + "=" * 60)
        print("Final transcript:")
        print(text)
    else:
        # Microphone mode — live streaming recognition
        start_microphone(recognizer)


if __name__ == "__main__":
    main()
