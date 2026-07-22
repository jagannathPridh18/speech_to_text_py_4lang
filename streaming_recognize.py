"""
streaming_recognize.py
======================
Python equivalent of:
  - OnlineStream.kt        →  OnlineStream
  - StreamingRecognize.kt  →  OnlineRecognizer, get_model_config(),
                               get_feature_config(), get_endpoint_config(),
                               get_online_lm_config()

The Kotlin versions called native JNI (pramiteeh-jni C++ library).
This Python version uses the sherpa-onnx Python bindings, which expose
the identical underlying C++ library through Python.

API is intentionally kept as close to the Kotlin API as possible so the
logic in main.py mirrors MainActivity.kt line-for-line.

NOTE (sherpa-onnx >= ~1.11, incl. 1.13.x):
  Modern sherpa-onnx no longer exposes the raw streaming config classes
  (OnlineRecognizerConfig, OnlineModelConfig, FeatureExtractorConfig,
  EndpointConfig, ...) at the top level of the `sherpa_onnx` package.
  The only public streaming entry point is the high-level `OnlineRecognizer`
  class and its factory methods (from_transducer / from_paraformer /
  from_zipformer2_ctc / from_nemo_ctc). This module therefore builds the
  recognizer through those factory methods instead of assembling a native
  config object by hand.
"""

import inspect
import os

import sherpa_onnx

from config import (
    FeatureConfig,
    EndpointRule,
    EndpointConfig,
    OnlineTransducerModelConfig,
    OnlineParaformerModelConfig,
    OnlineZipformer2CtcModelConfig,
    OnlineNeMoCtcModelConfig,
    OnlineModelConfig,
    OnlineLMConfig,
    OnlineCtcFstDecoderConfig,
    OnlineRecognizerConfig,
    OnlineRecognizerResult,
    get_feature_config,
)


# ---------------------------------------------------------------------------
# Helper — build a sherpa-onnx OnlineRecognizer via its factory methods
# ---------------------------------------------------------------------------

def _filter_kwargs(func, kwargs: dict) -> dict:
    """
    Keep only the kwargs that `func` actually accepts.

    This makes the code robust across sherpa-onnx versions: if a particular
    build's factory method doesn't accept a given keyword (e.g. `model_type`,
    `rule_fsts`), that keyword is silently dropped instead of raising
    TypeError. If the function accepts **kwargs, everything is passed through.
    """
    params = inspect.signature(func).parameters
    if any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()):
        return kwargs
    return {k: v for k, v in kwargs.items() if k in params}


def _build_recognizer(cfg: OnlineRecognizerConfig) -> sherpa_onnx.OnlineRecognizer:
    """
    Build a sherpa-onnx OnlineRecognizer from our Python dataclass config.

    Replaces the old `_to_sherpa_config()` bridge, which assembled a raw
    `sherpa_onnx.OnlineRecognizerConfig` — a class no longer exported by
    sherpa-onnx 1.13.x. The correct factory method is selected based on which
    sub-config in `cfg.model_config` is populated.
    """
    mc = cfg.model_config

    # -- kwargs shared by every factory method -------------------------------
    common = dict(
        tokens=mc.tokens,
        num_threads=mc.num_threads,
        provider=mc.provider,
        sample_rate=cfg.feat_config.sample_rate,
        feature_dim=cfg.feat_config.feature_dim,
        decoding_method=cfg.decoding_method,
        enable_endpoint_detection=cfg.enable_endpoint,
        rule1_min_trailing_silence=cfg.endpoint_config.rule1.min_trailing_silence,
        rule2_min_trailing_silence=cfg.endpoint_config.rule2.min_trailing_silence,
        rule3_min_utterance_length=cfg.endpoint_config.rule3.min_utterance_length,
    )

    # -- optional kwargs — only sent when set, so we never pass an empty ------
    #    string where sherpa-onnx expects a real value.
    if mc.debug:
        common["debug"] = int(mc.debug)
    if mc.model_type:
        common["model_type"] = mc.model_type
    if mc.modeling_unit:
        common["modeling_unit"] = mc.modeling_unit
    if mc.bpe_vocab:
        common["bpe_vocab"] = mc.bpe_vocab
    if cfg.rule_fsts:
        common["rule_fsts"] = cfg.rule_fsts
    if cfg.rule_fars:
        common["rule_fars"] = cfg.rule_fars

    # -- Transducer (Zipformer2 / Conformer-T) -------------------------------
    if mc.transducer.encoder:
        kwargs = dict(
            encoder=mc.transducer.encoder,
            decoder=mc.transducer.decoder,
            joiner=mc.transducer.joiner,
            max_active_paths=cfg.max_active_paths,
            hotwords_file=cfg.hotwords_file,
            hotwords_score=cfg.hotwords_score,
            blank_penalty=cfg.blank_penalty,
            **common,
        )
        if cfg.lm_config.model:
            kwargs["lm"] = cfg.lm_config.model
            kwargs["lm_scale"] = cfg.lm_config.scale
        factory = sherpa_onnx.OnlineRecognizer.from_transducer

    # -- Paraformer ----------------------------------------------------------
    elif mc.paraformer.encoder:
        kwargs = dict(
            encoder=mc.paraformer.encoder,
            decoder=mc.paraformer.decoder,
            **common,
        )
        factory = sherpa_onnx.OnlineRecognizer.from_paraformer

    # -- Zipformer2 CTC ------------------------------------------------------
    elif mc.zipformer2_ctc.model:
        kwargs = dict(
            model=mc.zipformer2_ctc.model,
            **common,
        )
        factory = sherpa_onnx.OnlineRecognizer.from_zipformer2_ctc

    # -- NeMo CTC ------------------------------------------------------------
    elif mc.nemo_ctc.model:
        kwargs = dict(
            model=mc.nemo_ctc.model,
            **common,
        )
        factory = sherpa_onnx.OnlineRecognizer.from_nemo_ctc

    else:
        raise ValueError(
            "No model files configured: set encoder/decoder(/joiner) or a CTC "
            "model path in OnlineModelConfig before creating the recognizer."
        )

    return factory(**_filter_kwargs(factory, kwargs))


# ---------------------------------------------------------------------------
# OnlineStream — equivalent of OnlineStream.kt
# ---------------------------------------------------------------------------

class OnlineStream:
    """
    Python equivalent of OnlineStream.kt.

    Kotlin original used a native ptr (Long) to reference a C++ object.
    Here we simply wrap the sherpa-onnx Python stream object.

    Usage:
        stream = recognizer.create_stream()
        stream.accept_waveform(samples, sample_rate=16000)
        stream.release()   # optional; Python GC handles cleanup
    """

    def __init__(self, sherpa_stream: sherpa_onnx.OnlineStream) -> None:
        self._stream = sherpa_stream

    def accept_waveform(self, samples, sample_rate: int) -> None:
        """
        Feed audio samples into the stream.
        Equivalent to Kotlin: stream.acceptWaveform(samples, sampleRate)

        Args:
            samples:     float32 numpy array, values in [-1.0, +1.0].
            sample_rate: must match FeatureConfig.sample_rate (16000).
        """
        self._stream.accept_waveform(sample_rate=sample_rate, waveform=samples)

    def input_finished(self) -> None:
        """
        Signal that no more audio will be sent.
        Equivalent to Kotlin: stream.inputFinished()
        Call this when processing a file (not needed for live microphone use).
        """
        self._stream.input_finished()

    def release(self) -> None:
        """
        Release the stream.
        Equivalent to Kotlin: stream.release()
        Python's GC handles deallocation automatically, so this is a no-op
        but is kept for API compatibility with the Kotlin version.
        """
        pass  # Python GC handles C++ object lifetime via sherpa-onnx


# ---------------------------------------------------------------------------
# OnlineRecognizer — equivalent of OnlineRecognizer class in StreamingRecognize.kt
# ---------------------------------------------------------------------------

class OnlineRecognizer:
    """
    Python equivalent of the OnlineRecognizer class in StreamingRecognize.kt.

    Usage:
        recognizer = OnlineRecognizer(config)
        stream     = recognizer.create_stream()

        # feed audio in chunks
        stream.accept_waveform(chunk, sample_rate=16000)
        while recognizer.is_ready(stream):
            recognizer.decode(stream)

        result = recognizer.get_result(stream)
        print(result.text)

        if recognizer.is_endpoint(stream):
            recognizer.reset(stream)
    """

    def __init__(self, config: OnlineRecognizerConfig) -> None:
        """
        Equivalent of Kotlin:
            OnlineRecognizer(assetManager = application.assets, config = config)

        Args:
            config: OnlineRecognizerConfig dataclass (from config.py).
        """
        self.config = config
        self._recognizer = _build_recognizer(config)

    def create_stream(self, hotwords: str = "") -> OnlineStream:
        """
        Create a new recognition stream.
        Equivalent to Kotlin: recognizer.createStream(hotwords)

        Each utterance / recording session should use a fresh stream.
        Pass hotwords to override the global hotwordsFile for this stream only.
        """
        if hotwords:
            stream = self._recognizer.create_stream(hotwords)
        else:
            stream = self._recognizer.create_stream()
        return OnlineStream(stream)

    def reset(self, stream: OnlineStream) -> None:
        """
        Reset stream state after an endpoint.
        Equivalent to Kotlin: recognizer.reset(stream)

        Clears the recognition hypothesis so the next utterance starts fresh.
        """
        self._recognizer.reset(stream._stream)

    def decode(self, stream: OnlineStream) -> None:
        """
        Decode one chunk of buffered audio.
        Equivalent to Kotlin: recognizer.decode(stream)

        Call in a loop while is_ready() returns True.
        """
        self._recognizer.decode_stream(stream._stream)

    def decode_streams(self, streams: "list[OnlineStream]") -> None:
        """
        Decode many streams together in a single batched inference call.

        This is the batching primitive the serving layer relies on: instead of
        one encoder forward-pass per stream, all currently-ready streams are
        packed into one call, so concurrent sessions share the same inference.
        Equivalent to sherpa-onnx's native OnlineRecognizer.decode_streams().

        Args:
            streams: list of OnlineStream wrappers, each already known to be
                     is_ready(). An empty list is a no-op.
        """
        if not streams:
            return
        self._recognizer.decode_streams([s._stream for s in streams])

    def is_endpoint(self, stream: OnlineStream) -> bool:
        """
        Check whether an endpoint has been detected.
        Equivalent to Kotlin: recognizer.isEndpoint(stream)

        Returns True when one of the three EndpointRules has fired.
        """
        return self._recognizer.is_endpoint(stream._stream)

    def is_ready(self, stream: OnlineStream) -> bool:
        """
        Check whether there is buffered audio ready to decode.
        Equivalent to Kotlin: recognizer.isReady(stream)

        Returns True when the encoder has enough frames to run inference.
        """
        return self._recognizer.is_ready(stream._stream)

    def get_result(self, stream: OnlineStream) -> OnlineRecognizerResult:
        """
        Get the current recognition result.
        Equivalent to Kotlin: recognizer.getResult(stream)

        Returns an OnlineRecognizerResult with text, tokens, timestamps, ys_probs.
        Can be called at any time — returns partial results during speech.
        """
        result = self._recognizer.get_result_all(stream._stream)

        # ys_probs may not exist in all sherpa-onnx builds
        ys_probs = list(getattr(result, "ys_probs", []) or [])

        return OnlineRecognizerResult(
            text=result.text,
            tokens=list(result.tokens) if result.tokens else [],
            timestamps=list(result.timestamps) if result.timestamps else [],
            ys_probs=ys_probs,
        )


# ---------------------------------------------------------------------------
# Factory functions — equivalent of top-level functions in StreamingRecognize.kt
# ---------------------------------------------------------------------------

# Model assets directory. Resolved absolutely so the server works from any cwd.
# Override with S2T_ASSETS_DIR; otherwise look next to this file, then one level up
# (the layout when this module lived in a python_app/ subdirectory).
_HERE = os.path.dirname(os.path.abspath(__file__))


def _find_assets_dir() -> str:
    env = os.environ.get("S2T_ASSETS_DIR")
    if env:
        return os.path.abspath(env)
    candidates = (
        os.path.join(_HERE, "app", "src", "main", "assets"),
        os.path.join(_HERE, os.pardir, "app", "src", "main", "assets"),
    )
    for path in candidates:
        if os.path.isdir(path):
            return os.path.abspath(path)
    return os.path.abspath(candidates[0])   # report the expected location on failure


_ASSETS_DIR = _find_assets_dir()

# Supported model types — add new languages here
_MODEL_TYPES = {
    0: "telugu",
    1: "english",
    2: "hindi",
    3: "tamil",
}


def get_model_config(type: int) -> OnlineModelConfig:
    """
    Return an OnlineModelConfig for a given model type index.
    Equivalent to Kotlin: fun getModelConfig(type: Int): OnlineModelConfig?

    Args:
        type: Integer index selecting the language model.
              0 = telugu, 1 = english, 2 = hindi, 3 = tamil

    Returns:
        OnlineModelConfig with file paths filled in.

    Raises:
        ValueError: if type is not a recognised model index.
    """
    if type not in _MODEL_TYPES:
        raise ValueError(
            f"Unknown model type {type}. "
            f"Valid types: {list(_MODEL_TYPES.keys())} "
            f"({list(_MODEL_TYPES.values())})"
        )

    language = _MODEL_TYPES[type]
    model_dir = f"{_ASSETS_DIR}/{language}"

    return OnlineModelConfig(
        transducer=OnlineTransducerModelConfig(
            encoder=f"{model_dir}/encoder.onnx",
            decoder=f"{model_dir}/decoder.onnx",
            joiner=f"{model_dir}/joiner.onnx",
        ),
        tokens=f"{model_dir}/tokens.txt",
        model_type="zipformer2",   # all bundled models use Zipformer2 architecture
    )


def get_online_lm_config(type: int) -> OnlineLMConfig:
    """
    Return a language model config for rescoring.
    Equivalent to Kotlin: fun getOnlineLMConfig(type: Int): OnlineLMConfig

    Only used if you have a trained LM (.onnx) alongside the acoustic model.
    Returns an empty (disabled) config if no LM is available.
    """
    if type in _MODEL_TYPES:
        language = _MODEL_TYPES[type]
        model_dir = f"{_ASSETS_DIR}/{language}"
        lm_path = f"{model_dir}/state_epoch.onnx"

        import os
        if os.path.exists(lm_path):
            return OnlineLMConfig(
                model=lm_path,
                scale=0.5,
            )

    return OnlineLMConfig()   # empty = LM disabled


def get_endpoint_config() -> EndpointConfig:
    """
    Return the default three-rule endpoint config.
    Equivalent to Kotlin: fun getEndpointConfig(): EndpointConfig

    Defaults match the Kotlin app exactly:
      rule1: 2.4 s silence (any context)
      rule2: 1.4 s silence after speech
      rule3: 20 s max utterance length
    """
    return EndpointConfig(
        rule1=EndpointRule(must_contain_nonsilence=False, min_trailing_silence=2.4, min_utterance_length=0.0),
        rule2=EndpointRule(must_contain_nonsilence=True,  min_trailing_silence=1.4, min_utterance_length=0.0),
        rule3=EndpointRule(must_contain_nonsilence=False, min_trailing_silence=0.0, min_utterance_length=20.0),
    )