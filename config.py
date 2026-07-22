"""
config.py
=========
Python equivalent of:
  - FeatureConfiguration.kt  →  FeatureConfig, get_feature_config()
  - Homophone.kt             →  Homophone
  - StreamingRecognize.kt    →  all data classes (EndpointRule, EndpointConfig,
                                OnlineTransducerModelConfig, OnlineParaformerModelConfig,
                                OnlineZipformer2CtcModelConfig, OnlineNeMoCtcModelConfig,
                                OnlineModelConfig, OnlineLMConfig, OnlineCtcFstDecoderConfig,
                                OnlineRecognizerConfig, OnlineRecognizerResult)
"""

from dataclasses import dataclass, field
from typing import List


# ---------------------------------------------------------------------------
# FeatureConfiguration.kt
# ---------------------------------------------------------------------------

@dataclass
class FeatureConfig:
    """
    Mel-filterbank feature extraction settings.
    Both values must match what the model was trained with.
    """
    sample_rate: int = 16000   # sampleRate  — audio must be captured at this rate
    feature_dim: int = 80      # featureDim  — number of mel frequency bands


def get_feature_config(sample_rate: int = 16000, feature_dim: int = 80) -> FeatureConfig:
    return FeatureConfig(sample_rate=sample_rate, feature_dim=feature_dim)


# ---------------------------------------------------------------------------
# Homophone.kt
# ---------------------------------------------------------------------------

@dataclass
class Homophone:
    """
    Configuration for homophone replacement post-processing.
    Applied after recognition to correct commonly confused words.
    """
    dict_dir: str = ""    # dictDir   — unused (kept for API compatibility)
    lexicon: str = ""     # lexicon   — lexicon file for homophone replacement
    rule_fsts: str = ""   # ruleFsts  — FST rules for replacement


# ---------------------------------------------------------------------------
# StreamingRecognize.kt — EndpointRule / EndpointConfig
# ---------------------------------------------------------------------------

@dataclass
class EndpointRule:
    """
    A single endpoint detection rule.
    An endpoint is triggered when ANY of the three rules fires.

    Args:
        must_contain_nonsilence:  If True, the rule only fires after speech
                                  has been detected (prevents triggering on
                                  leading silence).
        min_trailing_silence:     Seconds of trailing silence required before
                                  this rule fires. Set 0.0 to disable.
        min_utterance_length:     Minimum utterance length in seconds before
                                  this rule can fire. Set 0.0 to disable.
    """
    must_contain_nonsilence: bool = False
    min_trailing_silence: float = 0.0
    min_utterance_length: float = 0.0


@dataclass
class EndpointConfig:
    """
    Three-rule endpoint detection configuration (mirrors Kotlin defaults exactly).

    rule1 — Silence timeout (no speech needed): fires after 2.4 s of any silence.
    rule2 — Post-speech silence: fires after 1.4 s of silence FOLLOWING speech.
    rule3 — Max utterance length: forces an endpoint after 20 s regardless.
    """
    rule1: EndpointRule = field(
        default_factory=lambda: EndpointRule(
            must_contain_nonsilence=False,
            min_trailing_silence=2.4,
            min_utterance_length=0.0,
        )
    )
    rule2: EndpointRule = field(
        default_factory=lambda: EndpointRule(
            must_contain_nonsilence=True,
            min_trailing_silence=1.4,
            min_utterance_length=0.0,
        )
    )
    rule3: EndpointRule = field(
        default_factory=lambda: EndpointRule(
            must_contain_nonsilence=False,
            min_trailing_silence=0.0,
            min_utterance_length=20.0,
        )
    )


# ---------------------------------------------------------------------------
# StreamingRecognize.kt — Model configs
# ---------------------------------------------------------------------------

@dataclass
class OnlineTransducerModelConfig:
    """
    RNN-T / Transducer model file paths.
    Used by Zipformer2, Conformer-Transducer, etc.
    """
    encoder: str = ""   # encoder.onnx — acoustic encoder (~67 MB)
    decoder: str = ""   # decoder.onnx — token prediction network
    joiner: str = ""    # joiner.onnx  — combines encoder + decoder outputs


@dataclass
class OnlineParaformerModelConfig:
    """
    Paraformer streaming model file paths (encoder-decoder, no joiner).
    """
    encoder: str = ""
    decoder: str = ""


@dataclass
class OnlineZipformer2CtcModelConfig:
    """
    Zipformer2 CTC model (single file, no separate decoder/joiner).
    """
    model: str = ""


@dataclass
class OnlineNeMoCtcModelConfig:
    """
    NVIDIA NeMo CTC model file path.
    """
    model: str = ""


@dataclass
class OnlineModelConfig:
    """
    Top-level model configuration.
    Fill in ONLY the sub-config that matches your model architecture;
    leave the others at their empty defaults.
    """
    transducer: OnlineTransducerModelConfig = field(
        default_factory=OnlineTransducerModelConfig
    )
    paraformer: OnlineParaformerModelConfig = field(
        default_factory=OnlineParaformerModelConfig
    )
    zipformer2_ctc: OnlineZipformer2CtcModelConfig = field(
        default_factory=OnlineZipformer2CtcModelConfig
    )
    nemo_ctc: OnlineNeMoCtcModelConfig = field(
        default_factory=OnlineNeMoCtcModelConfig
    )
    tokens: str = ""            # tokens.txt — vocabulary mapping token_id → character
    num_threads: int = 1        # CPU inference threads (does not affect accuracy)
    debug: bool = False         # print debug info (does not affect accuracy)
    provider: str = "cpu"       # "cpu" | "cuda" | "coreml" (does not affect accuracy)
    model_type: str = ""        # e.g. "zipformer2", "conformer" — tells sherpa which arch
    modeling_unit: str = ""     # "char" | "bpe" | "cjkchar+bpe" — token unit
    bpe_vocab: str = ""         # path to BPE vocab file (only for BPE modeling_unit)


# ---------------------------------------------------------------------------
# StreamingRecognize.kt — LM / FST decoder
# ---------------------------------------------------------------------------

@dataclass
class OnlineLMConfig:
    """
    External language model for rescoring hypotheses.
    Higher scale = LM has more influence over acoustic model.
    """
    model: str = ""       # .onnx LM model path
    scale: float = 0.5    # interpolation weight between acoustic and LM scores


@dataclass
class OnlineCtcFstDecoderConfig:
    """
    FST (Finite State Transducer) graph-based CTC decoder.
    Constrains output to a known vocabulary / grammar.
    """
    graph: str = ""         # HCLG.fst or similar graph file
    max_active: int = 3000  # max active states in beam; higher = slower but more accurate


# ---------------------------------------------------------------------------
# StreamingRecognize.kt — Top-level recognizer config
# ---------------------------------------------------------------------------

@dataclass
class OnlineRecognizerConfig:
    """
    Master configuration for the online recognizer.
    Combines all sub-configs into a single object passed to OnlineRecognizer.
    """
    feat_config: FeatureConfig = field(default_factory=FeatureConfig)
    model_config: OnlineModelConfig = field(default_factory=OnlineModelConfig)
    lm_config: OnlineLMConfig = field(default_factory=OnlineLMConfig)
    ctc_fst_decoder_config: OnlineCtcFstDecoderConfig = field(
        default_factory=OnlineCtcFstDecoderConfig
    )
    endpoint_config: EndpointConfig = field(default_factory=EndpointConfig)

    # --- Decoding ---
    enable_endpoint: bool = True                  # enableEndpoint
    decoding_method: str = "greedy_search"        # "greedy_search" | "modified_beam_search"
    max_active_paths: int = 4                     # beam size for modified_beam_search

    # --- Hotwords ---
    hotwords_file: str = ""     # path to hotwords.txt
    hotwords_score: float = 1.5 # boost score; higher = more likely to recognise hotwords

    # --- Post-processing (text normalisation) ---
    rule_fsts: str = ""         # comma-separated .fst rule files
    rule_fars: str = ""         # comma-separated .far rule archives

    # --- CTC ---
    blank_penalty: float = 0.0  # penalise blank token; reduces over-blank in CTC models


# ---------------------------------------------------------------------------
# StreamingRecognize.kt — Recognition result
# ---------------------------------------------------------------------------

@dataclass
class OnlineRecognizerResult:
    """
    Result returned by OnlineRecognizer.get_result().
    Mirrors OnlineRecognizerResult in Kotlin exactly.
    """
    text: str                    # recognised text string
    tokens: List[str]            # individual token strings
    timestamps: List[float]      # per-token timestamps in seconds
    ys_probs: List[float]        # per-token log-probabilities
