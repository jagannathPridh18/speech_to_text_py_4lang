"""
wave_reader.py
==============
Python equivalent of WaveReader.kt.

Kotlin original:
  data class WaveData(val samples: FloatArray, val sampleRate: Int)
  class WaveReader {
      companion object {
          fun readWave(assetManager, filename): WaveData
          fun readWave(filename): WaveData
          external fun readWaveFromAsset(assetManager, filename): Array<Any>
          external fun readWaveFromFile(filename): Array<Any>
      }
  }

The Kotlin version called native JNI to read WAV files.
This Python version uses soundfile, which supports WAV, FLAC, OGG, and more.
"""

import os
import numpy as np
from dataclasses import dataclass
from typing import Optional

try:
    import soundfile as sf
    _SOUNDFILE_AVAILABLE = True
except ImportError:
    _SOUNDFILE_AVAILABLE = False

try:
    import librosa
    _LIBROSA_AVAILABLE = True
except ImportError:
    _LIBROSA_AVAILABLE = False


# ---------------------------------------------------------------------------
# WaveData — mirrors Kotlin data class WaveData
# ---------------------------------------------------------------------------

@dataclass
class WaveData:
    """
    Holds audio samples and the sample rate.

    Attributes:
        samples:     1-D float32 numpy array, values in [-1.0, +1.0].
                     Equivalent to Kotlin FloatArray (already normalised).
        sample_rate: Recording sample rate in Hz (e.g. 16000).
    """
    samples: np.ndarray   # float32, shape (N,)
    sample_rate: int

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, WaveData):
            return False
        return (
            np.array_equal(self.samples, other.samples)
            and self.sample_rate == other.sample_rate
        )

    def __repr__(self) -> str:
        duration = len(self.samples) / self.sample_rate if self.sample_rate else 0
        return (
            f"WaveData(sample_rate={self.sample_rate}, "
            f"samples={len(self.samples)} ({duration:.2f}s))"
        )


# ---------------------------------------------------------------------------
# WaveReader — mirrors Kotlin class WaveReader companion object
# ---------------------------------------------------------------------------

class WaveReader:
    """
    Static utility class for reading WAV (and other audio) files.

    Mirrors the Kotlin WaveReader companion object.
    All methods return a WaveData with float32 samples normalised to [-1, 1].
    """

    @staticmethod
    def read_wave(filename: str, target_sample_rate: Optional[int] = None) -> WaveData:
        """
        Read a mono audio file from disk.
        Equivalent to Kotlin: WaveReader.readWave(filename: String)

        Args:
            filename:           Absolute or relative path to the audio file.
            target_sample_rate: If set and differs from the file's sample rate,
                                the audio is resampled to this rate.
                                The model expects 16000 Hz.
        Returns:
            WaveData with float32 samples.
        Raises:
            FileNotFoundError: if the file does not exist.
            RuntimeError:      if neither soundfile nor librosa is installed.
        """
        if not os.path.exists(filename):
            raise FileNotFoundError(f"Audio file not found: {filename}")

        return WaveReader._read_file(filename, target_sample_rate)

    @staticmethod
    def read_wave_from_asset(asset_dir: str, filename: str,
                              target_sample_rate: Optional[int] = None) -> WaveData:
        """
        Read an audio file from an assets directory.
        Equivalent to Kotlin: WaveReader.readWave(assetManager, filename)

        In Android, assets are bundled inside the APK. In Python we simply
        combine asset_dir + filename into a filesystem path.

        Args:
            asset_dir:          Path to the assets directory.
                                e.g. "app/src/main/assets"
            filename:           Relative path inside assets.
                                e.g. "telugu/test.wav"
            target_sample_rate: Optional resampling target.
        Returns:
            WaveData with float32 samples.
        """
        full_path = os.path.join(asset_dir, filename)
        return WaveReader.read_wave(full_path, target_sample_rate)

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _read_file(path: str, target_sample_rate: Optional[int]) -> WaveData:
        """Load audio using soundfile (preferred) or librosa (fallback)."""

        if _SOUNDFILE_AVAILABLE:
            samples, file_sr = sf.read(path, dtype="float32", always_2d=False)

            # Convert stereo / multi-channel to mono by averaging channels
            if samples.ndim > 1:
                samples = samples.mean(axis=1)

            if target_sample_rate and target_sample_rate != file_sr:
                samples = WaveReader._resample(samples, file_sr, target_sample_rate)
                file_sr = target_sample_rate

            return WaveData(samples=samples.astype(np.float32), sample_rate=file_sr)

        elif _LIBROSA_AVAILABLE:
            # librosa.load already resamples and returns float32 mono
            sr = target_sample_rate  # None = keep original
            samples, file_sr = librosa.load(path, sr=sr, mono=True, dtype=np.float32)
            return WaveData(samples=samples, sample_rate=file_sr)

        else:
            raise RuntimeError(
                "No audio reading library found. "
                "Install either soundfile or librosa:\n"
                "  pip install soundfile\n"
                "  pip install librosa"
            )

    @staticmethod
    def _resample(samples: np.ndarray, orig_sr: int, target_sr: int) -> np.ndarray:
        """Resample audio to a different sample rate."""
        if _LIBROSA_AVAILABLE:
            import librosa
            return librosa.resample(samples, orig_sr=orig_sr, target_sr=target_sr)
        elif _SOUNDFILE_AVAILABLE:
            try:
                from scipy.signal import resample_poly
                from math import gcd
                g = gcd(orig_sr, target_sr)
                return resample_poly(samples, target_sr // g, orig_sr // g).astype(np.float32)
            except ImportError:
                pass
        raise RuntimeError(
            f"Cannot resample from {orig_sr} to {target_sr} Hz. "
            "Install librosa or scipy:\n"
            "  pip install librosa\n"
            "  pip install scipy"
        )
