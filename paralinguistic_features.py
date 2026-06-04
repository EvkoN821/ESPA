"""
Модуль извлечения паралингвистических признаков из аудио
"""
import numpy as np
import librosa
from scipy.signal import find_peaks
from sklearn.preprocessing import RobustScaler


class ParalinguisticFeaturesExtractor:
    """Извлечение просодических признаков: тон, громкость, паузы, темп."""

    def __init__(self, audio_path: str, sr: int = 16000):
        self.audio_path = audio_path
        self.sr = sr
        self.audio, self.sr = librosa.load(audio_path, sr=sr)

    def _get_pitch_std(self, start: float, end: float) -> float:
        """Стандартное отклонение тона."""
        start_sample = int(start * self.sr)
        end_sample = int(end * self.sr)
        segment = self.audio[start_sample:end_sample]

        if len(segment) < 100:
            return 0.0

        pitches, magnitudes = librosa.piptrack(y=segment, sr=self.sr)

        pitch_values = []
        for i in range(pitches.shape[1]):
            index = magnitudes[:, i].argmax()
            pitch = pitches[index, i]
            if pitch > 0:
                pitch_values.append(pitch)

        if len(pitch_values) < 2:
            return 0.0

        return float(np.std(pitch_values))

    def _get_volume_std(self, start: float, end: float) -> float:
        """Стандартное отклонение громкости (RMS)."""
        start_sample = int(start * self.sr)
        end_sample = int(end * self.sr)
        segment = self.audio[start_sample:end_sample]

        if len(segment) < 100:
            return 0.0

        frame_length = int(0.025 * self.sr)
        hop_length = int(0.010 * self.sr)
        rms = librosa.feature.rms(
            y=segment,
            frame_length=frame_length,
            hop_length=hop_length
        )[0]

        if len(rms) < 2:
            return 0.0

        return float(np.std(rms))

    def _get_tempo_std(self, start: float, end: float) -> float:
        """Стандартное отклонение темпа речи."""
        duration = end - start
        if duration < 0.3:
            return 0.0

        start_sample = int(start * self.sr)
        end_sample = int(end * self.sr)
        segment = self.audio[start_sample:end_sample]

        envelope = np.abs(librosa.stft(segment))
        energy = np.sum(envelope, axis=0)

        peaks, _ = find_peaks(energy, height=np.mean(energy) * 0.5, distance=10)

        if len(peaks) < 3:
            return 0.0

        intervals = np.diff(peaks) / self.sr
        return float(np.std(intervals))

    def _get_pause_duration(self, current_start: float, prev_end: float) -> float:
        """Длительность паузы перед предложением."""
        if prev_end is None:
            return 0.0
        return max(0.0, current_start - prev_end)

    def extract(self, sentences: list) -> np.ndarray:
        """
        Извлечение всех паралингвистических признаков для каждого предложения.

        Returns:
            матрица признаков N x 4: [pitch_std, volume_std, pause_duration, tempo_std]
        """
        features = []
        prev_end = None

        for sent in sentences:
            pitch_std = self._get_pitch_std(sent['start'], sent['end'])
            volume_std = self._get_volume_std(sent['start'], sent['end'])
            tempo_std = self._get_tempo_std(sent['start'], sent['end'])
            pause = self._get_pause_duration(sent['start'], prev_end)

            features.append([pitch_std, volume_std, pause, tempo_std])
            prev_end = sent['end']

        features_matrix = np.array(features)

        # Стандартизация
        scaler = RobustScaler()
        features_norm = scaler.fit_transform(features_matrix)

        return features_norm