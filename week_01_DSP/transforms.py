from functools import partial

import librosa
import numpy as np
import scipy


class Sequential:
    def __init__(self, *args):
        self.transforms = args

    def __call__(self, inp: np.ndarray):
        res = inp
        for transform in self.transforms:
            res = transform(res)
        return res


class Windowing:
    def __init__(self, window_size=1024, hop_length=None):
        self.window_size = window_size
        self.hop_length = hop_length if hop_length else self.window_size // 2
    
    def __call__(self, waveform):
        n_windows = (len(waveform) - self.window_size % 2) // self.hop_length + 1
        pad_left = self.window_size // 2
        total_length = (n_windows - 1) * self.hop_length + self.window_size
        pad_right = max(total_length - pad_left - len(waveform), 0)

        padded = np.pad(waveform, (pad_left, pad_right))
        strided = np.lib.stride_tricks.sliding_window_view(padded, self.window_size)
        windows = strided[::self.hop_length][:n_windows]
        return windows
    

class Hann:
    def __init__(self, window_size=1024):
        self.window = scipy.signal.windows.hann(window_size, sym=False)

    def __call__(self, windows):
        return windows * self.window



class DFT:
    def __init__(self, n_freqs=None):
        self.n_freqs = n_freqs

    def __call__(self, windows):
        spec = np.abs(np.fft.rfft(windows, axis=-1))
        if self.n_freqs is not None:
            spec = spec[:, :self.n_freqs]
        return spec


class Square:
    def __call__(self, array):
        return np.square(array)


class Mel:
    def __init__(self, n_fft, n_mels=80, sample_rate=22050):
        self.mel_basis = librosa.filters.mel(
            sr=sample_rate, n_fft=n_fft, n_mels=n_mels, fmin=1, fmax=8192
        )
        self.inverse_mel_basis = np.linalg.pinv(self.mel_basis)

    def __call__(self, spec):
        return spec @ self.mel_basis.T

    def restore(self, mel):
        return mel @ self.inverse_mel_basis.T


class GriffinLim:
    def __init__(self, window_size=1024, hop_length=None, n_freqs=None):
        self.griffin_lim = partial(
            librosa.griffinlim,
            n_iter=32,
            hop_length=hop_length,
            win_length=window_size,
            n_fft=window_size,
            window='hann'
        )

    def __call__(self, spec):
        return self.griffin_lim(spec.T)


class Wav2Spectrogram:
    def __init__(self, window_size=1024, hop_length=None, n_freqs=None):
        self.windowing = Windowing(window_size=window_size, hop_length=hop_length)
        self.hann = Hann(window_size=window_size)
        self.fft = DFT(n_freqs=n_freqs)
        # self.square = Square()
        self.griffin_lim = GriffinLim(window_size=window_size, hop_length=hop_length, n_freqs=n_freqs)

    def __call__(self, waveform):
        return self.fft(self.hann(self.windowing(waveform)))

    def restore(self, spec):
        return self.griffin_lim(spec)


class Wav2Mel:
    def __init__(self, window_size=1024, hop_length=None, n_freqs=None, n_mels=80, sample_rate=22050):
        self.wav_to_spec = Wav2Spectrogram(
            window_size=window_size,
            hop_length=hop_length,
            n_freqs=n_freqs)
        self.spec_to_mel = Mel(
            n_fft=window_size,
            n_mels=n_mels,
            sample_rate=sample_rate)

    def __call__(self, waveform):
        return self.spec_to_mel(self.wav_to_spec(waveform))

    def restore(self, mel):
        return self.wav_to_spec.restore(self.spec_to_mel.restore(mel))


class TimeReverse:
    def __call__(self, mel):
        return mel[::-1]



class Loudness:
    def __init__(self, loudness_factor):
        self.loudness_factor = loudness_factor

    def __call__(self, mel):
        return mel * self.loudness_factor




class PitchUp:
    def __init__(self, num_mels_up):
        self.num_mels_up = num_mels_up

    def __call__(self, mel):
        result = np.zeros_like(mel)
        result[:, self.num_mels_up:] = mel[:, :mel.shape[1] - self.num_mels_up]
        return result



class PitchDown:
    def __init__(self, num_mels_down):
        self.num_mels_down = num_mels_down

    def __call__(self, mel):
        result = np.zeros_like(mel)
        result[:, :mel.shape[1] - self.num_mels_down] = mel[:, self.num_mels_down:]
        return result



class SpeedUpDown:
    def __init__(self, speed_up_factor=1.0):
        self.speed_up_factor = speed_up_factor

    def __call__(self, mel):
        n_frames = mel.shape[0]
        new_n_frames = int(self.speed_up_factor * n_frames)
        result = np.zeros((new_n_frames,) + mel.shape[1:], dtype=mel.dtype)
        for idx in range(n_frames):
            position = int(round(idx * self.speed_up_factor))
            if 0 <= position < new_n_frames:
                result[position] = mel[idx]
        return result



class FrequenciesSwap:
    def __call__(self, mel):
        return mel[:, ::-1]



class WeakFrequenciesRemoval:
    def __init__(self, quantile=0.05):
        self.quantile = quantile

    def __call__(self, mel):
        threshold = np.quantile(mel, self.quantile)
        result = mel.copy()
        result[result < threshold] = 0
        return result



class Cringe1:
    def __init__(self):
        self.shift = 20

    def __call__(self, mel):
        result = mel.copy()
        result[self.shift:] += 0.5 * mel[:mel.shape[0] - self.shift]
        return result



class Cringe2:
    def __init__(self):
        pass

    def __call__(self, mel):
        return mel[::-1, ::-1]

