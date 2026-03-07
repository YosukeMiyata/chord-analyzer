"""
Stripped-down version of the BTC mir_eval_modules.
Only keeps audio_file_to_features and idx2voca_chord needed for inference.
mir_eval / pretty_midi dependencies removed.
"""

import numpy as np
import librosa

idx2chord = ['C', 'C:min', 'C#', 'C#:min', 'D', 'D:min', 'D#', 'D#:min', 'E', 'E:min', 'F', 'F:min', 'F#',
             'F#:min', 'G', 'G:min', 'G#', 'G#:min', 'A', 'A:min', 'A#', 'A#:min', 'B', 'B:min', 'N']

root_list = ['C', 'C#', 'D', 'D#', 'E', 'F', 'F#', 'G', 'G#', 'A', 'A#', 'B']
quality_list = ['min', 'maj', 'dim', 'aug', 'min6', 'maj6', 'min7', 'minmaj7', 'maj7', '7', 'dim7', 'hdim7', 'sus2', 'sus4']


def idx2voca_chord():
    mapping = {}
    mapping[169] = 'N'
    mapping[168] = 'X'
    for i in range(168):
        root = i // 14
        root = root_list[root]
        quality = i % 14
        quality = quality_list[quality]
        if i % 14 != 1:
            chord = root + ':' + quality
        else:
            chord = root
        mapping[i] = chord
    return mapping


def audio_file_to_features(audio_file, config, tuning=None):
    """Extract CQT features from an audio file.

    Parameters
    ----------
    audio_file : str
        Path to audio file.
    config : HParams
        Configuration with mp3, feature, model sections.
    tuning : float or None
        Tuning offset in fractional bins. If None, no tuning correction.

    Returns
    -------
    feature : np.ndarray
        Log-magnitude CQT features (n_bins, n_frames).
    feature_per_second : float
        Duration in seconds per timestep.
    song_length_second : float
        Total song duration in seconds.
    """
    original_wav, sr = librosa.load(audio_file, sr=config.mp3['song_hz'], mono=True)

    cqt_kwargs = dict(
        sr=sr,
        n_bins=config.feature['n_bins'],
        bins_per_octave=config.feature['bins_per_octave'],
        hop_length=config.feature['hop_length'],
    )
    if tuning is not None:
        cqt_kwargs['tuning'] = tuning

    current_sec_hz = 0
    feature = None
    chunk_samples = int(config.mp3['song_hz'] * config.mp3['inst_len'])

    while len(original_wav) > current_sec_hz + chunk_samples:
        start_idx = int(current_sec_hz)
        end_idx = int(current_sec_hz + chunk_samples)
        tmp = librosa.cqt(original_wav[start_idx:end_idx], **cqt_kwargs)
        feature = tmp if feature is None else np.concatenate((feature, tmp), axis=1)
        current_sec_hz = end_idx

    tmp = librosa.cqt(original_wav[current_sec_hz:], **cqt_kwargs)
    feature = tmp if feature is None else np.concatenate((feature, tmp), axis=1)

    feature = np.log(np.abs(feature) + 1e-6)
    feature_per_second = config.mp3['inst_len'] / config.model['timestep']
    song_length_second = len(original_wav) / config.mp3['song_hz']
    return feature, feature_per_second, song_length_second
