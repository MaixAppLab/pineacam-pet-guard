"""WAV validation and sequential MaixPy playback."""
import time
import wave

from .diagnostics import timing


def wav_pcm(path):
    with wave.open(str(path), "rb") as source:
        if source.getnchannels() != 1 or source.getsampwidth() != 2:
            raise ValueError(f"{path.name} must be mono 16-bit PCM")
        if source.getframerate() != 24000:
            raise ValueError(f"{path.name} must be sampled at 24000 Hz")
        if not 0 < source.getnframes() <= 240000:
            raise ValueError('Expected a nonempty WAV up to 10 seconds')
        return source.readframes(source.getnframes())


def play_audio(audio, path, volume, stop, queued=None):
    from maix import err
    pcm = wav_pcm(path)
    player = audio.Player(sample_rate=24000, channel=1, block=True)
    actual_volume = player.volume(volume)
    print(f'[pet_guard] Audio start: {path.name} volume={actual_volume} duration={len(pcm)/48000:.2f}s', flush=True)
    for offset in range(0, len(pcm), 1920):
        if stop.is_set():
            player.reset()
            return False
        result = player.play(pcm[offset:offset + 1920])
        if result != err.Err.ERR_NONE:
            player.reset()
            raise RuntimeError(f'Audio write failed with status {result}')
        if offset == 0 and queued is not None:
            timing(f'queue_to_first_audio_write={time.perf_counter()-queued:.3f}s')
    # Keep the player alive while the final buffered audio drains.
    completed = not stop.wait(0.25)
    print(f'[pet_guard] Audio {"completed" if completed else "interrupted"}: {path.name}', flush=True)
    return completed
