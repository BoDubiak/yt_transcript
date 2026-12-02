"""Decode bounded audio chunks, including a seekable resume position."""

SAMPLE_RATE = 16000


def audio_duration(path):
    import av

    with av.open(str(path)) as container:
        stream = container.streams.audio[0]
        if stream.duration is not None:
            return float(stream.duration * stream.time_base)
        if container.duration is not None:
            return container.duration / av.time_base
    raise ValueError("Не вдалося визначити тривалість аудіо.")


def audio_chunks(path, start=0, chunk_seconds=300, stop=None):
    """Yield (offset, mono float32 samples) without decoding the whole recording."""
    import av
    import numpy as np

    capacity = round(chunk_seconds * SAMPLE_RATE)
    if capacity <= 0 or start < 0:
        raise ValueError("Некоректні межі аудіофрагмента.")
    offset = start
    pending = []
    count = 0
    with av.open(str(path)) as container:
        stream = container.streams.audio[0]
        origin = float((stream.start_time or 0) * stream.time_base)
        if start:
            container.seek(round((start + origin) * av.time_base))
        resampler = av.AudioResampler(format="s16", layout="mono", rate=SAMPLE_RATE)
        cursor = 0.0
        finished = False
        for frame in container.decode(audio=0):
            for converted in resampler.resample(frame):
                position = converted.time
                if position is None and start:
                    raise ValueError("Цей файл не підтримує точне відновлення за часом.")
                position = float(position) - origin if position is not None else cursor
                values = converted.to_ndarray().reshape(-1)
                cursor = position + len(values) / SAMPLE_RATE
                left = max(0, round((start - position) * SAMPLE_RATE))
                right = len(values) if stop is None else min(len(values), round((stop - position) * SAMPLE_RATE))
                values = values[left:max(left, right)]
                while len(values):
                    take = min(capacity - count, len(values))
                    pending.append(values[:take].copy())
                    values = values[take:]
                    count += take
                    if count == capacity:
                        yield offset, np.concatenate(pending).astype(np.float32) / 32768.0
                        offset += count / SAMPLE_RATE
                        pending, count = [], 0
                if stop is not None and cursor >= stop:
                    finished = True
                    break
            if finished:
                break
        # The s16/16 kHz resampler can retain a few final samples.
        if not finished:
            for converted in resampler.resample(None):
                values = converted.to_ndarray().reshape(-1)
                position = float(converted.time) - origin if converted.time is not None else cursor
                left = max(0, round((start - position) * SAMPLE_RATE))
                right = len(values) if stop is None else min(len(values), round((stop - position) * SAMPLE_RATE))
                values = values[left:max(left, right)]
                if len(values):
                    pending.append(values.copy())
                    count += len(values)
        if count:
            yield offset, np.concatenate(pending).astype(np.float32) / 32768.0
