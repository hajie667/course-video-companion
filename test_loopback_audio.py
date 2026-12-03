import importlib
import io
from pathlib import Path
from queue import Queue
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch
from urllib.parse import parse_qs, urlsplit
import wave

from windows_companion.windows_capture import LoopbackAudio


def load_watch_client():
    with patch.object(sys, 'path', [str(Path(__file__).parent / 'windows_companion'), *sys.path]):
        return importlib.import_module('watch_client')


class LoopbackAudioTests(unittest.TestCase):
    def setUp(self):
        self.driver = Mock()
        self.driver.get_default_wasapi_loopback.return_value = dict(
            defaultSampleRate=48000, maxInputChannels=2, index=3)
        self.stream = self.driver.open.return_value
        self.stream.is_active.return_value = True
        fake = SimpleNamespace(PyAudio=lambda: self.driver, paInt16=8, paContinue=0, paInputOverflow=2)
        with patch.dict(sys.modules, {'pyaudiowpatch': fake}):
            self.audio = LoopbackAudio()
        self.addCleanup(self.audio.close)
        self.callback = self.driver.open.call_args.kwargs['stream_callback']
        self.frames = 960

    def push(self, marker, flags=0):
        chunk = marker.to_bytes(2, 'little') * self.frames * 2
        self.assertEqual(self.callback(chunk, self.frames, {}, flags), (None, 0))
        return chunk

    def test_slow_poll_preserves_every_sample_and_wav_duration(self):
        expected, received = [], []
        next_poll = 250
        for index in range(1, 101):
            expected.append(self.push(index))
            if index * 20 >= next_poll:
                received.append(self.audio.read())
                next_poll += 250
        self.assertEqual(b''.join(received), b''.join(expected))
        self.assertEqual(self.audio.read(), b'')
        with wave.open(io.BytesIO(self.audio.to_wav(received)), 'rb') as handle:
            self.assertEqual((handle.getframerate(), handle.getnchannels(), handle.getsampwidth()), (48000, 2, 2))
            self.assertEqual(handle.getnframes(), 96000)
            self.assertEqual(handle.getnframes() / handle.getframerate(), 2.0)
            self.assertEqual(handle.readframes(96000), b''.join(expected))

    def test_cap_retains_newest_blocks_and_counts_overflow(self):
        for marker in range(1500):
            self.push(marker)
        tail = self.push(1500, flags=2)
        self.assertEqual(self.audio.dropped_blocks, 1)
        self.assertEqual(self.audio.input_overflows, 1)
        result = self.audio.read()
        self.assertEqual(len(result), 30 * 48000 * 2 * 2)
        self.assertEqual(result[:2], b'\x01\x00')
        self.assertTrue(result.endswith(tail))

    def test_stopped_stream_drains_then_errors_and_close_is_idempotent(self):
        chunk = self.push(100)
        self.stream.is_active.return_value = False
        self.assertEqual(self.audio.read(), chunk)
        with self.assertRaises(OSError):
            self.audio.read()
        self.stream.stop_stream.side_effect = OSError('already stopped')
        self.audio.close()
        self.audio.close()
        self.push(101)
        with self.assertRaises(OSError):
            self.audio.read()
        self.stream.stop_stream.assert_called_once()
        self.stream.close.assert_called_once()
        self.driver.terminate.assert_called_once()

    def test_disconnected_poll_drains_before_new_audio_segment(self):
        client = load_watch_client()
        recording = client.Recording(None, {}, Queue())
        recording.stream = self.audio
        old = self.push(12)
        recording.record_audio(500, 250, True, True, 1.0)
        recording.flush()
        recording.sequence += 1
        self.push(13)
        recording.record_audio(600, 500, False, False, 1.0)
        self.push(14)
        recording.record_audio(4400, 4400, False, True, 1.0)
        fresh = self.push(15)
        recording.record_audio(4650, 4400, True, True, 1.0)
        recording.flush()
        for sequence, expected in enumerate((old, fresh)):
            _, payload, _, entry = recording.pending.get_nowait()
            self.assertEqual(entry['segment'], sequence)
            with wave.open(io.BytesIO(payload), 'rb') as handle:
                self.assertEqual(handle.readframes(self.frames), expected)
        self.assertTrue(recording.pending.empty())

    def test_parse_manual_rate(self):
        parse_rate = load_watch_client().parse_rate
        for value, expected in [('1.0x', 1.0), ('1.25x', 1.25), ('1.5x', 1.5), (' 1.5 ', 1.5), ('2.0x', 2.0)]:
            with self.subTest(value=value):
                self.assertEqual(parse_rate(value), expected)
        for value in ('', '1.5xx', 'fast', '0', '-1', '1.75', '5', 'nan', 'inf', None):
            with self.subTest(value=value), self.assertRaises(ValueError):
                parse_rate(value)

    def record_manual_polls(self, polls, rate=1.0):
        client = load_watch_client()
        service = Mock()
        recording = client.Recording(service, {'position': 0, 'window': 1, 'rate': rate}, Queue())
        recording.session_id = 'test'
        recording.stream = self.audio
        clock = Mock(return_value=0.0)
        pcm = {}

        def next_poll(_delay):
            row = next(polls, None)
            if row is None:
                return True
            now, command, marker = row
            clock.return_value = now
            if command:
                recording.controls.put(command)
            pcm[marker] = self.push(marker)
            return False

        capture = Mock()
        capture.image.return_value = object()
        with patch.object(client, 'WindowCapture', return_value=capture), \
                patch.object(client, 'time', SimpleNamespace(monotonic=clock)), \
                patch.object(recording.stop, 'wait', side_effect=next_poll), patch.object(recording, 'frame'):
            recording.watch(None, None)
        recording.flush()
        recording.pending.put(None)
        recording.upload_loop()
        self.assertFalse(recording.missing)
        requests = [(urlsplit(call.args[0]), call.args[1]) for call in service.request.call_args_list]
        audio = [(parse_qs(url.query), payload) for url, payload in requests if url.path.endswith('/audio')]
        timeline = [payload for url, payload in requests if url.path.endswith('/timeline')]
        return recording, pcm, audio, timeline

    def assert_audio_segment(self, uploaded, *, start, end, segment, rate, pcm):
        query, payload = uploaded
        self.assertEqual(query, {'start_ms': [str(start)], 'end_ms': [str(end)],
                                 'segment': [str(segment)], 'rate': [str(rate)]})
        with wave.open(io.BytesIO(payload), 'rb') as handle:
            self.assertEqual(handle.readframes(handle.getnframes()), pcm)

    def test_manual_rate_advances_clock_and_preserves_high_rate_poll_gap(self):
        for rate, end in [(1.5, 11875), (2.0, 12500)]:
            with self.subTest(rate=rate):
                polls = iter([(0.0, ('run', 10000), 1), (1.5, None, 2), (2.75, None, 3)])
                recording, pcm, audio, timeline = self.record_manual_polls(polls, rate=rate)
                self.assertEqual(timeline, [{'start_ms': 10000, 'end_ms': end, 'segment': 1}])
                self.assertEqual(len(audio), 1)
                self.assert_audio_segment(audio[0], start=10000, end=end, segment=1, rate=rate, pcm=pcm[3])
                self.assertTrue(recording.notifications.get_nowait()[1].startswith(f'手动校时 {rate}x'))

    def test_manual_rate_switch_flushes_old_segment_without_residual_pcm(self):
        polls = iter([(0.0, ('run', 10000), 1), (1.5, None, 2), (2.0, None, 3),
                      (3.0, ('run', 11000, 1.5), 4), (4.5, None, 5), (5.0, None, 6)])
        _, pcm, audio, timeline = self.record_manual_polls(polls)
        self.assertEqual(timeline, [{'start_ms': 10000, 'end_ms': 10500, 'segment': 1},
                                    {'start_ms': 11000, 'end_ms': 11750, 'segment': 2}])
        self.assertEqual(len(audio), 2)
        self.assert_audio_segment(audio[0], start=10000, end=10500, segment=1, rate=1.0, pcm=pcm[3])
        self.assert_audio_segment(audio[1], start=11000, end=11750, segment=2, rate=1.5, pcm=pcm[6])
