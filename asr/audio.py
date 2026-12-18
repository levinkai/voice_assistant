#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""麦克风录音与 WebRTC VAD 分帧。"""

from __future__ import annotations

from collections import deque
import queue
import threading
import time
from typing import Any

import numpy as np
import sounddevice as sd

from config import VoiceAssistantConfig


class AudioRecorder:
    """将系统麦克风音频切成 WebRTC VAD 规定的 PCM 帧，并按静音结束录音。

    返回的音频是 16kHz（或 config.sample_rate）、单声道、float32、范围约 [-1, 1] 的 NumPy 数组，
    可直接传给 faster-whisper；VoskASR 会将其转换回 int16 PCM。
    """

    def __init__(self, config: VoiceAssistantConfig, stop_event: threading.Event):
        self.config = config
        self.stop_event = stop_event
        try:
            import webrtcvad
        except ImportError as exc:
            raise RuntimeError(
                "缺少 WebRTC VAD。请在当前 Python 环境安装：\n"
                "python -m pip install webrtcvad-wheels"
            ) from exc

        self._webrtcvad = webrtcvad
        self.vad = webrtcvad.Vad(config.vad_mode)
        self._audio_queue: queue.Queue[bytes] = queue.Queue(maxsize=128)
        self._stream: sd.RawInputStream | None = None
        self.input_device = self._resolve_input_device(config.input_device)

        self.frame_samples = config.sample_rate * config.vad_frame_ms // 1000
        self.frame_bytes = self.frame_samples * 2  # int16 mono

    def _callback(
        self,
        indata: Any,
        frames: int,
        time_info: Any,
        status: sd.CallbackFlags,
    ) -> None:
        if status:
            print(f"⚠️ 麦克风状态：{status}")
        try:
            self._audio_queue.put_nowait(bytes(indata))
        except queue.Full:
            # 音频处理来不及时丢弃最旧的数据，避免队列无限积压。
            try:
                self._audio_queue.get_nowait()
            except queue.Empty:
                pass
            try:
                self._audio_queue.put_nowait(bytes(indata))
            except queue.Full:
                pass

    def clear_audio_queue(self) -> None:
        while True:
            try:
                self._audio_queue.get_nowait()
            except queue.Empty:
                return

    @staticmethod
    def _resolve_input_device(requested: int | str | None) -> int | None:
        if requested is None:
            return None  # 跟随 PortAudio / 操作系统默认麦克风

        devices = list(sd.query_devices())
        if isinstance(requested, int):
            if not 0 <= requested < len(devices):
                raise ValueError(f"麦克风设备编号不存在：{requested}")
            if int(devices[requested].get("max_input_channels", 0)) < 1:
                raise ValueError(f"设备 {requested} 不支持音频输入：{devices[requested].get('name')}")
            return requested

        target = requested.casefold()
        matches = [
            (index, device)
            for index, device in enumerate(devices)
            if target in str(device.get("name", "")).casefold()
            and int(device.get("max_input_channels", 0)) > 0
        ]
        if not matches:
            raise ValueError(f"找不到名称包含 {requested!r} 的麦克风设备")
        return matches[0][0]

    def _open_stream(self) -> sd.RawInputStream:
        stream = sd.RawInputStream(
            samplerate=self.config.sample_rate,
            blocksize=self.config.audio_block_size,
            device=self.input_device,
            dtype="int16",
            channels=1,
            callback=self._callback,
        )
        return stream

    def record_until_silence(
        self,
        *,
        start_timeout: float,
        silence_duration: float,
        max_duration: float,
    ) -> np.ndarray | None:
        """等待语音开始，持续录制，并在连续静音达到阈值后结束。

        Args:
            start_timeout: 最长等待多久开始说话；超时返回 None。
            silence_duration: 说话开始后，连续静音多久结束录音。
            max_duration: 从检测到第一段语音开始计算的最长录音时间。

        Returns:
            float32 mono ndarray；未检测到有效语音、超时或程序退出时返回 None。
        """
        if start_timeout <= 0 or silence_duration <= 0 or max_duration <= 0:
            raise ValueError("录音超时、静音阈值和最大录音时间必须大于 0")

        self.clear_audio_queue()
        frame_duration = self.config.vad_frame_ms / 1000.0
        required_silence_frames = max(1, round(silence_duration / frame_duration))
        min_voice_frames = max(1, round(self.config.min_speech_seconds / frame_duration))
        pre_roll_frames = max(0, round(self.config.pre_roll_ms / self.config.vad_frame_ms))
        trailing_keep_frames = max(0, round(self.config.trailing_audio_ms / self.config.vad_frame_ms))

        pre_roll: deque[bytes] = deque(maxlen=pre_roll_frames or 1)
        recorded_frames: list[bytes] = []
        pending = bytearray()
        speech_started = False
        speech_frame_count = 0
        silence_frame_count = 0
        wait_started = time.monotonic()
        speech_started_at: float | None = None

        if self.stop_event.is_set():
            return None

        try:
            stream = self._open_stream()
            self._stream = stream
            with stream:
                while not self.stop_event.is_set():
                    now = time.monotonic()
                    if not speech_started and now - wait_started >= start_timeout:
                        return None
                    if speech_started_at is not None and now - speech_started_at >= max_duration:
                        break

                    try:
                        chunk = self._audio_queue.get(timeout=0.2)
                    except queue.Empty:
                        continue

                    pending.extend(chunk)
                    while len(pending) >= self.frame_bytes:
                        frame = bytes(pending[: self.frame_bytes])
                        del pending[: self.frame_bytes]
                        is_speech = self.vad.is_speech(frame, self.config.sample_rate)

                        if not speech_started:
                            pre_roll.append(frame)
                            if is_speech:
                                speech_started = True
                                speech_started_at = time.monotonic()
                                recorded_frames.extend(pre_roll)
                                speech_frame_count += 1
                        else:
                            recorded_frames.append(frame)
                            if is_speech:
                                speech_frame_count += 1
                                silence_frame_count = 0
                            else:
                                silence_frame_count += 1
                                if silence_frame_count >= required_silence_frames:
                                    # 只保留少量尾部静音，既避免截掉字尾，也不把整段静音交给 ASR。
                                    silence_to_remove = max(0, silence_frame_count - trailing_keep_frames)
                                    if silence_to_remove:
                                        silence_start = len(recorded_frames) - silence_frame_count
                                        del recorded_frames[silence_start : silence_start + silence_to_remove]
                                    break
                    if speech_started and silence_frame_count >= required_silence_frames:
                        break
        except sd.PortAudioError as exc:
            if self.stop_event.is_set():
                return None
            raise RuntimeError(
                f"无法打开麦克风（设备={self.config.input_device!r}）：{exc}\n"
                "请检查系统麦克风权限、设备连接和默认输入设备。"
            ) from exc
        finally:
            self._stream = None

        if self.stop_event.is_set() or speech_frame_count < min_voice_frames or not recorded_frames:
            return None

        pcm = b"".join(recorded_frames)
        audio = np.frombuffer(pcm, dtype=np.int16).astype(np.float32) / 32768.0
        if audio.size == 0:
            return None
        return audio

    def close(self) -> None:
        if self._stream is not None:
            try:
                self._stream.stop()
                self._stream.close()
            except Exception:
                pass
            self._stream = None
        self.clear_audio_queue()
