#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Vosk 中文语音识别，主要用于 Raspberry Pi 4B。"""

from __future__ import annotations

import json
import threading
import time

import numpy as np

from asr.audio import AudioRecorder
from asr.base import BaseASR
from config import PROJECT_DIR, VoiceAssistantConfig


class VoskASR(BaseASR):
    def __init__(self, config: VoiceAssistantConfig, stop_event: threading.Event):
        super().__init__(config, stop_event)
        try:
            from vosk import KaldiRecognizer, Model
        except ImportError as exc:
            raise RuntimeError(
                "当前 Python 环境没有安装 vosk。请执行："
                "python -m pip install vosk"
            ) from exc

        model_path = config.vosk_model_path
        if not model_path.is_absolute():
            model_path = (PROJECT_DIR / model_path).resolve()
        if not model_path.is_dir() or not (model_path / "am").is_dir() or not (model_path / "conf").is_dir():
            raise FileNotFoundError(
                f"Vosk 模型目录不存在或不完整：{model_path}\n"
                "目录中至少应包含 am/、conf/ 等模型资源。请将原工程中的"
                " vosk-model-cn 或 vosk-model-small-cn 完整复制到项目根目录，"
                "或者设置 VOSK_MODEL_PATH。"
            )

        print(f"正在加载 Vosk 模型：{model_path}")
        self.model = Model(str(model_path))
        self.KaldiRecognizer = KaldiRecognizer
        self.recorder = AudioRecorder(config, stop_event)
        print("✅ Vosk 模型加载完成")

    def _transcribe(self, audio: np.ndarray) -> str | None:
        if audio.size == 0:
            return None

        pcm = np.clip(audio * 32768.0, -32768, 32767).astype(np.int16).tobytes()
        recognizer = self.KaldiRecognizer(self.model, self.config.sample_rate)
        recognizer.SetWords(False)

        # 分块输入，避免一次向 Vosk 传入过大的 PCM 数据。
        chunk_size = 8000
        recognized_parts: list[str] = []
        for offset in range(0, len(pcm), chunk_size):
            chunk = pcm[offset : offset + chunk_size]
            if recognizer.AcceptWaveform(chunk):
                result = json.loads(recognizer.Result())
                part = result.get("text", "").strip()
                if part:
                    recognized_parts.append(part)

        final_result = json.loads(recognizer.FinalResult())
        final_text = final_result.get("text", "").strip()
        if final_text:
            recognized_parts.append(final_text)

        text = " ".join(recognized_parts).strip()
        if text:
            print(f"ASR 原文：{text}")
            return text
        return None

    def wait_for_wakeup(self) -> bool:
        print(f"\n🎤 等待唤醒词：{' / '.join(self.config.wake_words)}")
        next_status_time = time.monotonic() + 30.0

        while not self.stop_event.is_set():
            audio = self.recorder.record_until_silence(
                start_timeout=self.config.wake_poll_seconds,
                silence_duration=self.config.wake_silence_seconds,
                max_duration=self.config.wake_max_record_seconds,
            )
            if audio is None:
                if time.monotonic() >= next_status_time:
                    print("仍在等待唤醒词……")
                    next_status_time = time.monotonic() + 30.0
                continue

            text = self._transcribe(audio)
            if text and self._contains_wake_word(text):
                print("✅ 已唤醒")
                return True

        return False

    def _contains_wake_word(self, text: str) -> bool:
        normalized = self._normalize(text)
        return any(self._normalize(word) in normalized for word in self.config.wake_words)

    @staticmethod
    def _normalize(text: str) -> str:
        return "".join(
            char.lower()
            for char in text
            if char.isalnum() or "\u4e00" <= char <= "\u9fff"
        )

    def listen_question(self) -> str | None:
        print("🎤 请说出你的问题，停顿片刻即可自动结束。")
        audio = self.recorder.record_until_silence(
            start_timeout=self.config.question_start_timeout,
            silence_duration=self.config.question_silence_seconds,
            max_duration=self.config.question_max_record_seconds,
        )
        if audio is None:
            print("⚠️ 没有检测到有效语音，或等待提问超时。")
            return None

        print(f"录音完成：{audio.size / self.config.sample_rate:.1f} 秒，正在识别……")
        return self._transcribe(audio)

    def clear_audio_queue(self) -> None:
        self.recorder.clear_audio_queue()

    def close(self) -> None:
        self.recorder.close()
