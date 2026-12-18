#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""跨平台系统 TTS：macOS say、Linux espeak-ng/espeak、Windows SAPI。"""

from __future__ import annotations

import platform
import shutil
import subprocess

from config import VoiceAssistantConfig


class SystemSpeaker:
    def __init__(self, config: VoiceAssistantConfig):
        self.config = config
        self.system = platform.system().lower()

    def speak(self, text: str) -> None:
        text = self._clean_text(text)
        if not text:
            return

        print("🔊 正在播放语音……")
        try:
            if self.system == "darwin":
                self._speak_macos(text)
            elif self.system == "linux":
                self._speak_linux(text)
            elif self.system == "windows":
                self._speak_windows(text)
            else:
                raise RuntimeError(f"暂不支持该操作系统：{self.system}")
        except Exception as exc:
            print(f"❌ 语音播放失败：{exc}")

    def _clean_text(self, text: str) -> str:
        replacements = {
            "```": "", "**": "", "__": "", "###": "",
            "##": "", "#": "", "`": "", "•": "",
        }
        cleaned = text
        for old, new in replacements.items():
            cleaned = cleaned.replace(old, new)
        return cleaned.strip()[: self.config.tts_max_chars]

    def _speak_macos(self, text: str) -> None:
        voice = self.config.macos_voice
        command = ["say"]
        if voice:
            command.extend(["-v", voice])
        command.append(text)
        result = subprocess.run(command, check=False)
        if result.returncode != 0 and voice:
            subprocess.run(["say", text], check=True)
        elif result.returncode != 0:
            raise RuntimeError("macOS say 命令执行失败")

    def _speak_linux(self, text: str) -> None:
        if shutil.which("espeak-ng"):
            # cmn 为普通话语音标识；不同系统安装的语音包可能略有差异。
            result = subprocess.run(
                ["espeak-ng", "-v", self.config.linux_tts_voice, "-s", str(self.config.linux_tts_rate), text],
                check=False,
                capture_output=True,
                text=True,
            )
            if result.returncode == 0:
                return
            # 若系统未安装 cmn 语音，尝试系统默认中文语音标识。
            subprocess.run(["espeak-ng", "-v", "zh", "-s", str(self.config.linux_tts_rate), text], check=True)
            return

        if shutil.which("espeak"):
            subprocess.run(["espeak", "-v", "zh", "-s", str(self.config.linux_tts_rate), text], check=True)
            return

        if shutil.which("spd-say"):
            subprocess.run(["spd-say", "-w", "-l", "zh", text], check=True)
            return

        raise FileNotFoundError(
            "没有找到 espeak-ng、espeak 或 spd-say。树莓派可安装 espeak-ng。"
        )

    @staticmethod
    def _speak_windows(text: str) -> None:
        try:
            import win32com.client  # type: ignore[import-not-found]
        except ImportError as exc:
            raise RuntimeError("Windows SAPI 语音播放需要 pywin32：python -m pip install pywin32") from exc
        speaker = win32com.client.Dispatch("SAPI.SpVoice")
        speaker.Speak(text)
