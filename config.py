#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""统一配置入口。

所有默认值集中在本文件。环境变量优先；环境变量不存在或为空时使用代码默认值。
需要直接在代码中配置 API Key 时，编辑 DEFAULT_API_KEY。
"""

from __future__ import annotations

import os
import platform
from dataclasses import dataclass
from pathlib import Path
from dotenv import load_dotenv

PROJECT_DIR = Path(__file__).resolve().parent

# 加载项目根目录下的 .env（不存在则静默跳过，沿用系统环境变量）
loaded = load_dotenv(PROJECT_DIR / ".env", override=True)
if not loaded:
    print("no .env file, use sys env")
    
# ---------------------------------------------------------------------------
# 代码默认配置：环境变量未设置时使用这些值
# ---------------------------------------------------------------------------
DEFAULT_AI_NAME = "qwen"
DEFAULT_API_KEY =  os.getenv(
        "API_KEY",
        ""
    )
if not DEFAULT_API_KEY:
    print('!!! api key not set !!!')
DEFAULT_AI_MODEL = "qwen4-max"
DEFAULT_QWEN_BASE_URL = "https://dashscope.aliyuncs.com/compatible-mode/v1"
DEFAULT_DEEPSEEK_BASE_URL = "https://api.deepseek.com/v1"
DEFAULT_OPENAI_BASE_URL = ""

DEFAULT_ASR_ENGINE = "auto"  # auto / whisper / vosk
DEFAULT_WHISPER_MODEL = "small"
DEFAULT_WHISPER_DEVICE = "auto"  # auto / cpu / cuda
DEFAULT_WHISPER_COMPUTE_TYPE = "int8"

DEFAULT_SAMPLE_RATE = 16000
DEFAULT_AUDIO_BLOCK_SIZE = 0  # 0 交由 PortAudio 选择合适的块大小
DEFAULT_INPUT_DEVICE: int | str | None = None  # None 表示系统默认麦克风

DEFAULT_WAKE_WORDS = ("你好", "您好", "hello", "哈喽")
DEFAULT_WAKE_POLL_SECONDS = 5.0
DEFAULT_WAKE_SILENCE_SECONDS = 0.55
DEFAULT_WAKE_MAX_RECORD_SECONDS = 6.0

DEFAULT_QUESTION_START_TIMEOUT = 15.0
DEFAULT_QUESTION_SILENCE_SECONDS = 1.1
DEFAULT_QUESTION_MAX_RECORD_SECONDS = 60.0
DEFAULT_MIN_SPEECH_SECONDS = 0.20

DEFAULT_VAD_MODE = 2  # 0 最宽松，3 最严格
DEFAULT_VAD_FRAME_MS = 20  # WebRTC VAD 仅接受 10/20/30ms
DEFAULT_PRE_ROLL_MS = 300
DEFAULT_TRAILING_AUDIO_MS = 160

DEFAULT_WHISPER_LANGUAGE = "zh"
DEFAULT_WHISPER_BEAM_SIZE = 5
DEFAULT_WHISPER_CPU_THREADS = 4
DEFAULT_WHISPER_INITIAL_PROMPT = (
    "请使用简体中文。准确识别口语、专有名词、技术术语、英文缩写和数字。"
)
DEFAULT_WHISPER_CACHE_DIR = PROJECT_DIR / "models" / "whisper"

DEFAULT_VOSK_MODEL_CANDIDATES = (
    "vosk-model-small-cn",
    "vosk-model-cn",
)

DEFAULT_AI_TIMEOUT_SECONDS = 90.0
DEFAULT_TTS_STARTUP_TEXT = "语音助手已经启动"
DEFAULT_TTS_QUESTION_PROMPT = "我在，请说出你的问题"
DEFAULT_TTS_QUESTION_RETRY = "没有听清你的问题，请重新唤醒我"
DEFAULT_TTS_AI_ERROR = "抱歉，暂时无法获取答案，请稍后再试"
DEFAULT_TTS_RUNTIME_ERROR = "程序遇到问题，请稍后重新唤醒"
DEFAULT_LINUX_TTS_VOICE = "cmn"
DEFAULT_LINUX_TTS_RATE = 155
DEFAULT_AI_SYSTEM_PROMPT = """你是一个准确、自然的中文语音问答助手。

用户的问题来自本地语音识别系统（ASR），原始文本可能存在同音字、多音字、近音词、专有名词、英文缩写、数字或分词错误。

回答前请先在内部进行语义还原：
1. 结合整句话的语义和常识，判断是否存在明显的语音识别错误。
2. 只做必要的最小修正，不要扩写用户的问题，也不要擅自改变人名、地名、型号、数字和关键参数。
3. 对于能够明确判断的同音词或专有名词，按正确词语理解。例如在鱼类话题中，“孔雀与斑马与”可能是“孔雀鱼和斑马鱼”。
4. 如果存在多种合理解释，不能可靠判断时，不要猜测，应先向用户提出简短的澄清问题。
5. 不要向用户展示内部纠错过程，不要声称已经确认用户原话；直接回答还原后的问题。

回答要求：
- 使用简体中文，除非用户明确使用其他语言。
- 先回答核心问题，再按需要补充说明。
- 适合语音朗读，避免复杂表格、Markdown 标记、代码围栏和过长列表。
- 不确定的事实要明确说明，不要编造。"""


def _env(name: str, default: str) -> str:
    value = os.getenv(name)
    return value.strip() if value and value.strip() else default


def _env_int(name: str, default: int) -> int:
    value = _env(name, str(default))
    try:
        return int(value)
    except ValueError as exc:
        raise ValueError(f"环境变量 {name} 必须是整数，当前值：{value!r}") from exc


def _env_float(name: str, default: float) -> float:
    value = _env(name, str(default))
    try:
        return float(value)
    except ValueError as exc:
        raise ValueError(f"环境变量 {name} 必须是数字，当前值：{value!r}") from exc


def _env_device(name: str, default: int | str | None) -> int | str | None:
    raw = os.getenv(name)
    if raw is None or not raw.strip() or raw.strip().lower() in {"none", "default", "system"}:
        return default
    value = raw.strip()
    try:
        return int(value)
    except ValueError:
        return value


def _find_vosk_model() -> Path:
    """优先使用小模型以降低树莓派内存占用；如不存在再使用完整模型。"""
    for name in DEFAULT_VOSK_MODEL_CANDIDATES:
        candidate = PROJECT_DIR / name
        if candidate.is_dir() and (candidate / "am").is_dir() and (candidate / "conf").is_dir():
            return candidate
    return PROJECT_DIR / DEFAULT_VOSK_MODEL_CANDIDATES[0]


@dataclass(slots=True)
class VoiceAssistantConfig:
    # AI
    ai_name: str = DEFAULT_AI_NAME
    api_key: str = DEFAULT_API_KEY
    ai_model: str = DEFAULT_AI_MODEL
    ai_base_url: str = ""
    ai_timeout_seconds: float = DEFAULT_AI_TIMEOUT_SECONDS
    system_prompt: str = DEFAULT_AI_SYSTEM_PROMPT

    # ASR 选择
    asr_engine: str = DEFAULT_ASR_ENGINE

    # Whisper
    whisper_model: str = DEFAULT_WHISPER_MODEL
    whisper_device: str = DEFAULT_WHISPER_DEVICE
    whisper_compute_type: str = DEFAULT_WHISPER_COMPUTE_TYPE
    whisper_language: str = DEFAULT_WHISPER_LANGUAGE
    whisper_beam_size: int = DEFAULT_WHISPER_BEAM_SIZE
    whisper_cpu_threads: int = DEFAULT_WHISPER_CPU_THREADS
    whisper_initial_prompt: str = DEFAULT_WHISPER_INITIAL_PROMPT
    whisper_cache_dir: Path = DEFAULT_WHISPER_CACHE_DIR

    # Vosk
    vosk_model_path: Path = _find_vosk_model()

    # 麦克风 / VAD
    sample_rate: int = DEFAULT_SAMPLE_RATE
    audio_block_size: int = DEFAULT_AUDIO_BLOCK_SIZE
    input_device: int | str | None = DEFAULT_INPUT_DEVICE
    vad_mode: int = DEFAULT_VAD_MODE
    vad_frame_ms: int = DEFAULT_VAD_FRAME_MS
    pre_roll_ms: int = DEFAULT_PRE_ROLL_MS
    trailing_audio_ms: int = DEFAULT_TRAILING_AUDIO_MS
    min_speech_seconds: float = DEFAULT_MIN_SPEECH_SECONDS

    # 唤醒词识别
    wake_words: tuple[str, ...] = DEFAULT_WAKE_WORDS
    wake_poll_seconds: float = DEFAULT_WAKE_POLL_SECONDS
    wake_silence_seconds: float = DEFAULT_WAKE_SILENCE_SECONDS
    wake_max_record_seconds: float = DEFAULT_WAKE_MAX_RECORD_SECONDS

    # 问题录音：仅以静音判断结束，不再使用“请回答”结束词
    question_start_timeout: float = DEFAULT_QUESTION_START_TIMEOUT
    question_silence_seconds: float = DEFAULT_QUESTION_SILENCE_SECONDS
    question_max_record_seconds: float = DEFAULT_QUESTION_MAX_RECORD_SECONDS

    # TTS
    macos_voice: str = "Ting-Ting"
    tts_max_chars: int = 5000
    tts_startup_text: str = DEFAULT_TTS_STARTUP_TEXT
    tts_question_prompt: str = DEFAULT_TTS_QUESTION_PROMPT
    tts_question_retry: str = DEFAULT_TTS_QUESTION_RETRY
    tts_ai_error: str = DEFAULT_TTS_AI_ERROR
    tts_runtime_error: str = DEFAULT_TTS_RUNTIME_ERROR
    linux_tts_voice: str = DEFAULT_LINUX_TTS_VOICE
    linux_tts_rate: int = DEFAULT_LINUX_TTS_RATE

    @property
    def resolved_asr_engine(self) -> str:
        engine = self.asr_engine.strip().lower()
        if engine in {"whisper", "vosk"}:
            return engine
        if engine != "auto":
            raise ValueError("ASR_ENGINE 仅支持 auto、whisper 或 vosk")
        # Mac 默认 Whisper；Linux（包括树莓派）默认 Vosk；其他平台默认 Whisper。
        if platform.system() == "Linux":
            return "vosk"
        return "whisper"

    @classmethod
    def from_environment(cls) -> "VoiceAssistantConfig":
        """从环境变量读取配置；未设置的项目全部回退到本文件中的默认值。"""
        api_key = _env("AI_API_KEY", "") or _env("DASHSCOPE_API_KEY", DEFAULT_API_KEY)
        return cls(
            ai_name=_env("AI_NAME", DEFAULT_AI_NAME).lower(),
            api_key=api_key,
            ai_model=_env("AI_MODEL", DEFAULT_AI_MODEL),
            ai_base_url=_env("AI_BASE_URL", ""),
            ai_timeout_seconds=_env_float("AI_TIMEOUT_SECONDS", DEFAULT_AI_TIMEOUT_SECONDS),
            system_prompt=_env("AI_SYSTEM_PROMPT", DEFAULT_AI_SYSTEM_PROMPT),
            asr_engine=_env("ASR_ENGINE", DEFAULT_ASR_ENGINE).lower(),
            whisper_model=_env("WHISPER_MODEL", DEFAULT_WHISPER_MODEL),
            whisper_device=_env("WHISPER_DEVICE", DEFAULT_WHISPER_DEVICE).lower(),
            whisper_compute_type=_env("WHISPER_COMPUTE_TYPE", DEFAULT_WHISPER_COMPUTE_TYPE),
            whisper_language=_env("WHISPER_LANGUAGE", DEFAULT_WHISPER_LANGUAGE),
            whisper_beam_size=_env_int("WHISPER_BEAM_SIZE", DEFAULT_WHISPER_BEAM_SIZE),
            whisper_cpu_threads=_env_int("WHISPER_CPU_THREADS", DEFAULT_WHISPER_CPU_THREADS),
            whisper_initial_prompt=_env("WHISPER_INITIAL_PROMPT", DEFAULT_WHISPER_INITIAL_PROMPT),
            whisper_cache_dir=Path(_env("WHISPER_CACHE_DIR", str(DEFAULT_WHISPER_CACHE_DIR))).expanduser(),
            vosk_model_path=Path(_env("VOSK_MODEL_PATH", str(_find_vosk_model()))).expanduser(),
            sample_rate=_env_int("SAMPLE_RATE", DEFAULT_SAMPLE_RATE),
            audio_block_size=_env_int("AUDIO_BLOCK_SIZE", DEFAULT_AUDIO_BLOCK_SIZE),
            input_device=_env_device("INPUT_DEVICE", DEFAULT_INPUT_DEVICE),
            vad_mode=_env_int("VAD_MODE", DEFAULT_VAD_MODE),
            vad_frame_ms=_env_int("VAD_FRAME_MS", DEFAULT_VAD_FRAME_MS),
            pre_roll_ms=_env_int("PRE_ROLL_MS", DEFAULT_PRE_ROLL_MS),
            trailing_audio_ms=_env_int("TRAILING_AUDIO_MS", DEFAULT_TRAILING_AUDIO_MS),
            min_speech_seconds=_env_float("MIN_SPEECH_SECONDS", DEFAULT_MIN_SPEECH_SECONDS),
            wake_words=tuple(
                item.strip() for item in _env("WAKE_WORDS", ",".join(DEFAULT_WAKE_WORDS)).split(",") if item.strip()
            ),
            wake_poll_seconds=_env_float("WAKE_POLL_SECONDS", DEFAULT_WAKE_POLL_SECONDS),
            wake_silence_seconds=_env_float("WAKE_SILENCE_SECONDS", DEFAULT_WAKE_SILENCE_SECONDS),
            wake_max_record_seconds=_env_float("WAKE_MAX_RECORD_SECONDS", DEFAULT_WAKE_MAX_RECORD_SECONDS),
            question_start_timeout=_env_float("QUESTION_START_TIMEOUT", DEFAULT_QUESTION_START_TIMEOUT),
            question_silence_seconds=_env_float("QUESTION_SILENCE_SECONDS", DEFAULT_QUESTION_SILENCE_SECONDS),
            question_max_record_seconds=_env_float("QUESTION_MAX_RECORD_SECONDS", DEFAULT_QUESTION_MAX_RECORD_SECONDS),
            macos_voice=_env("MACOS_VOICE", "Ting-Ting"),
            tts_max_chars=_env_int("TTS_MAX_CHARS", 5000),
            tts_startup_text=_env("TTS_STARTUP_TEXT", DEFAULT_TTS_STARTUP_TEXT),
            tts_question_prompt=_env("TTS_QUESTION_PROMPT", DEFAULT_TTS_QUESTION_PROMPT),
            tts_question_retry=_env("TTS_QUESTION_RETRY", DEFAULT_TTS_QUESTION_RETRY),
            tts_ai_error=_env("TTS_AI_ERROR", DEFAULT_TTS_AI_ERROR),
            tts_runtime_error=_env("TTS_RUNTIME_ERROR", DEFAULT_TTS_RUNTIME_ERROR),
            linux_tts_voice=_env("LINUX_TTS_VOICE", DEFAULT_LINUX_TTS_VOICE),
            linux_tts_rate=_env_int("LINUX_TTS_RATE", DEFAULT_LINUX_TTS_RATE),
        )

    def validate(self) -> None:
        if self.sample_rate not in {8000, 16000, 32000, 48000}:
            raise ValueError("SAMPLE_RATE 必须是 8000、16000、32000 或 48000")
        if self.vad_frame_ms not in {10, 20, 30}:
            raise ValueError("VAD_FRAME_MS 必须是 10、20 或 30")
        if not 0 <= self.vad_mode <= 3:
            raise ValueError("VAD_MODE 必须在 0 到 3 之间")
        if self.whisper_beam_size < 1:
            raise ValueError("WHISPER_BEAM_SIZE 必须大于等于 1")
        positive_values = (
            self.question_silence_seconds,
            self.question_max_record_seconds,
            self.question_start_timeout,
            self.wake_poll_seconds,
            self.wake_silence_seconds,
            self.wake_max_record_seconds,
            self.min_speech_seconds,
        )
        if any(value <= 0 for value in positive_values):
            raise ValueError("录音超时、静音阈值和最短语音时间必须大于 0")
        if not self.wake_words:
            raise ValueError("WAKE_WORDS 不能为空")


def load_config() -> VoiceAssistantConfig:
    config = VoiceAssistantConfig.from_environment()
    config.validate()
    return config


def print_config(config: VoiceAssistantConfig) -> None:
    """打印有效配置，API Key 仅显示是否已设置，不输出密钥内容。"""
    print("=" * 72)
    print("语音助手配置")
    print("=" * 72)
    print(f"AI Provider          : {config.ai_name}")
    print(f"AI Model             : {config.ai_model}")
    print(f"AI API Key           : {'已配置' if config.api_key else '未配置'}")
    print(f"AI Base URL          : {config.ai_base_url or 'provider default'}")
    print(f"ASR Engine           : {config.resolved_asr_engine} (config={config.asr_engine})")
    print(f"Whisper Model        : {config.whisper_model}")
    print(f"Whisper Device       : {config.whisper_device}")
    print(f"Whisper Compute      : {config.whisper_compute_type}")
    print(f"Whisper Cache        : {config.whisper_cache_dir}")
    print(f"Vosk Model           : {config.vosk_model_path}")
    print(f"Sample Rate          : {config.sample_rate}")
    print(f"Input Device         : {config.input_device if config.input_device is not None else '系统默认麦克风'}")
    print(f"VAD                  : mode={config.vad_mode}, frame={config.vad_frame_ms}ms")
    print(f"Wake Words           : {', '.join(config.wake_words)}")
    print(f"Question Silence     : {config.question_silence_seconds:.2f}s")
    print(f"Question Max Record  : {config.question_max_record_seconds:.1f}s")
    print("Question End Keyword : 已取消（使用静音检测）")
    print("=" * 72)
