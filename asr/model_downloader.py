#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""下载并定位 faster-whisper 的 CTranslate2 模型。

直接调用 huggingface_hub.snapshot_download，以显示模型文件下载进度。
faster-whisper 内部的默认下载封装会关闭 tqdm 进度条，因此这里显式下载后，
再把本地模型目录交给 WhisperModel。
"""

from __future__ import annotations

import os
from pathlib import Path


_MODEL_REPOSITORIES: dict[str, str] = {
    "tiny": "Systran/faster-whisper-tiny",
    "tiny.en": "Systran/faster-whisper-tiny.en",
    "base": "Systran/faster-whisper-base",
    "base.en": "Systran/faster-whisper-base.en",
    "small": "Systran/faster-whisper-small",
    "small.en": "Systran/faster-whisper-small.en",
    "medium": "Systran/faster-whisper-medium",
    "medium.en": "Systran/faster-whisper-medium.en",
    "large-v1": "Systran/faster-whisper-large-v1",
    "large-v2": "Systran/faster-whisper-large-v2",
    "large-v3": "Systran/faster-whisper-large-v3",
    "large": "Systran/faster-whisper-large-v3",
}


def resolve_model_repository(model_name: str) -> str:
    """将 faster-whisper 模型别名转换为 Hugging Face 仓库 ID。"""
    normalized = model_name.strip()
    if not normalized:
        raise ValueError("WHISPER_MODEL 不能为空")

    repository = _MODEL_REPOSITORIES.get(normalized.lower())
    if repository:
        return repository

    # 允许在配置中直接填写 Hugging Face repo_id，例如 Systran/faster-whisper-small。
    if "/" in normalized:
        return normalized

    supported = ", ".join(_MODEL_REPOSITORIES)
    raise ValueError(
        f"不支持的 Whisper 模型名称：{normalized!r}。"
        f"可用别名：{supported}；也可以填写完整 Hugging Face repo_id。"
    )


def download_whisper_model(model_name: str, cache_dir: Path) -> Path:
    """下载模型或复用缓存，返回可直接传给 WhisperModel 的本地目录。"""
    local_path = Path(model_name).expanduser()
    if local_path.is_dir():
        model_path = local_path.resolve()
        _validate_model_files(model_path)
        print(f"使用本地 Whisper 模型目录：{model_path}", flush=True)
        return model_path

    repository = resolve_model_repository(model_name)
    cache_dir = Path(cache_dir).expanduser()
    cache_dir.mkdir(parents=True, exist_ok=True)

    try:
        from huggingface_hub import snapshot_download
    except ImportError as exc:
        raise RuntimeError(
            "当前环境缺少 huggingface_hub。请执行：\n"
            "python -m pip install -r requirements-whisper.txt"
        ) from exc

    print("=" * 64, flush=True)
    print("准备 Whisper 模型文件", flush=True)
    print(f"模型名称       : {model_name}", flush=True)
    print(f"Hugging Face   : {repository}", flush=True)
    print(f"缓存目录       : {cache_dir}", flush=True)
    print(
        f"HF_TOKEN       : {'已设置' if os.getenv('HF_TOKEN') else '未设置（公开模型可匿名下载）'}",
        flush=True,
    )

    offline = os.getenv("HF_HUB_OFFLINE", "").strip().lower() in {
        "1", "true", "yes", "on"
    }
    if offline:
        print("离线模式       : 已启用，只检查本地缓存", flush=True)
    else:
        print("下载状态       : 正在检查缓存；缺失文件将显示下载进度", flush=True)
    print("=" * 64, flush=True)

    try:
        # 不传 tqdm_class。Hugging Face Hub 默认会显示文件下载进度。
        # cache_dir 与原 faster-whisper download_root 指向同一缓存根目录，
        # 因此已有缓存可以复用，不需要重新下载。
        downloaded_path = snapshot_download(
            repo_id=repository,
            cache_dir=str(cache_dir),
            local_files_only=offline,
        )
    except Exception as exc:
        raise RuntimeError(
            "Whisper 模型下载/缓存检查失败。\n"
            "请检查网络是否能访问 huggingface.co、缓存磁盘是否可写及剩余空间。\n"
            "公开模型通常不要求 HF_TOKEN；设置有效的只读 HF_TOKEN 可改善匿名请求的限额。\n"
            f"原始错误：{type(exc).__name__}: {exc}"
        ) from exc

    model_path = Path(downloaded_path).resolve()
    _validate_model_files(model_path)
    print(f"✅ Whisper 模型文件就绪：{model_path}", flush=True)
    return model_path


def _validate_model_files(model_path: Path) -> None:
    required_files = ("config.json", "model.bin", "tokenizer.json")
    missing = [name for name in required_files if not (model_path / name).is_file()]
    if missing:
        raise RuntimeError(
            f"模型目录不完整：{model_path}；缺少文件：{', '.join(missing)}"
        )
