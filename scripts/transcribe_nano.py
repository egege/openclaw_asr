#!/usr/bin/env python3
"""
ASR 转写脚本：使用 FunASR 将音频文件转写为文字。
支持本地文件路径和 HTTP URL。
"""

import argparse
import json
import logging
import os
import sys
import tempfile
import urllib.request
from pathlib import Path
import jieba

jieba.setLogLevel(60)
logger = logging.getLogger(__name__)

# 常驻服务地址，与 asr_nano_server.py 的默认端口保持一致
_ASR_SERVER = "http://127.0.0.1:8849"


def _request_server(audio_path: str, language: str) -> dict | None:
    """向常驻服务发送转写请求；服务不可用时返回 None（自动回退本地加载）。"""
    import urllib.error

    payload = json.dumps({"path": audio_path, "language": language}).encode()
    req = urllib.request.Request(
        f"{_ASR_SERVER}/transcribe",
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=300) as resp:
            return json.loads(resp.read().decode())
    except (urllib.error.URLError, OSError):
        return None


def download_audio(url: str, suffix: str = ".wav") -> str:
    """下载远程音频文件到临时目录，返回本地路径。"""
    tmp = tempfile.NamedTemporaryFile(delete=False, suffix=suffix)
    tmp.close()
    try:
        urllib.request.urlretrieve(url, tmp.name)  # noqa: S310 – URL由调用方负责验证
    except Exception as exc:
        os.unlink(tmp.name)
        raise RuntimeError(f"下载音频失败: {exc}") from exc
    return tmp.name


def convert_audio(input_path: str) -> str:
    """使用 ffmpeg 将非标准格式（silk、ogg/opus 等）转换为 WAV，返回转换后的路径。"""
    import shutil

    if not shutil.which("ffmpeg"):
        logger.warning("未找到 ffmpeg，跳过格式转换，直接尝试识别原始文件。")
        return input_path

    out_path = input_path + "_converted.wav"
    ret = os.system(  # noqa: S605
        f'ffmpeg -y -i "{input_path}" -ar 16000 -ac 1 -f wav "{out_path}" -loglevel error'
    )
    if ret != 0 or not os.path.exists(out_path):
        logger.warning("ffmpeg 转换失败，使用原始文件。")
        return input_path
    return out_path


def get_device() -> str:
    """自动选择推理设备：有 GPU 用 cuda:0，否则用 cpu。"""
    try:
        import torch

        if torch.cuda.is_available():
            return "cuda:0"
    except ImportError:
        pass
    return "cpu"


def load_model(language: str = "auto"):
    """加载 FunASR 模型（使用 SenseVoiceSmall，支持多语言）。"""
    from funasr import AutoModel

    # model_dir = "iic/SenseVoiceSmall"
    model_dir = "FunAudioLLM/Fun-ASR-Nano-2512"

    model = AutoModel(
        model=model_dir,
        vad_model="fsmn-vad",
        vad_kwargs={"max_single_segment_time": 30000},
        device=get_device(),
        disable_update=True,
        disable_log=True,
        disable_pbar=True,
        log_level="ERROR",
    )

    # model = AutoModel(
    #     model=model_dir,
    #     vad_model="fsmn-vad",
    #     vad_kwargs={"max_single_segment_time": 30000},
    #     device=get_device(),
    #     disable_update=True,
    #     disable_log=True,
    #     disable_pbar=True,
    #     log_level="ERROR",
    # )
    return model


def transcribe(audio_path: str, language: str = "auto", channel: str = "default") -> dict:
    """
    核心转写函数。

    Args:
        audio_path: 音频文件本地路径或 HTTP URL。
        language:   目标语言，"auto" 为自动检测。
        channel:    来源渠道（feishu / telegram / default）。

    Returns:
        包含 text、language、duration 的字典。
    """
    tmp_files: list[str] = []
    work_path = audio_path

    try:
        # 1. 如果是 URL，先下载
        if audio_path.startswith("http://") or audio_path.startswith("https://"):
            suffix = Path(audio_path.split("?")[0]).suffix or ".wav"
            work_path = download_audio(audio_path, suffix)
            tmp_files.append(work_path)

        if not os.path.exists(work_path):
            raise FileNotFoundError(f"音频文件不存在: {work_path}")

        # 2. 渠道特殊格式转换
        needs_convert = False
        suffix = Path(work_path).suffix.lower()
        if channel in ("feishu",) and suffix in (".silk", ".slk"):
            needs_convert = True
        elif channel in ("telegram",) and suffix in (".ogg", ".opus"):
            needs_convert = True
        elif suffix in (".ogg", ".opus", ".silk", ".slk", ".m4a", ".aac"):
            needs_convert = True

        if needs_convert:
            converted = convert_audio(work_path)
            if converted != work_path:
                tmp_files.append(converted)
            work_path = converted

        # 3. 优先调用常驻服务（模型已预加载，无需重复初始化）
        server_result = _request_server(work_path, "中文")
        if server_result is not None:
            if "error" in server_result:
                raise RuntimeError(server_result["error"])
            return server_result

        # 4. 常驻服务不可用，回退到本地加载模型
        logger.warning("常驻服务不可用，回退到本地加载模型（可运行 asr_nano_server.py 以加速后续请求）。")
        from funasr.utils.postprocess_utils import rich_transcription_postprocess

        model = load_model(language)
        
        # aaa
        # generate_kwargs: dict = {
        #     "input": work_path,
        #     "cache": {},
        #     "use_itn": True,
        #     "batch_size_s": 60,
        #     "merge_vad": True,
        #     "merge_length_s": 15,
        # }
        # if language != "auto":
        #     generate_kwargs["language"] = language

        generate_kwargs : dict = {
            "input": work_path,
            "cache": {},
            "batch_size_s": 0,
            "language": "中文",
            "itn": True,
            "batch_size": 1,
        }
        # print(generate_kwargs)
        res = model.generate(**generate_kwargs)

        if not res:
            return {"text": "", "language": language, "duration": 0.0}

        raw_text = res[0].get("text", "")
        text = rich_transcription_postprocess(raw_text)

        # 尝试获取音频时长
        duration = 0.0
        try:
            import soundfile as sf

            info = sf.info(work_path)
            duration = round(info.duration, 2)
        except Exception:
            pass

        detected_lang = res[0].get("lang", language) if language == "auto" else language

        return {"text": text, "language": detected_lang, "duration": duration}

    finally:
        for f in tmp_files:
            try:
                os.unlink(f)
            except OSError:
                pass


def main() -> None:

    # import logging
    # import os
    # 1. 全局禁用 WARNING 及以下的日志（抑制 root 日志的 WARNING）
    # logging.basicConfig(level=logging.ERROR)

    # 2. 单独禁用 modelscope 相关日志（抑制模型下载日志）
    # logging.getLogger("modelscope").setLevel(logging.ERROR)
    # logging.getLogger("modelscope.hub").setLevel(logging.ERROR)
    # logging.getLogger("modelscope.download").setLevel(logging.ERROR)

    # # 3. 禁用 funasr 自身的非必要日志
    # logging.getLogger("funasr").setLevel(logging.ERROR)
    # logging.getLogger("funasr.utils").setLevel(logging.ERROR)

    # 4. 禁用 ModelScope 下载进度的环境变量（可选，彻底屏蔽下载日志）
    #os.environ["MODELSCOPE_CACHE"] = "/Users/zxj/.cache/modelscope/hub"  # 保留缓存路径，仅屏蔽日志
    #os.environ["MODELSCOPE_LOG_LEVEL"] = "ERROR"

    parser = argparse.ArgumentParser(description="FunASR 音频转写工具")
    parser.add_argument("audio_path", help="音频文件路径或 URL")
    parser.add_argument("--language", default="auto", help="目标语言（默认 auto）")
    parser.add_argument(
        "--channel",
        default="default",
        choices=["default", "feishu", "telegram"],
        help="来源渠道",
    )
    parser.add_argument("--json", action="store_true", help="以 JSON 格式输出结果")
    args = parser.parse_args()

    logging.basicConfig(level=logging.ERROR, stream=sys.stderr)
    # logging.basicConfig(level=logging.INFO, stream=sys.stderr)

    try:
        result = transcribe(args.audio_path, args.language, args.channel)
    except Exception as exc:
        error = {"error": str(exc)}
        if args.json:
            print(json.dumps(error, ensure_ascii=False))
        else:
            print(f"错误: {exc}", file=sys.stderr)
        sys.exit(1)

    if args.json:
        print(json.dumps(result, ensure_ascii=False, indent=2))
    else:
        print(result["text"])


if __name__ == "__main__":
    main()
