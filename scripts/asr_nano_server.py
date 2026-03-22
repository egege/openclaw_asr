#!/usr/bin/env python3
"""
ASR 模型常驻服务（Fun-ASR-Nano）— 启动时加载一次模型，持续响应转写请求。

用法:
    python scripts/asr_nano_server.py [--port 8849] [--host 127.0.0.1]

openclaw 中仅需在首次或开机时手动启动本脚本，此后调用
transcribe_nano.py 时会自动连接本服务，无需重复加载模型。
"""

import argparse
import json
import logging
import os
import sys
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

logging.basicConfig(
    level=logging.INFO,
    stream=sys.stderr,
    format="%(asctime)s %(levelname)s %(message)s",
)
logger = logging.getLogger(__name__)

_model = None
_model_lock = threading.Lock()


def get_device() -> str:
    try:
        import torch
        if torch.cuda.is_available():
            return "cuda:0"
    except ImportError:
        pass
    return "cpu"


def load_model() -> None:
    global _model
    from funasr import AutoModel

    logger.info("正在加载 Fun-ASR-Nano 模型，请稍候...")
    _model = AutoModel(
        model="FunAudioLLM/Fun-ASR-Nano-2512",
        vad_model="fsmn-vad",
        vad_kwargs={"max_single_segment_time": 30000},
        device=get_device(),
        disable_update=True,
        disable_log=True,
        disable_pbar=True,
        log_level="ERROR",
    )
    logger.info("模型加载完成，服务就绪。")


def do_transcribe(audio_path: str, language: str = "中文") -> dict:
    from funasr.utils.postprocess_utils import rich_transcription_postprocess

    with _model_lock:
        res = _model.generate(
            input=audio_path,
            cache={},
            batch_size_s=0,
            language=language,
            itn=True,
            batch_size=1,
        )

    if not res:
        return {"text": "", "language": language, "duration": 0.0}

    raw_text = res[0].get("text", "")
    text = rich_transcription_postprocess(raw_text)

    duration = 0.0
    try:
        import soundfile as sf
        info = sf.info(audio_path)
        duration = round(info.duration, 2)
    except Exception:
        pass

    detected_lang = res[0].get("lang", language)
    return {"text": text, "language": detected_lang, "duration": duration}


class ASRHandler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):  # 静默 access log，错误仍通过 logger 输出
        pass

    def _send_json(self, code: int, data: dict) -> None:
        body = json.dumps(data, ensure_ascii=False).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path == "/health":
            self._send_json(200, {"status": "ok"})
        else:
            self.send_response(404)
            self.end_headers()

    def do_POST(self):
        if self.path != "/transcribe":
            self.send_response(404)
            self.end_headers()
            return

        try:
            length = int(self.headers.get("Content-Length", 0))
            body = self.rfile.read(length)
            req = json.loads(body)
            audio_path = req["path"]
            language = req.get("language", "中文")

            if not os.path.exists(audio_path):
                raise FileNotFoundError(f"音频文件不存在: {audio_path}")

            result = do_transcribe(audio_path, language)
            self._send_json(200, result)
        except Exception as exc:
            logger.exception("转写出错")
            self._send_json(500, {"error": str(exc)})


def main() -> None:
    parser = argparse.ArgumentParser(description="ASR 模型常驻服务（Fun-ASR-Nano）")
    parser.add_argument("--port", type=int, default=8849, help="监听端口（默认 8849）")
    parser.add_argument("--host", default="127.0.0.1", help="监听地址（默认 127.0.0.1）")
    args = parser.parse_args()

    load_model()

    server = HTTPServer((args.host, args.port), ASRHandler)
    logger.info("ASR 服务已启动，监听 %s:%d — 按 Ctrl+C 停止", args.host, args.port)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        logger.info("服务已停止。")


if __name__ == "__main__":
    main()
