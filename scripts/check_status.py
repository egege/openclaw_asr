#!/usr/bin/env python3
"""
状态检查脚本：检查 FunASR 是否已正确安装。
"""

import importlib
import sys


REQUIRED = [
    ("funasr", "FunASR"),
    ("torch", "PyTorch"),
    ("torchaudio", "torchaudio"),
    ("soundfile", "soundfile"),
    ("modelscope", "ModelScope"),
]

OPTIONAL = [
    ("huggingface_hub", "Hugging Face Hub"),
]


def check() -> dict:
    status = {"installed": True, "missing": [], "optional_missing": [], "details": {}}

    for module, name in REQUIRED:
        try:
            mod = importlib.import_module(module)
            version = getattr(mod, "__version__", "unknown")
            status["details"][name] = version
        except ImportError:
            status["installed"] = False
            status["missing"].append(name)

    for module, name in OPTIONAL:
        try:
            mod = importlib.import_module(module)
            version = getattr(mod, "__version__", "unknown")
            status["details"][name] = version
        except ImportError:
            status["optional_missing"].append(name)

    # 检查 GPU 可用性
    try:
        import torch

        status["gpu_available"] = torch.cuda.is_available()
        if status["gpu_available"]:
            status["gpu_name"] = torch.cuda.get_device_name(0)
    except ImportError:
        status["gpu_available"] = False

    return status


def main() -> None:
    import json

    result = check()
    print(json.dumps(result, ensure_ascii=False, indent=2))

    if not result["installed"]:
        print(
            f"\n[未就绪] 以下必要依赖缺失: {', '.join(result['missing'])}",
            file=sys.stderr,
        )
        print("请运行 scripts/install.py 安装依赖。", file=sys.stderr)
        sys.exit(1)
    else:
        print("\n[就绪] FunASR 已就绪，可以开始转写。", file=sys.stderr)


if __name__ == "__main__":
    main()
