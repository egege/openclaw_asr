#!/usr/bin/env python3
"""
安装脚本：自动安装 FunASR 及其依赖。
"""

import subprocess
import sys


PACKAGES = [
    "torch",
    "torchaudio",
    "funasr",
    "modelscope",
    "huggingface_hub",
    "soundfile",
]


def install(package: str) -> bool:
    print(f"  正在安装 {package} ...", flush=True)
    result = subprocess.run(
        [sys.executable, "-m", "pip", "install", "-U", package],
        capture_output=True,
        text=True,
    )
    if result.returncode != 0:
        print(f"  [警告] 安装 {package} 失败:\n{result.stderr}", flush=True)
        return False
    return True


def main() -> None:
    print("=== FunASR 依赖安装 ===", flush=True)
    print(f"Python: {sys.executable}", flush=True)
    print("开始安装必要依赖...\n", flush=True)

    failed = []
    for pkg in PACKAGES:
        ok = install(pkg)
        if not ok:
            failed.append(pkg)

    print("\n=== 安装完成 ===", flush=True)
    if failed:
        print(f"以下包安装失败，请手动处理: {', '.join(failed)}", flush=True)
        sys.exit(1)
    else:
        print("所有依赖安装成功！", flush=True)
        print("首次调用转写时，FunASR 会自动从 ModelScope 下载模型文件（约数百MB）。", flush=True)


if __name__ == "__main__":
    main()
