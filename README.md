# openclaw_asr — OpenClaw ASR 语音识别技能

基于 **FunASR** 本地推理引擎，为 OpenClaw 提供无侵入式、多渠道语音识别（ASR）能力。

---

## 特性

- **本地推理**：音频数据不离开本机，保护隐私
- **多渠道支持**：自动处理各渠道特有的音频格式（Silk、OGG/Opus 等）
- **多语言**：支持中文、英文、日语、韩语等（使用 SenseVoiceSmall/Fun-ASR-Nano-2512 模型）
- **自动格式转换**：依赖 `ffmpeg` 自动将非标准格式转换为 WAV

---

## 快速开始

### 1. 安装系统依赖

需要 **Python ≥ 3.8** 和 **ffmpeg**（用于音频格式转换）：

```bash
# macOS
brew install ffmpeg

# Ubuntu/Debian
sudo apt install ffmpeg
```

### 2. 安装 Python 依赖

```bash
pip install -r requirements.txt
```

或使用一键安装脚本（适合首次配置）：

```bash
python scripts/install.py
```

### 3. 测试

```bash
# 进入项目目录并激活虚拟环境
cd /Users/zxj/Documents/company/openclaw_asr
source .venv/bin/activate

# 检查 FunASR 状态
python scripts/check_status.py
# 启动语音识别模型，常驻进程（首次会下载模型，约几百 MB）
# 识别效果好一些，但是消耗资源多
python scripts/asr_nano_server.py
# 消耗资源小，但识别效果相对于nano效果差一些
python scripts/asr_sense_server.py        

# 识别音频文件，如果有中文识别结果，即代表成功
python scripts/transcribe_sense.py audios/6064370344159796539.wav
python scripts/transcribe_nano.py audios/6064370344159796539.wav
```

### 4. 配置openclaw
``` sh
cd ~/.openclaw
## 修改配置文件
vim openclaw.json
```

在tools下新增这个media配置

``` json
"media": {
    "audio": {
    "enabled": true,
    "maxBytes": 20971520,
    "models": [
        {
        "type": "cli",
        "command": "python",
        "args": [
            // 改成自己的项目目录
            "/openclaw_asr/scripts/transcribe_nano.py",
            "{{MediaPath}}"
        ],
        "timeoutSeconds": 45
        }
    ],
    "echoTranscript": true,
    "echoFormat": "📝 \"{transcript}\""
    }
}
```
