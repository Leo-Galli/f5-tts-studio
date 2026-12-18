# f5-tts-studio

Interactive TUI manager, installer, and launcher for [F5-TTS](https://github.com/SWivid/F5-TTS) voice cloning.

## Features
- **System Dashboard** — Detects OS, Python version, Conda/venv environment, FFmpeg, free disk space, and GPU backend (NVIDIA CUDA / Apple Silicon MPS / CPU).
- **Guided Setup** — Installs/repairs PyTorch (matching your hardware) and `f5-tts`, with a runtime GPU verification check.
- **Gradio WebUI Launcher** — Start the web interface with custom port and optional `--share` public link.
- **CLI Voice Cloning** — Clone voices directly from the terminal with persistent config (`f5_studio_config.json`) and `.txt` file input support.

## Requirements
- Python 3.10+
- FFmpeg (recommended in `PATH` or via Conda)

## Quick Start
```bash
git clone [https://github.com/Leo-Galli/f5-tts-studio.git](https://github.com/Leo-Galli/f5-tts-studio.git)
cd f5-tts-studio
python f5_studio.py
```

`rich` is installed automatically on first run if missing.

## License
MIT