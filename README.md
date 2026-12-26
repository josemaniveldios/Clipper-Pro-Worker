# Clipper Pro Worker

Local GPU/CPU worker client for [Clipper Pro Studio](https://clipper-pro-studio.vercel.app).

## Requirements

- Python 3.10+
- FFmpeg (`libx264`, `libass`) installed and available on `PATH`

## Installation

```bash
python -m venv venv
# Linux / macOS:
source venv/bin/activate
# Windows PowerShell:
# .\venv\Scripts\Activate.ps1

pip install -r requirements.txt
```

Verify your environment with:

```bash
python clipper_worker.py doctor
```

## Pairing

Generate a worker token in your Clipper Pro Studio Settings, then pair this machine:

```bash
python clipper_worker.py pair --token <TOKEN> --api https://clipper-pro-studio.vercel.app
```

## Running

Start the worker daemon:

```bash
python clipper_worker.py worker
```

Or use the provided launcher scripts:

- Linux / macOS: `./start.sh`
- Windows PowerShell: `.\start.ps1`
