# Clipper Pro Worker

Compiled GPU/CPU worker binary for **Clipper Pro Studio** (`https://clipper-pro-studio.vercel.app`).

No Python installation or source code setup is required.

## Quick Start

### Windows (PowerShell)

Download and run the latest worker binary:

```powershell
.\install.ps1 -Token "<YOUR_WORKER_TOKEN>"
```

Or download `clipper-worker-windows-amd64.exe` directly from [Releases](https://github.com/josemaniveldios/Clipper-Pro-Worker/releases/latest) and run:

```powershell
.\clipper-worker-windows-amd64.exe pair --token <YOUR_WORKER_TOKEN> --api https://clipper-pro-studio.vercel.app
.\clipper-worker-windows-amd64.exe worker
```

### Linux

```bash
chmod +x install.sh
./install.sh <YOUR_WORKER_TOKEN>
```

Or download `clipper-worker-linux-amd64` directly from [Releases](https://github.com/josemaniveldios/Clipper-Pro-Worker/releases/latest) and run:

```bash
chmod +x clipper-worker-linux-amd64
./clipper-worker-linux-amd64 pair --token <YOUR_WORKER_TOKEN> --api https://clipper-pro-studio.vercel.app
./clipper-worker-linux-amd64 worker
```

## Diagnostics

Run `doctor` to verify FFmpeg and GPU/CPU environment:

```bash
./clipper-worker doctor
```
