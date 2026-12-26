param(
    [string]$Token = "",
    [string]$Api = "https://clipper-pro-studio.vercel.app"
)

$ErrorActionPreference = "Stop"
$BinName = "clipper-worker.exe"
$DownloadUrl = "https://github.com/josemaniveldios/Clipper-Pro-Worker/releases/latest/download/clipper-worker-windows-amd64.exe"

Write-Host "Downloading Clipper Pro Worker..."
Invoke-WebRequest -Uri $DownloadUrl -OutFile $BinName

if ($Token -ne "") {
    Write-Host "Pairing worker with Clipper Pro Studio..."
    & .\$BinName pair --token $Token --api $Api
}

Write-Host "Starting Clipper Pro Worker..."
& .\$BinName worker
