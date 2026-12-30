<#
.SYNOPSIS
    Starts Vidhya Offline locally on http://127.0.0.1:8000.
#>
[CmdletBinding()]
param(
    [int]$Port = 8000,
    [string]$BindHost = "127.0.0.1"
)

$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $RepoRoot

$VenvPython = Join-Path $RepoRoot ".venv\Scripts\python.exe"
if (-not (Test-Path $VenvPython)) {
    throw "Virtual environment not found at .venv. Run .\setup.ps1 first."
}

$env:HF_HUB_OFFLINE = "1"
$env:TRANSFORMERS_OFFLINE = "1"

Write-Host "Starting Vidhya Offline at http://${BindHost}:${Port} ..." -ForegroundColor Green
& $VenvPython -m uvicorn backend.main:app --host $BindHost --port $Port
