<#
.SYNOPSIS
    One-command Windows setup script for Vidhya Offline.
.DESCRIPTION
    Creates/updates the Python virtual environment (.venv), builds the React frontend
    into ./static, creates .env from .env.example if missing, checks/pulls a lightweight
    local Ollama model, and downloads offline AI models (embeddings, IndicConformer STT,
    Whisper-small EN fallback, optional Hindi Piper TTS, and English/Hindi/Kannada OCR).
.EXAMPLE
    .\setup.ps1
    .\setup.ps1 -SkipDownloads
#>
[CmdletBinding()]
param(
    [switch]$SkipDownloads,
    [string]$OllamaModel = "gemma2:2b"
)

$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $RepoRoot

function Write-Step([string]$Msg) {
    Write-Host "`n==> $Msg" -ForegroundColor Cyan
}

Write-Step "1/6 Checking prerequisites (Python & Node.js)"
$PyCmd = Get-Command python -ErrorAction SilentlyContinue
if (-not $PyCmd) {
    throw "Python 3.11+ was not found on PATH. Install Python first."
}
$NpmCmd = Get-Command npm.cmd -ErrorAction SilentlyContinue
if (-not $NpmCmd) {
    throw "Node.js / npm.cmd was not found on PATH. Install Node.js 18+ first."
}

Write-Step "2/6 Configuring .env"
if (-not (Test-Path ".env") -and (Test-Path ".env.example")) {
    Copy-Item ".env.example" ".env"
    Write-Host "Created .env from .env.example."
} else {
    Write-Host ".env already present."
}

Write-Step "3/6 Setting up Python .venv and installing backend dependencies"
$VenvPython = Join-Path $RepoRoot ".venv\Scripts\python.exe"
if (-not (Test-Path $VenvPython)) {
    & python -m venv .venv
}
& $VenvPython -m pip install --upgrade pip --quiet
& $VenvPython -m pip install -r requirements.txt

Write-Step "4/6 Installing frontend dependencies & building static UI"
Push-Location (Join-Path $RepoRoot "frontend")
try {
    & npm.cmd install
    & npm.cmd run build
} finally {
    Pop-Location
}

if ($SkipDownloads) {
    Write-Step "5/6 Skipping model downloads (-SkipDownloads specified)"
} else {
    Write-Step "5/6 Downloading offline local AI models (skips already-installed models)"
    $DownloadPy = @"
from pathlib import Path
import shutil
import urllib.request
from huggingface_hub import snapshot_download, hf_hub_download

models = Path('backend/models')
models.mkdir(parents=True, exist_ok=True)

# 1. Multilingual Sentence Embedding Model (Apache-2.0, ~471 MB)
emb_dir = models / 'paraphrase-multilingual-MiniLM-L12-v2'
if not (emb_dir / 'config.json').is_file():
    print('Downloading paraphrase-multilingual-MiniLM-L12-v2...')
    from sentence_transformers import SentenceTransformer
    SentenceTransformer('sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2').save(str(emb_dir))
else:
    print('Embedding model already installed.')

# 2. Multilingual Indian STT (AI4Bharat IndicConformer 600M ONNX int8, MIT, ~645 MB)
indic_dir = models / 'indic-conformer-600m-multilingual-onnx'
if not (indic_dir / 'encoder.onnx').is_file():
    print('Downloading indic-conformer-600m-multilingual-onnx...')
    snapshot_download('manasdutta04/indic-conformer-600m-multilingual-onnx', local_dir=str(indic_dir))
else:
    print('IndicConformer multilingual ONNX already installed.')

# 3. English Offline STT (faster-whisper-small int8, MIT, ~483 MB)
ws_dir = models / 'faster-whisper-small'
if not (ws_dir / 'model.bin').is_file():
    print('Downloading Systran/faster-whisper-small...')
    snapshot_download('Systran/faster-whisper-small', local_dir=str(ws_dir))
else:
    print('faster-whisper-small already installed.')

# 4. Offline OCR Detection + English + Hindi PP-OCRv5 (Apache-2.0, ~18 MB)
ocr_dir = models / 'ocr'
(ocr_dir / 'english').mkdir(parents=True, exist_ok=True)
(ocr_dir / 'hindi').mkdir(parents=True, exist_ok=True)
if not (ocr_dir / 'det.onnx').is_file():
    print('Downloading PP-OCRv5 text detector...')
    p = hf_hub_download('monkt/paddleocr-onnx', 'detection/v5/det.onnx')
    shutil.copy2(p, ocr_dir / 'det.onnx')
if not (ocr_dir / 'english' / 'rec.onnx').is_file():
    print('Downloading English PP-OCRv5 recognizer...')
    shutil.copy2(hf_hub_download('monkt/paddleocr-onnx', 'languages/english/rec.onnx'), ocr_dir / 'english' / 'rec.onnx')
    shutil.copy2(hf_hub_download('monkt/paddleocr-onnx', 'languages/english/dict.txt'), ocr_dir / 'english' / 'dict.txt')
if not (ocr_dir / 'hindi' / 'rec.onnx').is_file():
    print('Downloading Devanagari PP-OCRv5 recognizer...')
    shutil.copy2(hf_hub_download('PaddlePaddle/devanagari_PP-OCRv5_mobile_rec_onnx', 'inference.onnx'), ocr_dir / 'hindi' / 'rec.onnx')
    shutil.copy2(hf_hub_download('PaddlePaddle/devanagari_PP-OCRv5_mobile_rec_onnx', 'dict.txt'), ocr_dir / 'hindi' / 'dict.txt')

# 5. Optional Hindi Neural TTS (Piper hi_IN-rohan-medium, MIT, ~63 MB)
piper_dir = models / 'piper'
piper_dir.mkdir(parents=True, exist_ok=True)
if not (piper_dir / 'hi_IN-rohan-medium.onnx').is_file():
    print('Downloading optional Hindi Piper TTS voice...')
    base_url = 'https://huggingface.co/rhasspy/piper-voices/resolve/main/hi/hi_IN/rohan/medium/'
    for fname in ('hi_IN-rohan-medium.onnx', 'hi_IN-rohan-medium.onnx.json'):
        urllib.request.urlretrieve(base_url + fname, str(piper_dir / fname))
# 6. Optional NLLB-200 CT2 int8 conversion (ONLY if already present in local HF cache; ~620 MB)
nllb_dir = models / 'nllb-200-ct2-int8'
if not (nllb_dir / 'model.bin').is_file():
    try:
        from huggingface_hub import snapshot_download
        import ctranslate2
        cached_snap = snapshot_download('facebook/nllb-200-distilled-600M', local_files_only=True)
        print('Quantizing locally cached NLLB-200-distilled-600M to CTranslate2 int8...')
        conv = ctranslate2.converters.TransformersConverter(
            cached_snap,
            copy_files=['tokenizer.json', 'sentencepiece.bpe.model', 'tokenizer_config.json', 'special_tokens_map.json'],
            low_cpu_mem_usage=True,
        )
        conv.convert(str(nllb_dir), quantization='int8', force=True)
    except Exception:
        print('Optional NLLB-200 cache not found locally; skipping translation model conversion.')
print('Offline model check complete.')
"@
    $TempPy = Join-Path $env:TEMP "vidhya_setup_models.py"
    Set-Content -Path $TempPy -Value $DownloadPy -Encoding UTF8
    try {
        & $VenvPython $TempPy
    } finally {
        Remove-Item $TempPy -ErrorAction SilentlyContinue
    }

    $OllamaCmd = Get-Command ollama -ErrorAction SilentlyContinue
    if ($OllamaCmd) {
        Write-Host "Checking Ollama model '$OllamaModel'..."
        $HasModel = & ollama list 2>$null | Select-String -Pattern ([regex]::Escape($OllamaModel.Split(':')[0]))
        if (-not $HasModel) {
            & ollama pull $OllamaModel
        } else {
            Write-Host "Ollama model available."
        }
    } else {
        Write-Warning "Ollama CLI not found. Install Ollama from https://ollama.com/ and run: ollama pull $OllamaModel"
    }
}

Write-Step "6/6 Setup complete!"
Write-Host "Start Vidhya Offline anytime with:" -ForegroundColor Green
Write-Host "  .\start.ps1" -ForegroundColor White
Write-Host "Then open http://127.0.0.1:8000 in your browser.`n"
