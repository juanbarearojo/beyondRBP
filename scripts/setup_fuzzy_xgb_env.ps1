$ErrorActionPreference = "Stop"

$ProjectRoot = Split-Path -Parent $PSScriptRoot
$VenvPath = Join-Path $ProjectRoot ".venv-fuzzy-xgb"
$PythonPath = Join-Path $VenvPath "Scripts\python.exe"

Set-Location $ProjectRoot

uv venv $VenvPath --python 3.11
uv pip install -p $PythonPath --index-url https://download.pytorch.org/whl/cu126 --force-reinstall torch torchvision torchaudio
uv pip install -p $PythonPath -r requirements-fuzzy-xgb.txt

& $PythonPath -m ipykernel install --user --name antrag-fuzzy-xgb --display-name "Python (.venv-fuzzy-xgb ANTRAG)"

& $PythonPath -c "import torch, xgboost; print('torch', torch.__version__, 'cuda_available', torch.cuda.is_available(), 'device', torch.cuda.get_device_name(0) if torch.cuda.is_available() else None); print('xgboost', xgboost.__version__)"
