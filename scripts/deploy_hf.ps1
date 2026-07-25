# Deploy Streamlit Space to Hugging Face (free SDK — not Docker)
# Usage:
#   $env:HF_TOKEN = "hf_..."
#   .\scripts\deploy_hf.ps1

$ErrorActionPreference = "Stop"
$ROOT = Split-Path -Parent (Split-Path -Parent $MyInvocation.MyCommand.Path)
Set-Location $ROOT

$py = Join-Path $ROOT ".venv\Scripts\python.exe"
if (-not (Test-Path $py)) { $py = "python" }

& $py -c @"
import os, shutil, tempfile
from pathlib import Path
from huggingface_hub import HfApi, login, whoami

token = os.environ.get('HF_TOKEN') or os.environ.get('HUGGINGFACE_TOKEN')
if not token:
    raise SystemExit('Set HF_TOKEN first')

login(token=token)
info = whoami(token=token)
username = os.environ.get('HF_USERNAME') or info['name']
space = os.environ.get('SPACE_NAME', 'flower-image-classifier')
repo_id = f'{username}/{space}'
print(f'Deploying Streamlit Space: https://huggingface.co/spaces/{repo_id}')

api = HfApi(token=token)
api.create_repo(repo_id=repo_id, repo_type='space', space_sdk='streamlit', exist_ok=True, private=False)

root = Path(r'''$ROOT''')
staging = Path(tempfile.mkdtemp(prefix='hf_space_'))
print('Staging:', staging)

shutil.copy2(root / 'spaces' / 'README.md', staging / 'README.md')
shutil.copy2(root / 'spaces' / 'app.py', staging / 'app.py')
shutil.copy2(root / 'spaces' / 'requirements.txt', staging / 'requirements.txt')
shutil.copytree(root / 'src', staging / 'src', dirs_exist_ok=True)
shutil.copytree(root / 'models', staging / 'models', dirs_exist_ok=True)

for cls in ['daisy', 'dandelion', 'roses', 'sunflowers', 'tulips']:
    for src_name, limit in [('train', 30), ('test', 10)]:
        sdir = root / 'data' / src_name / cls
        ddir = staging / 'data' / src_name / cls
        ddir.mkdir(parents=True, exist_ok=True)
        files = sorted([p for p in sdir.glob('*') if p.is_file()])[:limit]
        for f in files:
            shutil.copy2(f, ddir / f.name)
    (staging / 'data' / 'retrain' / cls).mkdir(parents=True, exist_ok=True)

print('Uploading...')
api.upload_folder(
    folder_path=str(staging),
    repo_id=repo_id,
    repo_type='space',
    commit_message='Deploy Streamlit flower classifier Space',
)
print('Done:', f'https://huggingface.co/spaces/{repo_id}')
shutil.rmtree(staging, ignore_errors=True)
"@
