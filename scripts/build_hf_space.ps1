# Assemble a ready-to-push Hugging Face Space folder at dist\hf-space.
# Copies the app code, the shipped checkpoints (best.pt only, not last.pt) and the scope-gate file,
# and marks the binaries for Git LFS. Pushing is left to you (it needs your HF login).
$ErrorActionPreference = "Stop"
$root = Split-Path $PSScriptRoot -Parent
$out = Join-Path $root "dist\hf-space"
if (Test-Path $out) { Remove-Item -Recurse -Force $out -Confirm:$false }
New-Item -ItemType Directory -Force $out | Out-Null

Copy-Item (Join-Path $root "deploy\hf-space\Dockerfile") $out
Copy-Item (Join-Path $root "deploy\hf-space\README.md") $out
Copy-Item (Join-Path $root "requirements-lock.txt") $out
Copy-Item -Recurse (Join-Path $root "skinlesion") (Join-Path $out "skinlesion")
Copy-Item -Recurse (Join-Path $root "webapp") (Join-Path $out "webapp")

# drop caches and local-only files
Get-ChildItem $out -Recurse -Directory -Filter "__pycache__" | Remove-Item -Recurse -Force -Confirm:$false
Get-ChildItem $out -Recurse -Directory -Filter ".taste-skill" | Remove-Item -Recurse -Force -Confirm:$false
Get-ChildItem $out -Recurse -File -Include "_snapshot.html", "*.pyc" | Remove-Item -Force -Confirm:$false

$models = Join-Path $out "models"
foreach ($m in "convnextv2_combined", "effnetv2s_combined", "maxvit_combined") {
  New-Item -ItemType Directory -Force (Join-Path $models $m) | Out-Null
  Copy-Item (Join-Path $root "models\$m\best.pt") (Join-Path $models $m)
}
Copy-Item (Join-Path $root "models\ood_knn.npz") $models

Set-Content -Encoding ascii (Join-Path $out ".gitattributes") "*.pt filter=lfs diff=lfs merge=lfs -text`n*.npz filter=lfs diff=lfs merge=lfs -text`n*.jpg filter=lfs diff=lfs merge=lfs -text`n*.png filter=lfs diff=lfs merge=lfs -text"

$size = (Get-ChildItem $out -Recurse -File | Measure-Object Length -Sum).Sum / 1MB
"Built $out ({0:N0} MB)" -f $size
