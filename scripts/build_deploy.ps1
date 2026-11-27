# Assemble a ready-to-deploy folder with the app code, the shipped checkpoints (best.pt only, not last.pt)
# and the scope-gate file.
#   -Target cloudrun  (default)  -> dist\cloudrun   for: gcloud run deploy --source dist\cloudrun
#   -Target hf                   -> dist\hf-space   a Hugging Face Docker Space repo (binaries in Git LFS)
# Deploying or pushing is left to you (it needs your own login).
param([ValidateSet("cloudrun", "hf")][string]$Target = "cloudrun")
$ErrorActionPreference = "Stop"
$root = Split-Path $PSScriptRoot -Parent
$out = Join-Path $root ($(if ($Target -eq "hf") { "dist\hf-space" } else { "dist\cloudrun" }))
$src = Join-Path $root ($(if ($Target -eq "hf") { "deploy\hf-space" } else { "deploy\cloudrun" }))

# keep an existing git repo (the HF Space clone) but replace everything else
if (Test-Path $out) { Get-ChildItem $out -Force | Where-Object Name -ne ".git" | Remove-Item -Recurse -Force -Confirm:$false }
New-Item -ItemType Directory -Force $out | Out-Null

Copy-Item (Join-Path $src "Dockerfile") $out
if ($Target -eq "hf") { Copy-Item (Join-Path $src "README.md") $out }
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

if ($Target -eq "hf") {
  Set-Content -Encoding ascii (Join-Path $out ".gitattributes") "*.pt filter=lfs diff=lfs merge=lfs -text`n*.npz filter=lfs diff=lfs merge=lfs -text`n*.jpg filter=lfs diff=lfs merge=lfs -text`n*.png filter=lfs diff=lfs merge=lfs -text"
} else {
  # what Cloud Build should not upload
  Set-Content -Encoding ascii (Join-Path $out ".gcloudignore") ".git`n.gitattributes`n**/__pycache__`n"
}

$size = (Get-ChildItem $out -Recurse -File | Where-Object FullName -notmatch "\\\.git\\" | Measure-Object Length -Sum).Sum / 1MB
"Built $out ({0:N0} MB)" -f $size
