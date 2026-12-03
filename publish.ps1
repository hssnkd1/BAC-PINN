# Publish this reviewed package using GitHub CLI. Run from extracted directory.
$ErrorActionPreference = 'Stop'
Set-Location $PSScriptRoot
$repo = 'hssnkd1/BAC-PINN'
$tag = 'v2.2.0'
if (-not (Get-Command gh -ErrorAction SilentlyContinue)) { throw 'Install GitHub CLI from https://cli.github.com/ first.' }
$login = gh api user --jq .login
if ($LASTEXITCODE -ne 0 -or $login -ne 'hssnkd1') { throw 'Run gh auth login and authenticate as hssnkd1.' }
if ((Read-Host 'Publish the full package publicly to hssnkd1/BAC-PINN? Type YES') -ne 'YES') { exit }
gh repo view $repo --json nameWithOwner 2>$null | Out-Null
if ($LASTEXITCODE -ne 0) { gh repo create $repo --public --description 'BAC-PINN reproducible numerical benchmark'; if ($LASTEXITCODE -ne 0) { throw 'Repository creation failed.' } }
if (Test-Path .git) { throw 'Use a freshly extracted folder to avoid overwriting existing Git history.' }
git init -b main
if ($LASTEXITCODE -ne 0) { throw 'git init failed.' }
git add .
git commit -m 'BAC-PINN expanded benchmark v2.2.0'
if ($LASTEXITCODE -ne 0) { throw 'Commit failed; configure Git identity if necessary.' }
git remote add origin "https://github.com/$repo.git"
git push -u origin main
if ($LASTEXITCODE -ne 0) { throw 'Push failed; do not force push. Check existing repository history.' }
$archive = Join-Path (Split-Path $PSScriptRoot -Parent) 'BAC_PINN_v2.2.0_release.zip'
Compress-Archive -Path (Get-ChildItem -Force | Where-Object Name -ne '.git' | Select-Object -ExpandProperty FullName) -DestinationPath $archive -Force
gh release create $tag $archive --repo $repo --target main --title 'BAC-PINN v2.2.0' --notes 'Reproducible synthetic numerical benchmark, archived experiments and revised illustrated manuscript and software appendix.'
if ($LASTEXITCODE -ne 0) { throw 'Release creation failed; check repository and tag.' }
gh release view $tag --repo $repo --json url --jq .url
