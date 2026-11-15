<#
    VeriGuard AI - build a Hugging Face Space upload folder.

    Copies exactly the files the server reads at runtime into
    dist\space\, plus the Dockerfile and a Space README with the required
    YAML front matter. Upload that folder to a Docker Space and it builds.

    Usage:
        .\scripts\build-space.ps1
        .\scripts\build-space.ps1 -Out D:\veriguard-space
#>
param(
    [string]$Out = ""
)

$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
if (-not $Out) { $Out = Join-Path $root "dist\space" }
$Out = [System.IO.Path]::GetFullPath($Out)

if (Test-Path $Out) {
    # Only ever delete a folder this script owns.
    if ($Out -notmatch '[\\/](dist[\\/]space|veriguard-space)$') {
        throw "Refusing to clear $Out - output path must end in dist\space or veriguard-space."
    }
    Remove-Item -Recurse -Force $Out
}
New-Item -ItemType Directory -Force -Path $Out | Out-Null

function Copy-Tree {
    param([string]$From, [string]$To, [string[]]$Exclude = @())
    $base = (Resolve-Path $From).Path
    Get-ChildItem -Path $From -Recurse -File -Force | ForEach-Object {
        $relative = $_.FullName.Substring($base.Length).TrimStart('\', '/')
        $skip = $false
        foreach ($pattern in $Exclude) {
            if ($relative -like $pattern) { $skip = $true; break }
        }
        if ($skip) { return }
        $target = Join-Path $To $relative
        New-Item -ItemType Directory -Force -Path (Split-Path -Parent $target) | Out-Null
        Copy-Item $_.FullName $target
    }
}

Copy-Item (Join-Path $root "Dockerfile") $Out
Copy-Item (Join-Path $root "requirements.txt") $Out
Copy-Item (Join-Path $root "requirements-deploy.txt") $Out
Copy-Item (Join-Path $root ".dockerignore") $Out
Copy-Item (Join-Path $root "deploy\hf-space-README.md") (Join-Path $Out "README.md")

foreach ($dir in @("backend", "src", "frontend", "models")) {
    Copy-Tree -From (Join-Path $root $dir) -To (Join-Path $Out $dir) `
        -Exclude @("__pycache__\*", "*\__pycache__\*")
}

Copy-Tree -From (Join-Path $root "data\samples") -To (Join-Path $Out "data\samples")
New-Item -ItemType Directory -Force -Path (Join-Path $Out "data\processed") | Out-Null
Copy-Item (Join-Path $root "data\processed\provenance.json") (Join-Path $Out "data\processed\provenance.json")

# The Space build fails late if a model artifact is missing, so check now.
$required = @(
    "Dockerfile", "README.md", "requirements-deploy.txt",
    "backend\main.py",
    "src\config.py", "src\predict.py",
    "frontend\index.html", "frontend\app.js", "frontend\styles.css",
    "models\essay_models.pkl", "models\essay_featurizer.pkl", "models\essay_meta.pkl",
    "models\code_models.pkl", "models\code_featurizer.pkl", "models\code_meta.pkl",
    "models\evaluation_report.json",
    "data\samples\sample_essay_ai.txt",
    "data\processed\provenance.json"
)
$missing = $required | Where-Object { -not (Test-Path (Join-Path $Out $_)) }
if ($missing) {
    throw "Bundle incomplete, missing: $($missing -join ', ')"
}

$files = Get-ChildItem -Path $Out -Recurse -File
$sizeMb = [math]::Round((($files | Measure-Object Length -Sum).Sum / 1MB), 2)
Write-Host ""
Write-Host "[veriguard] Space bundle ready: $Out" -ForegroundColor Green
Write-Host "[veriguard] $($files.Count) files, $sizeMb MB" -ForegroundColor Green
Write-Host ""
Write-Host "Next:" -ForegroundColor Cyan
Write-Host "  1. huggingface.co -> New Space -> SDK: Docker -> Create"
Write-Host "  2. clone it, copy everything from $Out into the clone, commit, push"
Write-Host "     (or drag the folder contents into the Space's Files tab)"
Write-Host "  3. wait for the build, then open https://huggingface.co/spaces/<user>/<space>"
