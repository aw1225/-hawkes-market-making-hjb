param([string]$CompilerPath = "")
$ErrorActionPreference = "Stop"
$paperRoot = $PSScriptRoot
$projectRoot = Split-Path -Parent $paperRoot
$buildRoot = Join-Path $projectRoot "research_automation/output/latex_v1_1"
if (!$CompilerPath) {
    $found = Get-Command pdflatex -ErrorAction SilentlyContinue
    if ($found) { $CompilerPath = $found.Source }
}
if (!$CompilerPath -or !(Test-Path -LiteralPath $CompilerPath -PathType Leaf)) {
    Write-Output "PDF recompilation pending: no existing pdflatex executable was found."
    Write-Output "Use an existing compiler with -CompilerPath, or compile the files listed in paper/README_V1_1.md externally."
    exit 2
}
New-Item -ItemType Directory -Path $buildRoot -Force | Out-Null
Push-Location $paperRoot
try {
    for ($pass = 1; $pass -le 3; $pass++) {
        & $CompilerPath -interaction=nonstopmode -halt-on-error "-output-directory=$buildRoot" "-jobname=PROJECT2_FULL_MANUSCRIPT_v1_1" PROJECT2_FULL_MANUSCRIPT.tex
        if ($LASTEXITCODE -ne 0) { throw "LaTeX pass $pass failed; inspect $buildRoot." }
    }
    Copy-Item -LiteralPath (Join-Path $buildRoot "PROJECT2_FULL_MANUSCRIPT_v1_1.pdf") -Destination (Join-Path $paperRoot "PROJECT2_FULL_MANUSCRIPT_v1_1.pdf")
    Write-Output "Built paper/PROJECT2_FULL_MANUSCRIPT_v1_1.pdf; inspect it before PDF freeze."
} finally {
    Pop-Location
}
