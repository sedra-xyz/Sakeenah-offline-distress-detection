# Sakeenah - Level 2 (Llama via Ollama) full run.
# Usage:  double-click RUN_OLLAMA.bat     (or: RUN_OLLAMA.bat llama3.2:3b)
# Does not change anything in src/ or data/. Only writes to .venv, results/ and logs/.
param([string]$Model = "llama3.2:1b", [string]$Only = "")

$ErrorActionPreference = "Continue"
Set-Location -Path $PSScriptRoot
$env:PYTHONUTF8 = "1"
$env:PYTHONIOENCODING = "utf-8"
New-Item -ItemType Directory -Force -Path "logs" | Out-Null
$tag = $Model.Replace(":", "-").Replace("/", "-")
$expected = @{ "sakeenah" = 300; "ar_symptom" = 190; "kaggle_test" = 95; "kaggle_asr" = 198 }

function Step($msg) { Write-Host ""; Write-Host "==== $msg ====" -ForegroundColor Cyan }
function Fail($msg) { Write-Host ""; Write-Host "STOPPED: $msg" -ForegroundColor Red; Read-Host "Press Enter to close"; exit 1 }

# ---------- 1. Ollama ----------
Step "1/6  Checking Ollama"
if (-not (Get-Command ollama -ErrorAction SilentlyContinue)) {
    Fail "The 'ollama' command was not found. Install Ollama from https://ollama.com/download, then run this again."
}
function OllamaUp { try { Invoke-RestMethod -Uri "http://localhost:11434/api/tags" -TimeoutSec 5 | Out-Null; return $true } catch { return $false } }
if (-not (OllamaUp)) {
    Write-Host "Ollama is not running - starting it..."
    Start-Process -FilePath "ollama" -ArgumentList "serve" -WindowStyle Hidden
    for ($i = 0; $i -lt 20 -and -not (OllamaUp); $i++) { Start-Sleep -Seconds 1 }
    if (-not (OllamaUp)) { Fail "Could not start Ollama. Open the Ollama app (llama icon near the clock), then run this again." }
}
Write-Host "Ollama is running." -ForegroundColor Green

# ---------- 2. Python 3.11 ----------
Step "2/6  Checking Python 3.11"
$py311 = $false
try { $v = & py -3.11 --version 2>&1; if ("$v" -match "3\.11") { $py311 = $true } } catch {}
if (-not $py311) {
    Write-Host "Python 3.11 is not installed (3.13 breaks camel-tools, so 3.11 is needed)." -ForegroundColor Yellow
    $ans = Read-Host "Install Python 3.11 now with winget? (y/n)"
    if ($ans -ne "y") { Fail "Install Python 3.11 from https://www.python.org/downloads/release/python-3119/ then run this again." }
    winget install -e --id Python.Python.3.11 --accept-source-agreements
    Fail "Python 3.11 was installed. Close this window and double-click RUN_OLLAMA.bat again."
}
Write-Host "Found $v" -ForegroundColor Green

# ---------- 3. Virtual environment + packages ----------
Step "3/6  Setting up the Python environment (first time takes a few minutes)"
$py = Join-Path $PSScriptRoot ".venv\Scripts\python.exe"
if (-not (Test-Path $py)) { & py -3.11 -m venv .venv }
if (-not (Test-Path $py)) { Fail "Could not create the .venv folder." }
if (-not (Test-Path ".venv\.installed")) {
    & $py -m pip install --upgrade pip --quiet
    & $py -m pip install -r requirements.txt
    if ($LASTEXITCODE -ne 0) { Fail "pip install failed (see the messages above)." }
    New-Item -ItemType File -Path ".venv\.installed" | Out-Null
}
& $py -c "import camel_tools, pandas, sklearn, scipy; print('packages OK')"
if ($LASTEXITCODE -ne 0) { Remove-Item ".venv\.installed" -ErrorAction SilentlyContinue; Fail "Packages are missing. Run this again." }

# ---------- 4. Model ----------
Step "4/6  Downloading the model $Model (skipped if you already have it)"
ollama pull $Model
if ($LASTEXITCODE -ne 0) { Fail "ollama pull $Model failed. Check your internet connection." }

# ---------- 5. Quick check, then full run ----------
if ($Only -ne "") {
    Step "5/6  Re-running only the '$Only' set"
    $dep = "results\external\deploy__llm__$tag.json"
    if (Test-Path $dep) { Copy-Item $dep "$dep.bak" -Force }
    & $py -u src/llm_eval.py --backend ollama --model $Model --sets $Only 2>&1 | Tee-Object -FilePath "logs\only_${tag}_$Only.log"
    if (Test-Path "$dep.bak") { Move-Item "$dep.bak" $dep -Force }   # keep the latency from the full run
    $runLog = "logs\only_${tag}_$Only.log"
} else {
    Step "5/6  Quick check: 20 sentences"
    & $py -u src/llm_eval.py --backend ollama --model $Model --limit 20 --sets sakeenah 2>&1 | Tee-Object -FilePath "logs\quick_$tag.log"
    if (Select-String -Path "logs\quick_$tag.log" -Pattern "^error:" -Quiet) { Fail "The quick check had errors (see above). Fix them before the full run." }
    Write-Host "Quick check passed." -ForegroundColor Green

    Step "Full run: 783 sentences in 4 sets. This can take 15-60 minutes."
    Write-Host "It prints one line per finished set and looks frozen in between - that is normal."
    Write-Host "Keep the laptop plugged in and awake. Ctrl+C stops it."
    $start = Get-Date
    & $py -u src/llm_eval.py --backend ollama --model $Model 2>&1 | Tee-Object -FilePath "logs\full_$tag.log"
    Write-Host ("Full run took {0:N0} minutes." -f ((Get-Date) - $start).TotalMinutes)
    $runLog = "logs\full_$tag.log"
}

# ---------- 6. Checks + scoring ----------
Step "6/6  Checking the results and scoring"
$problems = @()
$errCount = @(Select-String -Path $runLog -Pattern "^error:").Count
if ($errCount -gt 0) { $problems += "$errCount sentences failed (lines starting with 'error:' in $runLog). Failed sentences are counted as 'normal', so the scores would be wrong." }
foreach ($set in $expected.Keys) {
    $f = "results\external\llm__${tag}__$set.csv"
    if (-not (Test-Path $f)) { $problems += "Missing file: $f"; continue }
    $rows = (Import-Csv $f).Count
    if ($rows -ne $expected[$set]) { $problems += "$f has $rows rows, expected $($expected[$set]) (run did not finish)." }
}
if ($problems.Count -gt 0) {
    Write-Host ""
    foreach ($p in $problems) { Write-Host " - $p" -ForegroundColor Red }
    Fail "The run is not complete. Paste this message to Claude."
}
Write-Host "All 4 sets complete, no errors." -ForegroundColor Green

& $py src/evaluate_external.py *> "logs\scores.log"
if ($LASTEXITCODE -ne 0) { Get-Content "logs\scores.log"; Fail "Scoring failed (see above)." }

$res = Import-Csv "results\external_results.csv" | Where-Object { $_.model -eq $tag -and $_.task -eq "1" }
Write-Host ""
Write-Host "Results for $Model (Task 1):" -ForegroundColor Cyan
$res | Select-Object testset, n,
    @{n="distress_recall"; e={ if ($_.recall) { [math]::Round([double]$_.recall, 3) } }},
    @{n="precision"; e={ if ($_.precision) { [math]::Round([double]$_.precision, 3) } }},
    @{n="macro_f1"; e={ if ($_.macro_f1) { [math]::Round([double]$_.macro_f1, 3) } }} | Format-Table -AutoSize
Get-Content "results\external\deploy__llm__$tag.json"

# Bundle the files Lina needs
$zip = "SEND_TO_LINA_$tag.zip"
$files = @(Get-ChildItem "results\external" -Filter "*llm__$tag*") + @(Get-Item "results\external_results.csv", "results\external_deployment.csv")
Compress-Archive -Path $files.FullName -DestinationPath $zip -Force
Write-Host ""
Write-Host "DONE. Send this file to Lina: $PSScriptRoot\$zip" -ForegroundColor Green
Read-Host "Press Enter to close"
