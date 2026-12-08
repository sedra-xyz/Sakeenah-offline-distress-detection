# Sakeenah - Level 3 (Gemini Flash) run.  Double-click RUN_GEMINI.bat.
# If Google's daily limit is reached, it stops safely; double-click again later and it continues.
# Does not change anything in src/ or data/. The API key is only kept in memory, never saved.
param([string]$Model = "gemini-3.8-flash", [double]$Rpm = 9)

$ErrorActionPreference = "Continue"
Set-Location -Path $PSScriptRoot
$env:PYTHONUTF8 = "1"
$env:PYTHONIOENCODING = "utf-8"
New-Item -ItemType Directory -Force -Path "logs" | Out-Null
$tag = $Model.Replace(":", "-").Replace("/", "-")
$expected = @{ "sakeenah" = 300; "ar_symptom" = 190; "kaggle_test" = 95; "kaggle_asr" = 198 }

function Step($msg) { Write-Host ""; Write-Host "==== $msg ====" -ForegroundColor Cyan }
function Fail($msg) { Write-Host ""; Write-Host "STOPPED: $msg" -ForegroundColor Red; Read-Host "Press Enter to close"; exit 1 }

# ---------- 1. Python environment ----------
Step "1/4  Checking the Python environment"
$py = Join-Path $PSScriptRoot ".venv\Scripts\python.exe"
if (-not (Test-Path $py)) { Fail "The .venv folder is missing. Run RUN_OLLAMA.bat once first (it sets up Python)." }
& $py -c "import google.genai" 2>$null
if ($LASTEXITCODE -ne 0) {
    Write-Host "Installing the Gemini package (google-genai)..."
    & $py -m pip install "google-genai>=1.0"
    if ($LASTEXITCODE -ne 0) { Fail "pip install google-genai failed (see above)." }
}
Write-Host "Python is ready." -ForegroundColor Green

# ---------- 2. API key ----------
Step "2/4  API key"
if (-not $env:GEMINI_API_KEY) {
    Write-Host "Get a free key at https://aistudio.google.com/apikey"
    Write-Host "Paste it below (right-click or Ctrl+V). It will not show on screen and is not saved."
    $sec = Read-Host "Gemini API key" -AsSecureString
    $env:GEMINI_API_KEY = [Runtime.InteropServices.Marshal]::PtrToStringAuto([Runtime.InteropServices.Marshal]::SecureStringToBSTR($sec))
    if (-not $env:GEMINI_API_KEY) { Fail "No key entered." }
}
Write-Host "Key set for this window only." -ForegroundColor Green

# ---------- 3. Run ----------
Step "3/4  Running Gemini (about 635 requests, paced at $Rpm per minute = roughly 70+ minutes)"
Write-Host "It prints progress every 25 requests. Waiting for rate limits is normal."
Write-Host "Ctrl+C is safe: every answer is saved and the next run continues."
$stamp = Get-Date -Format "yyyyMMdd_HHmm"
& $py -u tools/gemini_run.py --model $Model --rpm $Rpm 2>&1 | Tee-Object -FilePath "logs\gemini_$stamp.log"
$code = $LASTEXITCODE
if ($code -eq 2) {
    Write-Host ""
    Write-Host "Google's DAILY limit for this key is used up. Nothing is lost - all answers so far are saved." -ForegroundColor Yellow
    Write-Host "The limit resets at midnight US Pacific time = 11:00 AM Riyadh time." -ForegroundColor Yellow
    Write-Host "After that, double-click the SAME .bat file again and it continues where it stopped." -ForegroundColor Yellow
    Read-Host "Press Enter to close"; exit 2
}
if ($code -eq 3) { Fail "Google rejected the key or the model name (see the message above). Check the key and try again." }
if ($code -ne 0) { Fail "The run stopped because of repeated errors (see above). Progress is saved - double-click the same .bat file again." }

# ---------- 4. Checks + scoring ----------
Step "4/4  Checking the results and scoring"
$problems = @()
foreach ($set in $expected.Keys) {
    $f = "results\external\llm__${tag}__$set.csv"
    if (-not (Test-Path $f)) { $problems += "Missing file: $f"; continue }
    $rows = (Import-Csv $f).Count
    if ($rows -ne $expected[$set]) { $problems += "$f has $rows rows, expected $($expected[$set])." }
}
if ($problems.Count -gt 0) { foreach ($p in $problems) { Write-Host " - $p" -ForegroundColor Red }; Fail "The run is not complete. Paste this message to Claude." }
Write-Host "All 4 sets complete." -ForegroundColor Green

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

# Bundle everything for Lina: Llama + Gemini predictions, scores, and the safe runner
$files = @(Get-ChildItem "results\external" -Filter "llm__*") + @(Get-ChildItem "results\external" -Filter "deploy__llm__*") +
         @(Get-Item "results\external_results.csv", "results\external_deployment.csv", "tools\gemini_run.py", "NOTE_for_Lina.txt")
$zip = "SEND_TO_LINA.zip"
Compress-Archive -Path $files.FullName -DestinationPath $zip -Force
Write-Host ""
Write-Host "DONE. Send this file to Lina: $PSScriptRoot\$zip" -ForegroundColor Green
Read-Host "Press Enter to close"
