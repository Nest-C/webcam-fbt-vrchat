# Webcam FBT for VRChat - setup checker
# Finds a compatible Python (official CPython 3.10 - 3.12, 64-bit).
# If none is found, shows the terms and installs Python 3.12 only after the user agrees.
# Then creates .venv and installs the required packages.
# Exit code 0 = ready, anything else = not ready.

$ErrorActionPreference = "Stop"
Set-Location -Path $PSScriptRoot

$PyVersion   = "3.12.10"
$PyInstaller = "https://www.python.org/ftp/python/$PyVersion/python-$PyVersion-amd64.exe"
$VenvPython  = Join-Path $PSScriptRoot ".venv\Scripts\python.exe"
$Marker      = Join-Path $PSScriptRoot ".venv\setup_ok.txt"
$ReqFile     = Join-Path $PSScriptRoot "requirements.txt"

function Write-Title($text) {
    Write-Host ""
    Write-Host "== $text ==" -ForegroundColor Cyan
}

# Runs a python candidate and returns info about it, or $null if it can't run.
function Get-PyInfo([string]$exe, [string[]]$preArgs) {
    $code = "import sys,platform;print('%d %d %s %s %s' % (sys.version_info[0], sys.version_info[1], sys.platform, 'MSC' in sys.version, platform.architecture()[0]));print(sys.executable)"
    try {
        $out = & $exe @preArgs -c $code 2>$null
        if ($LASTEXITCODE -ne 0 -or -not $out) { return $null }
        $lines = @($out)
        $p = $lines[0].Trim().Split(" ")
        return [pscustomobject]@{
            Major = [int]$p[0]; Minor = [int]$p[1]; Platform = $p[2]
            Official = ($p[3] -eq "True"); Bits = $p[4]; Path = $lines[1].Trim()
        }
    } catch { return $null }
}

function Test-Compatible($info) {
    return ($info -and $info.Major -eq 3 -and $info.Minor -ge 10 -and $info.Minor -le 12 `
            -and $info.Platform -eq "win32" -and $info.Official -and $info.Bits -eq "64bit")
}

function Find-CompatiblePython {
    $candidates = @()
    foreach ($v in "3.12", "3.11", "3.10") { $candidates += ,@("py", @("-$v")) }
    $candidates += ,@("python", @())
    foreach ($v in "312", "311", "310") {
        $candidates += ,@("$env:LOCALAPPDATA\Programs\Python\Python$v\python.exe", @())
        $candidates += ,@("$env:ProgramFiles\Python$v\python.exe", @())
    }
    foreach ($c in $candidates) {
        $exe = $c[0]
        if ($exe -notin @("py", "python") -and -not (Test-Path $exe)) { continue }
        if ($exe -in @("py", "python") -and -not (Get-Command $exe -ErrorAction SilentlyContinue)) { continue }
        $info = Get-PyInfo $exe $c[1]
        if ($info) {
            $label = "Python $($info.Major).$($info.Minor) $($info.Bits) at $($info.Path)"
            if (Test-Compatible $info) {
                Write-Host "  [OK]   $label" -ForegroundColor Green
                return $info.Path
            } else {
                $why = @()
                if (-not $info.Official -or $info.Platform -ne "win32") { $why += "not the official python.org build (e.g. MSYS2)" }
                if ($info.Minor -lt 10 -or $info.Minor -gt 12) { $why += "version must be 3.10 - 3.12" }
                if ($info.Bits -ne "64bit") { $why += "must be 64-bit" }
                Write-Host "  [skip] $label - $($why -join ', ')" -ForegroundColor DarkYellow
            }
        }
    }
    return $null
}

function Show-TermsAndAsk {
    Write-Title "Python is required"
    Write-Host "No compatible Python was found on this PC."
    Write-Host "This setup can install the following for you:"
    Write-Host ""
    Write-Host "  1. Python $PyVersion (64-bit) from python.org, for this Windows user only"
    Write-Host "     License: Python Software Foundation License"
    Write-Host "     https://docs.python.org/3/license.html"
    Write-Host ""
    Write-Host "  2. Python packages from PyPI, into this folder only (.venv):"
    Write-Host "     mediapipe     - Apache License 2.0 (Google)"
    Write-Host "     opencv-python - MIT / Apache License 2.0"
    Write-Host "     python-osc    - Unlicense"
    Write-Host "     numpy         - BSD License"
    Write-Host ""
    Write-Host "  3. The MediaPipe pose model (~10 MB) from Google, on first start."
    Write-Host ""
    Write-Host "By typing Y you confirm you have read and accept these license terms"
    Write-Host "and allow the download and installation. Nothing is installed if you type N."
    Write-Host ""
    $answer = Read-Host "Accept and install? (Y/N)"
    return ($answer -match "^\s*(y|yes)\s*$")
}

function Install-Python {
    Write-Title "Installing Python $PyVersion"
    $winget = Get-Command winget -ErrorAction SilentlyContinue
    if ($winget) {
        Write-Host "Using winget..."
        & winget install --exact --id Python.Python.3.12 --version $PyVersion --scope user `
            --accept-package-agreements --accept-source-agreements --silent
        if ($LASTEXITCODE -eq 0) { return }
        Write-Host "winget did not finish (code $LASTEXITCODE). Trying the python.org installer instead..." -ForegroundColor DarkYellow
    }
    $tmp = Join-Path $env:TEMP "python-$PyVersion-amd64.exe"
    Write-Host "Downloading $PyInstaller"
    [Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12
    Invoke-WebRequest -Uri $PyInstaller -OutFile $tmp -UseBasicParsing
    Write-Host "Running installer (a progress window will appear)..."
    $p = Start-Process -FilePath $tmp -Wait -PassThru -ArgumentList @(
        "/passive", "InstallAllUsers=0", "InstallLauncherAllUsers=0", "Include_launcher=1",
        "PrependPath=1", "Include_test=0", "Shortcuts=0")
    Remove-Item $tmp -ErrorAction SilentlyContinue
    if ($p.ExitCode -ne 0) { throw "Python installer failed with exit code $($p.ExitCode)." }
}

# ---------------------------------------------------------------------------
try {
    # Already set up with a good environment? Then we're done.
    if ((Test-Path $VenvPython) -and (Test-Path $Marker)) {
        $venvInfo = Get-PyInfo $VenvPython @()
        $reqHash = (Get-FileHash $ReqFile -Algorithm SHA256).Hash
        if ((Test-Compatible $venvInfo) -and ((Get-Content $Marker -Raw).Trim() -eq $reqHash)) {
            exit 0
        }
    }
    if (Test-Path (Join-Path $PSScriptRoot ".venv")) {
        Write-Host "Existing environment is incomplete, out of date or uses the wrong Python - rebuilding it."
        Remove-Item (Join-Path $PSScriptRoot ".venv") -Recurse -Force
    }

    Write-Title "Checking installed Python versions"
    $python = Find-CompatiblePython

    if (-not $python) {
        if (-not (Show-TermsAndAsk)) {
            Write-Host ""
            Write-Host "Cancelled. Nothing was installed." -ForegroundColor Yellow
            Write-Host "You can install Python 3.12 yourself from https://www.python.org/downloads/"
            Write-Host "(64-bit Windows installer, tick 'Add python.exe to PATH'), then run this again."
            exit 2
        }
        Install-Python
        $python = Find-CompatiblePython
        if (-not $python) { throw "Python was installed but could not be found. Please restart your PC and run this again." }
    }

    Write-Title "Creating environment in .venv"
    & $python -m venv .venv
    if ($LASTEXITCODE -ne 0) { throw "Could not create the virtual environment." }

    Write-Title "Installing packages (this can take a few minutes)"
    & $VenvPython -m pip install --upgrade pip
    & $VenvPython -m pip install -r $ReqFile
    if ($LASTEXITCODE -ne 0) { throw "Package installation failed. Check your internet connection and try again." }

    & $VenvPython -c "import mediapipe, cv2, pythonosc, numpy; print('All packages OK, mediapipe', mediapipe.__version__)"
    if ($LASTEXITCODE -ne 0) { throw "Packages installed but failed to load." }

    (Get-FileHash $ReqFile -Algorithm SHA256).Hash | Set-Content $Marker
    Write-Host ""
    Write-Host "Setup complete." -ForegroundColor Green
    exit 0
}
catch {
    Write-Host ""
    Write-Host "SETUP ERROR: $($_.Exception.Message)" -ForegroundColor Red
    exit 1
}
