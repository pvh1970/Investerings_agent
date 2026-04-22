# fill_phase.ps1 — Kjøres om ettermiddagen (f.eks. 17:30) av Windows Task Scheduler
# Fyllfasen: hent dagens OHLC, utfør limitordrer som ble fylt i løpet av dagen.
#
# Oppsett i Task Scheduler:
#   Trigger:  Daglig kl. 17:30, man–fre
#   Action:   powershell.exe -NonInteractive -ExecutionPolicy Bypass -File "C:\Users\paalh\projects\Investerings_agent\tasks\fill_phase.ps1"
#   Start in: C:\Users\paalh\projects\Investerings_agent

$ErrorActionPreference = "Stop"

$ProjectDir = Split-Path -Parent $PSScriptRoot
$Python     = "C:\Users\paalh\AppData\Local\Programs\Python\Python311\python.exe"
$LogDir     = Join-Path $ProjectDir "reports\logs"
$LogFile    = Join-Path $LogDir "fill_phase_$(Get-Date -Format 'yyyy-MM-dd').log"

if (-not (Test-Path $LogDir)) { New-Item -ItemType Directory -Path $LogDir | Out-Null }

function Write-Log {
    param([string]$Message)
    $line = "$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')  $Message"
    Write-Host $line
    Add-Content -Path $LogFile -Value $line -Encoding UTF8
}

Write-Log "=== FYLL-FASE STARTER ==="
Write-Log "Prosjektkatalog: $ProjectDir"

$today = (Get-Date).DayOfWeek
if ($today -eq "Saturday" -or $today -eq "Sunday") {
    Write-Log "Weekend — hopper over fyll-fase."
    exit 0
}

Set-Location $ProjectDir

try {
    $proc = Start-Process -FilePath $Python `
        -ArgumentList "main.py", "--fill-check" `
        -WorkingDirectory $ProjectDir `
        -RedirectStandardOutput "$LogDir\fill_stdout_$(Get-Date -Format 'yyyy-MM-dd').log" `
        -RedirectStandardError  "$LogDir\fill_stderr_$(Get-Date -Format 'yyyy-MM-dd').log" `
        -NoNewWindow -PassThru -Wait

    if ($proc.ExitCode -ne 0) {
        Write-Log "FEIL: python main.py --fill-check avsluttet med kode $($proc.ExitCode)"
        exit $proc.ExitCode
    }
    Write-Log "Fyll-fase fullfort OK (exit 0)"
} catch {
    Write-Log "UNNTAK: $_"
    exit 1
}

Write-Log "=== FYLL-FASE FERDIG ==="
