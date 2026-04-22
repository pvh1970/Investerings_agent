# signal_phase.ps1 — Kjøres om morgenen (f.eks. 09:00) av Windows Task Scheduler
# Signalfasen: skann markedet, analyser kandidater, kølegg limitordrer for dagen.
#
# Oppsett i Task Scheduler:
#   Trigger:  Daglig kl. 09:00, man–fre
#   Action:   powershell.exe -NonInteractive -ExecutionPolicy Bypass -File "C:\Users\paalh\projects\Investerings_agent\tasks\signal_phase.ps1"
#   Start in: C:\Users\paalh\projects\Investerings_agent

$ErrorActionPreference = "Stop"

$ProjectDir = Split-Path -Parent $PSScriptRoot
$Python     = "C:\Users\paalh\AppData\Local\Programs\Python\Python311\python.exe"
$LogDir     = Join-Path $ProjectDir "reports\logs"
$LogFile    = Join-Path $LogDir "signal_phase_$(Get-Date -Format 'yyyy-MM-dd').log"

# Opprett logg-katalog hvis den mangler
if (-not (Test-Path $LogDir)) { New-Item -ItemType Directory -Path $LogDir | Out-Null }

function Write-Log {
    param([string]$Message)
    $line = "$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')  $Message"
    Write-Host $line
    Add-Content -Path $LogFile -Value $line -Encoding UTF8
}

Write-Log "=== SIGNAL-FASE STARTER ==="
Write-Log "Prosjektkatalog: $ProjectDir"

# Sjekk at børsen er åpen (Oslo Børs: man–fre, norske helligdager ikke sjekket her)
$today = (Get-Date).DayOfWeek
if ($today -eq "Saturday" -or $today -eq "Sunday") {
    Write-Log "Weekend — hopper over signal-fase."
    exit 0
}

Set-Location $ProjectDir

try {
    $proc = Start-Process -FilePath $Python `
        -ArgumentList "main.py", "--signal" `
        -WorkingDirectory $ProjectDir `
        -RedirectStandardOutput "$LogDir\signal_stdout_$(Get-Date -Format 'yyyy-MM-dd').log" `
        -RedirectStandardError  "$LogDir\signal_stderr_$(Get-Date -Format 'yyyy-MM-dd').log" `
        -NoNewWindow -PassThru -Wait

    if ($proc.ExitCode -ne 0) {
        Write-Log "FEIL: python main.py --signal avsluttet med kode $($proc.ExitCode)"
        exit $proc.ExitCode
    }
    Write-Log "Signal-fase fullfort OK (exit 0)"
} catch {
    Write-Log "UNNTAK: $_"
    exit 1
}

Write-Log "=== SIGNAL-FASE FERDIG ==="
