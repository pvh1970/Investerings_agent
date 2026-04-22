# register_tasks.ps1 — Registrer signal- og fyll-fase som daglige Windows-oppgaver.
# Kjør én gang som administrator:
#   powershell -ExecutionPolicy Bypass -File "tasks\register_tasks.ps1"

#Requires -RunAsAdministrator

$ProjectDir  = Split-Path -Parent $PSScriptRoot
$SignalScript = Join-Path $ProjectDir "tasks\signal_phase.ps1"
$FillScript   = Join-Path $ProjectDir "tasks\fill_phase.ps1"
$PSExe        = "powershell.exe"

function Register-AgentTask {
    param(
        [string]$TaskName,
        [string]$ScriptPath,
        [string]$TriggerTime,   # HH:mm
        [string]$Description
    )

    # Fjern gammel oppgave hvis den finnes
    if (Get-ScheduledTask -TaskName $TaskName -ErrorAction SilentlyContinue) {
        Unregister-ScheduledTask -TaskName $TaskName -Confirm:$false
        Write-Host "Eksisterende oppgave '$TaskName' fjernet."
    }

    $action  = New-ScheduledTaskAction `
        -Execute $PSExe `
        -Argument "-NonInteractive -ExecutionPolicy Bypass -File `"$ScriptPath`"" `
        -WorkingDirectory $ProjectDir

    # Man–fre, starter kl. TriggerTime
    $trigger = New-ScheduledTaskTrigger -Weekly `
        -DaysOfWeek Monday, Tuesday, Wednesday, Thursday, Friday `
        -At $TriggerTime

    $settings = New-ScheduledTaskSettingsSet `
        -ExecutionTimeLimit (New-TimeSpan -Hours 1) `
        -StartWhenAvailable `
        -RunOnlyIfNetworkAvailable

    $principal = New-ScheduledTaskPrincipal `
        -UserId $env:USERNAME `
        -LogonType S4U `
        -RunLevel Limited

    Register-ScheduledTask `
        -TaskName    $TaskName `
        -Action      $action `
        -Trigger     $trigger `
        -Settings    $settings `
        -Principal   $principal `
        -Description $Description `
        -Force | Out-Null

    Write-Host "Oppgave '$TaskName' registrert — kjorer kl. $TriggerTime man-fre."
}

Register-AgentTask `
    -TaskName    "InvesteringsagentSignal" `
    -ScriptPath  $SignalScript `
    -TriggerTime "09:00" `
    -Description "Investeringsagent: signalfase (skann + analyser + koylegg limitordrer)"

Register-AgentTask `
    -TaskName    "InvesteringsagentFyll" `
    -ScriptPath  $FillScript `
    -TriggerTime "17:30" `
    -Description "Investeringsagent: fyllfase (sjekk OHLC og utfor fylte ordrer)"

Write-Host ""
Write-Host "Ferdig. Verifiser med: Get-ScheduledTask | Where-Object { `$_.TaskName -like 'Investeringsagent*' }"
