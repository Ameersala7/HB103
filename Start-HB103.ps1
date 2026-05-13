$ErrorActionPreference = "Stop"

$root = Split-Path -Parent $MyInvocation.MyCommand.Path
$venvPython = Join-Path $root ".venv\Scripts\python.exe"
$pythonExe = if (Test-Path $venvPython) { $venvPython } else { "python" }
$guardScript = Join-Path $root "hb103_guard.py"
$appScript = Join-Path $root "app.py"

function Stop-HB103Running {
    param(
        [string]$RootPath
    )

    $resolvedRoot = (Resolve-Path -LiteralPath $RootPath).Path.TrimEnd("\")
    $processes = Get-CimInstance Win32_Process -ErrorAction SilentlyContinue
    foreach ($process in $processes) {
        $commandLine = ([string]$process.CommandLine) -replace "/", "\"
        if (-not $commandLine) {
            continue
        }

        $matchesRoot = $commandLine.IndexOf($resolvedRoot, [System.StringComparison]::OrdinalIgnoreCase) -ge 0
        $matchesHb103Path =
            ($commandLine.IndexOf("Hexugenal Blocks HB103", [System.StringComparison]::OrdinalIgnoreCase) -ge 0) -or
            ($commandLine.IndexOf("Hexugenal Blocks\HB103", [System.StringComparison]::OrdinalIgnoreCase) -ge 0)
        $isHb103Guard = ($matchesRoot -or $matchesHb103Path) -and ($commandLine -like "*hb103_guard.py*")
        $isLegacyHb103WorkerGuard = ($matchesRoot -or $matchesHb103Path) -and ($commandLine -like "*worker_guard.py*")
        $isWorkerScript = $commandLine -like "*worker.py*"
        $isStreamlitApp = ($commandLine -like "*streamlit*") -and ($commandLine -like "*run*") -and ($commandLine -like "*app.py*")
        $isPort8503 = ($commandLine -like "*--server.port*8503*")
        $isHb103Process =
            $isHb103Guard -or
            $isLegacyHb103WorkerGuard -or
            (($matchesRoot -or $matchesHb103Path) -and ($isWorkerScript -or $isStreamlitApp)) -or
            ($isStreamlitApp -and $isPort8503)

        if (-not $isHb103Process) {
            continue
        }

        try {
            & taskkill.exe /PID $process.ProcessId /T /F *> $null
            if ($LASTEXITCODE -eq 0) {
                Write-Host "Stopped HB103 process $($process.ProcessId)."
            }
        } catch {
        }
    }
}

Write-Host "HB103 launcher"
Write-Host "Root: $root"
Write-Host "Python: $pythonExe"

Stop-HB103Running -RootPath $root

Write-Host "Starting worker guard..."
Start-Process -FilePath $pythonExe -ArgumentList "`"$guardScript`"" -WorkingDirectory $root -WindowStyle Hidden | Out-Null

Write-Host "Starting Streamlit UI on port 8503..."
Start-Process -FilePath $pythonExe -ArgumentList "-m", "streamlit", "run", "`"$appScript`"", "--server.port", "8503" -WorkingDirectory $root -WindowStyle Hidden | Out-Null
Start-Sleep -Seconds 3

Write-Host "Opening browser..."
Start-Process "http://localhost:8503" | Out-Null

Write-Host "HB103 started."
