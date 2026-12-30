<#
One command per thing to try. Works from the main folder and from a git worktree.

  powershell -ExecutionPolicy Bypass -File scripts\demo.ps1 up       # start everything
  powershell -ExecutionPolicy Bypass -File scripts\demo.ps1 sim      # one test scenario (near_miss)
  powershell -ExecutionPolicy Bypass -File scripts\demo.ps1 sim driver   # ... or another one
  powershell -ExecutionPolicy Bypass -File scripts\demo.ps1 simall   # all 10 in a row, on screen
  powershell -ExecutionPolicy Bypass -File scripts\demo.ps1 check    # all 10, PASS / FAIL, no screen
  powershell -ExecutionPolicy Bypass -File scripts\demo.ps1 camera   # real camera clip
  powershell -ExecutionPolicy Bypass -File scripts\demo.ps1 staged   # build the near-miss video
  powershell -ExecutionPolicy Bypass -File scripts\demo.ps1 test     # all automated tests
  powershell -ExecutionPolicy Bypass -File scripts\demo.ps1 telegram # find your Telegram chat id
  powershell -ExecutionPolicy Bypass -File scripts\demo.ps1 summary  # send the 24 h summary now
  powershell -ExecutionPolicy Bypass -File scripts\demo.ps1 live     # watch a camera live (Ctrl+C stops)
  powershell -ExecutionPolicy Bypass -File scripts\demo.ps1 snapshot # camera picture with a pixel grid
  powershell -ExecutionPolicy Bypass -File scripts\demo.ps1 down     # stop (data is kept)
#>
param(
    [Parameter(Mandatory = $true, Position = 0)]
    [ValidateSet("up", "sim", "simall", "check", "camera", "staged", "test", "telegram", "summary", "live", "snapshot", "down")]
    [string]$Action,
    [Parameter(Position = 1)]
    [ValidateSet("near_miss", "two_people", "close_call", "dock_lane", "dock_lane_forklift",
        "safe_pass", "parked_forklift", "driver", "driver_moving", "worker_in_path")]
    [string]$Scenario = "near_miss"
)
$root = Split-Path $PSScriptRoot
Set-Location $root
# A worktree has no .env, .venv or data of its own: use the main folder's.
$main = Split-Path (git rev-parse --path-format=absolute --git-common-dir)
$python = Join-Path $main ".venv\Scripts\python.exe"
$envFile = Join-Path $main ".env"
$env:PYTHONPATH = $root
$env:HOST_DATA_DIR = (Join-Path $main "data") -replace "\\", "/"
$compose = @("compose", "--env-file", $envFile, "--profile", "app")

function Invoke-Step([string]$Name, [scriptblock]$Command) {
    Write-Host "`n== $Name" -ForegroundColor Cyan
    & $Command
    if ($LASTEXITCODE -ne 0) {
        Write-Host "FAILED: $Name" -ForegroundColor Red
        exit 1
    }
}

$scenarios = $MyInvocation.MyCommand.Parameters["Scenario"].Attributes.ValidValues

function Show-Scenario([string]$Scene) {
    $camera = "Sim_" + (($Scene -split "_" | ForEach-Object {
                $_.Substring(0, 1).ToUpper() + $_.Substring(1) }) -join "")
    Invoke-Step "Write scenario $Scene" { & $python scripts\make_scenario.py --scenario $Scene }
    Invoke-Step "Play $Scene as $camera`: watch http://localhost:8088" {
        & $python -m api.replay --tracks "outputs\track\$camera\tracks.csv" --forecast
    }
}

switch ($Action) {
    "up" {
        $env:DATA_DIR = $env:HOST_DATA_DIR
        Invoke-Step "Record the scenarios for the Play button" { & $python scripts\make_scenario.py --record }
        Invoke-Step "Start the stack" { docker @compose up -d --build --wait }
        Write-Host "`nDashboard  http://localhost:8088"
        Write-Host "Grafana    http://localhost:3001"
        Write-Host "API docs   http://localhost:8000/docs"
    }
    "sim" { Show-Scenario $Scenario }
    "simall" {
        foreach ($name in $scenarios) { Show-Scenario $name; Start-Sleep 3 }
    }
    "check" {
        Invoke-Step "Check all scenarios" { & $python scripts\make_scenario.py --check }
    }
    "camera" {
        $env:DATA_DIR = $env:HOST_DATA_DIR
        Invoke-Step "Replay Camera_0025 (20 s): watch http://localhost:8088" {
            & $python -m api.replay --forecast
        }
    }
    "staged" {
        $env:DATA_DIR = $env:HOST_DATA_DIR
        Invoke-Step "Make the video" { & $python scripts\make_staged_video.py }
        Invoke-Step "Detect and track in it, like in any camera video" {
            & $python -m vision.track.run --source processed/staged/Staged_NearMiss.mp4 --no-video
        }
        Write-Host "Now run: demo.ps1 up"
    }
    "test" {
        Push-Location web
        if (-not (Test-Path node_modules)) { Invoke-Step "Install web packages" { npm ci } }
        Pop-Location
        # Independent parts, so they run at the same time.
        $data = @("smartspaces", "relabel", "detect_dataset", "detect_train") |
            ForEach-Object { "tests/test_$_.py" }
        $ignore = $data | ForEach-Object { "--ignore=$_" }
        $parts = @(
            @{ Name = "Code style"; Exe = $python; Args = @("-m", "ruff", "check", ".") },
            @{ Name = "Python tests: dataset and training"; Exe = $python
                Args = @("-m", "pytest", "-p", "no:cacheprovider") + $data },
            @{ Name = "Python tests: everything else"; Exe = $python
                Args = @("-m", "pytest", "-p", "no:cacheprovider") + $ignore },
            @{ Name = "Dashboard tests"; Exe = "npm.cmd"; Args = @("--prefix", "web", "test") }
        )
        Write-Host "Running $($parts.Count) groups at the same time..."
        $jobs = foreach ($part in $parts) {
            Start-Job -Name $part.Name -ArgumentList $root, $part.Exe, $part.Args -ScriptBlock {
                param($dir, $exe, $arguments)
                Set-Location $dir
                & $exe @arguments
                "exit=$LASTEXITCODE"
            }
        }
        $failed = 0
        foreach ($job in $jobs) {
            $lines = @($job | Wait-Job | Receive-Job -ErrorAction SilentlyContinue)
            $ok = $lines.Count -gt 0 -and $lines[-1] -eq "exit=0"
            Write-Host "`n== $($job.Name)" -ForegroundColor Cyan
            if (-not $ok) { $lines | Out-Host; $failed++ }
            else { $lines | Where-Object { $_ -match "passed" } | Out-Host }
            Write-Host $(if ($ok) { "PASSED" } else { "FAILED" })
        }
        $jobs | Remove-Job
        if ($failed) { Write-Host "`n$failed GROUP(S) FAILED" -ForegroundColor Red; exit 1 }
        Write-Host "`nALL TESTS PASSED" -ForegroundColor Green
    }
    "telegram" {
        # Telegram gives each message to one listener only. "up" starts the notifier again.
        Invoke-Step "Pause the notifier" { docker @compose stop notifier }
        Invoke-Step "Find your Telegram chat id" { & $python -m notify.setup --env-file $envFile }
    }
    "live" {
        $env:DATA_DIR = $env:HOST_DATA_DIR
        Write-Host "Watch http://localhost:8088, camera 'Live camera'. Ctrl+C stops."
        & $python -m vision.live
    }
    "snapshot" {
        $env:DATA_DIR = $env:HOST_DATA_DIR
        Invoke-Step "One picture with a pixel grid" { & $python -m vision.live --snapshot }
        Invoke-Item outputs\live\snapshot.jpg
    }
    "summary" {
        Invoke-Step "Send the summary" { docker @compose exec -T notifier python -m notify.main --summary }
    }
    "down" { Invoke-Step "Stop the stack" { docker @compose stop } }
}
