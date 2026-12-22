<#
One command per thing to try. Works from the main folder and from a git worktree.

  powershell -ExecutionPolicy Bypass -File scripts\demo.ps1 up       # start everything
  powershell -ExecutionPolicy Bypass -File scripts\demo.ps1 sim      # simulated near-miss
  powershell -ExecutionPolicy Bypass -File scripts\demo.ps1 camera   # real camera clip
  powershell -ExecutionPolicy Bypass -File scripts\demo.ps1 test     # all automated tests
  powershell -ExecutionPolicy Bypass -File scripts\demo.ps1 down     # stop (data is kept)
#>
param(
    [Parameter(Mandatory = $true, Position = 0)]
    [ValidateSet("up", "sim", "camera", "test", "down")]
    [string]$Action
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

switch ($Action) {
    "up" {
        Invoke-Step "Start the stack" { docker @compose up -d --build --wait }
        Write-Host "`nDashboard  http://localhost:8088"
        Write-Host "Grafana    http://localhost:3001"
        Write-Host "API docs   http://localhost:8000/docs"
    }
    "sim" {
        Invoke-Step "Write the simulated near-miss" { & $python scripts\make_scenario.py }
        Invoke-Step "Replay it (16 s): watch http://localhost:8088" {
            & $python -m api.replay --tracks outputs\track\Sim_NearMiss\tracks.csv --forecast
        }
    }
    "camera" {
        $env:DATA_DIR = $env:HOST_DATA_DIR
        Invoke-Step "Replay Camera_0025 (20 s): watch http://localhost:8088" {
            & $python -m api.replay --forecast
        }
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
    "down" { Invoke-Step "Stop the stack" { docker @compose stop } }
}
