# Run one task with Codex CLI (gpt-6-astra) as the policy.
# Prerequisite on the workstation: agent_harness.server running (fake or live) on 127.0.0.1:18790.
# This script opens the ssh tunnel, checks the server answers, runs codex exec, then closes the tunnel.
param(
    [Parameter(Mandatory = $true)][string]$Task,          # e.g. 1_bottle
    [string]$Workspace = "C:/Users/49459/Documents/Codex/projects/chem-llm-agent-workspace",
    [string]$SshHost = "hp-workstation",
    [int]$Port = 18790,
    [string]$Model = "gpt-6-astra",
    [string]$Effort = "high"
)
$ErrorActionPreference = "Stop"
$taskFile = "$Workspace/tasks/$Task.md"
if (-not (Test-Path $taskFile)) { throw "no task file $taskFile" }

$stamp = Get-Date -Format "yyyyMMdd_HHmmss"
$runDir = "$Workspace/runs/$Task-$stamp"
New-Item -ItemType Directory -Force -Path $runDir | Out-Null

$tunnel = Start-Process -FilePath ssh -ArgumentList @("-N", "-o", "ExitOnForwardFailure=yes", "-L", "${Port}:127.0.0.1:${Port}", $SshHost) -PassThru -WindowStyle Hidden
try {
    Start-Sleep -Seconds 3
    if ($tunnel.HasExited) { throw "ssh tunnel exited (port $Port busy or host unreachable)" }
    $env:BENCH_URL = "http://127.0.0.1:$Port"
    $env:BENCH_RUN_DIR = $runDir
    $env:PYTHONPATH = $Workspace
    & "$Workspace/.venv/Scripts/python.exe" -c "from agent_harness import sdk; i = sdk.connect(); print('bench backend:', i.get('backend'))"
    if ($LASTEXITCODE -ne 0) { throw "bench server did not answer through the tunnel" }

    $prompt = @"
读 AGENTS.md、tasks/bench.md 和 tasks/$Task.md，然后完成 tasks/$Task.md 里的任务。
本次运行目录：$runDir （BENCH_RUN_DIR 已设好）。先读 agent_harness/README.md 和 notes.md。
"@
    codex.cmd exec -C $Workspace -m $Model -c "model_reasoning_effort=`"$Effort`"" `
        -s workspace-write -c "sandbox_workspace_write.network_access=true" `
        --json -o "$runDir/codex_last_message.md" $prompt 2>&1 | Tee-Object -FilePath "$runDir/codex_events.jsonl"
}
finally {
    if (-not $tunnel.HasExited) { Stop-Process -Id $tunnel.Id -Force }
}
Write-Host "run folder: $runDir"
