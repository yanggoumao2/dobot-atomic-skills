# Plumbing check: Codex reaches the bench server through the tunnel from inside its sandbox and uses the SDK.
# Nothing moves: the prompt allows only observation, perception and validate_motion.
param(
    [string]$Workspace = "C:/Users/49459/Documents/Codex/projects/chem-llm-agent-workspace",
    [string]$SshHost = "hp-workstation",
    [int]$Port = 18790
)
$ErrorActionPreference = "Stop"
$stamp = Get-Date -Format "yyyyMMdd_HHmmss"
$runDir = "$Workspace/runs/smoke-$stamp"
New-Item -ItemType Directory -Force -Path $runDir | Out-Null
$tunnel = Start-Process -FilePath ssh -ArgumentList @("-N", "-o", "ExitOnForwardFailure=no", "-L", "${Port}:127.0.0.1:${Port}", $SshHost) -PassThru -WindowStyle Hidden
try {
    Start-Sleep -Seconds 3
    # The hp-workstation alias may carry its own RemoteForward (a proxy port) that fails when another session holds it;
    # ExitOnForwardFailure=yes would then kill this tunnel too. Check our own -L forward instead.
    if ($tunnel.HasExited) { throw "ssh tunnel exited" }
    if (-not (Get-NetTCPConnection -LocalPort $Port -State Listen -ErrorAction SilentlyContinue | Where-Object OwningProcess -eq $tunnel.Id)) {
        throw "ssh tunnel is not listening on local port $Port (port busy?)"
    }
    $env:BENCH_URL = "http://127.0.0.1:$Port"
    $env:BENCH_RUN_DIR = $runDir
    $env:PYTHONPATH = $Workspace
    $prompt = @"
这是一次连通性检查，不是正式任务，不要让机械臂运动（只允许 get_info、get_state、get_observation、感知调用、pixel_to_world、solve_ik、validate_motion）。
1. 读 agent_harness/README.md。2. 写 scripts/smoke.py：connect；get_info；get_state 两臂；get_observation('top')；
point_prompt_molmo 找 "the mouth of the glass bottle"；用 pixel_to_world 得到世界坐标；对右臂在该点正上方 250 mm、夹爪朝下的位姿做 solve_ik 和 validate_motion。
3. 用 .\.venv\Scripts\python.exe 运行它，打印每一步结果。4. 用中文简短汇报每一步是否成功、遇到的问题。运行目录：$runDir
"@
    # codex.cmd is a cmd shim that splits quoted multi-line arguments; hand the prompt over as a file instead.
    Set-Content -Path "$runDir/prompt.md" -Value $prompt -Encoding utf8
    $short = "Read the file $runDir/prompt.md (UTF-8) and follow it exactly."
    # Codex writes progress to stderr; under ErrorActionPreference=Stop PowerShell 5.1 would treat that as fatal.
    $ErrorActionPreference = "Continue"
    $null | codex.cmd exec -C $Workspace -s workspace-write -c "sandbox_workspace_write.network_access=true" `
        --json -o "$runDir/codex_last_message.md" $short 2>&1 | Out-File -FilePath "$runDir/codex_events.jsonl" -Encoding utf8
}
finally {
    if (-not $tunnel.HasExited) { Stop-Process -Id $tunnel.Id -Force }
}
Get-Content "$runDir/codex_last_message.md" -Encoding utf8
