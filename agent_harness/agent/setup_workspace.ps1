# Build (or refresh) the Codex agent workspace on Windows.
# The workspace sits outside this repository on purpose: the agent sees only the client SDK, its README,
# the rules and the task texts, never the demo's hand-written planners.
param(
    [string]$Workspace = "C:/Users/49459/Documents/Codex/projects/chem-llm-agent-workspace",
    [string]$Repo = (Resolve-Path "$PSScriptRoot/../..").Path
)
$ErrorActionPreference = "Stop"

New-Item -ItemType Directory -Force -Path $Workspace, "$Workspace/agent_harness", "$Workspace/tasks", "$Workspace/scripts", "$Workspace/runs" | Out-Null

Copy-Item "$Repo/agent_harness/sdk.py", "$Repo/agent_harness/frames.py", "$Repo/agent_harness/README.md" "$Workspace/agent_harness/" -Force
Set-Content -Path "$Workspace/agent_harness/__init__.py" -Value "" -Encoding ascii
Copy-Item "$PSScriptRoot/AGENTS.md" "$Workspace/AGENTS.md" -Force
Copy-Item "$PSScriptRoot/tasks/*.md" "$Workspace/tasks/" -Force
if (-not (Test-Path "$Workspace/notes.md")) { Set-Content -Path "$Workspace/notes.md" -Value "# 笔记`n" -Encoding utf8 }

# Codex works more predictably inside a git repository; keep the workspace history local.
if (-not (Test-Path "$Workspace/.git")) {
    git -C $Workspace init -q
    Set-Content -Path "$Workspace/.gitignore" -Value "runs/`n.venv/`n__pycache__/" -Encoding ascii
}

if (-not (Test-Path "$Workspace/.venv/Scripts/python.exe")) {
    C:/Python310/python.exe -m venv "$Workspace/.venv"
}
# Some host tools leave CURL_CA_BUNDLE / REQUESTS_CA_BUNDLE pointing at a CA file that no longer exists,
# which breaks pip. Ignore a missing bundle for this process only.
foreach ($v in "CURL_CA_BUNDLE", "REQUESTS_CA_BUNDLE") {
    $p = [Environment]::GetEnvironmentVariable($v)
    if ($p -and -not (Test-Path $p)) { Remove-Item "env:$v" }
}
$index = @("-i", "https://pypi.tuna.tsinghua.edu.cn/simple")
& "$Workspace/.venv/Scripts/python.exe" -m pip install -q @index --upgrade pip
& "$Workspace/.venv/Scripts/python.exe" -m pip install -q @index numpy opencv-python-headless pillow scipy
& "$Workspace/.venv/Scripts/python.exe" -c "import numpy, cv2, PIL, scipy; import sys; sys.path.insert(0, r'$Workspace'); from agent_harness import sdk; print('workspace ready', numpy.__version__, cv2.__version__)"
