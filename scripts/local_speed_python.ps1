param([Parameter(ValueFromRemainingArguments=$true)][string[]]$PythonArguments)
$ErrorActionPreference='Stop'
$taskRoot=Split-Path -Parent $PSScriptRoot
$runRoot=Join-Path $taskRoot 'outputs/local-speed-20261204'
$env:PYTHONDONTWRITEBYTECODE='1'
$env:PYTHONIOENCODING='utf-8'
$env:PYTHONPATH=(Join-Path $taskRoot 'src')+[IO.Path]::PathSeparator+(Join-Path $taskRoot 'scripts')
$env:YOLO_AUTOINSTALL='false'
foreach($key in @('YOLO_CONFIG_DIR','MPLCONFIGDIR','TORCH_HOME','HF_HOME','XDG_CACHE_HOME','CUDA_CACHE_PATH','TRITON_CACHE_DIR','TORCHINDUCTOR_CACHE_DIR','TORCH_EXTENSIONS_DIR','PIP_CACHE_DIR','TEMP','TMP','TMPDIR')) {
    $value=Join-Path $runRoot ('cache/'+$key)
    New-Item -ItemType Directory -Path $value -Force | Out-Null
    [Environment]::SetEnvironmentVariable($key,$value,'Process')
}
& (Join-Path $runRoot 'environment/Scripts/python.exe') -B @PythonArguments
if($LASTEXITCODE -ne 0){throw "Task Python failed: $LASTEXITCODE"}
