param([string]$Python = 'D:\Anaconda3\envs\remote_sensing\python.exe')
$ErrorActionPreference = 'Stop'
$env:PYTHONUTF8 = '1'
$env:PYTHONDONTWRITEBYTECODE = '1'
Set-Location -LiteralPath $PSScriptRoot
function Invoke-DefenceExperiment([string]$ScriptPath) {
    Write-Output ("Running " + $ScriptPath)
    & $Python -u $ScriptPath
    if ($LASTEXITCODE -ne 0) { throw ("Experiment failed in " + $ScriptPath) }
}
foreach ($ScriptPath in @(
'P0-2_same_leaf/run.py','P0-2_same_leaf/pairwise.py','P0-3_refit/run.py','P0-4_boundary/run.py',
'P1-2_source_AUC/run.py','P1-2_source_AUC/validate_random.py','P1-3_batch_risk/run.py',
'00_protocol/metadata.py','00_protocol/geography.py',
'P1-1_missed_alarms/equal_energy.py','P1-1_missed_alarms/run.py','P1-1_missed_alarms/postlabel.py','P1-1_missed_alarms/cluster_check.py',
'00_protocol/report.py','00_protocol/verify.py'
)) { Invoke-DefenceExperiment $ScriptPath }

