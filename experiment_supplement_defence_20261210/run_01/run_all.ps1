param(
    [string]$Python = 'python',
    [switch]$IncludeLegacyDraftVerify
)
$ErrorActionPreference = 'Stop'
$env:PYTHONUTF8 = '1'
$env:PYTHONDONTWRITEBYTECODE = '1'
Set-Location -LiteralPath $PSScriptRoot
function Invoke-DefenceExperiment([string]$ScriptPath) {
    Write-Output ("Running " + $ScriptPath)
    & $Python -u $ScriptPath
    if ($LASTEXITCODE -ne 0) { throw ("Experiment failed in " + $ScriptPath) }
}
$scripts = @(
    'P0-2_same_leaf/run.py','P0-2_same_leaf/pairwise.py','P0-3_refit/run.py','P0-4_boundary/run.py',
    'P1-2_source_AUC/run.py','P1-2_source_AUC/validate_random.py','P1-3_batch_risk/run.py',
    '00_protocol/metadata.py','00_protocol/geography.py',
    'P1-1_missed_alarms/equal_energy.py','P1-1_missed_alarms/run.py','P1-1_missed_alarms/postlabel.py','P1-1_missed_alarms/cluster_check.py',
    '00_protocol/report.py'
)
# Historical 00_protocol/verify.py targets the pre-backfill 2026-12-10 Word draft (6 placeholders); opt-in only.
if ($IncludeLegacyDraftVerify) { $scripts += '00_protocol/verify.py' }
foreach ($ScriptPath in $scripts) { Invoke-DefenceExperiment $ScriptPath }
