# This script reads finished runs. It never starts SlabFDTD.
[CmdletBinding()]
param(
    [ValidatePattern('^[a-zA-Z0-9_-]+$')][string]$Name='Z02_400k',
    [switch]$WaitForSolver
)
$ErrorActionPreference='Stop'
$homeDir=Split-Path $PSScriptRoot -Parent
$folder=Join-Path $homeDir "05_Results\$Name"
$validation=Join-Path $homeDir '06_Validation'
$mat=Join-Path $homeDir '02_MATLAB'
$cfg=Get-Content -LiteralPath (Join-Path $folder 'batch.json') -Raw -Encoding UTF8 | ConvertFrom-Json
if ($cfg.steps -ne 400000 -or $cfg.name -ne $Name){throw 'This analysis requires a 400000 step batch'}
$scenes=@('vacuum')+@($cfg.models)
$stateFile=Join-Path $validation ($Name+'_analysis.json')
$record=[ordered]@{batch=$Name;requested=[DateTimeOffset]::Now.ToString('o');stage='waiting'}
function Write-TimeAnalysisRecord([string]$Stage) {
    $record['stage']=$Stage
    $record['changed']=[DateTimeOffset]::Now.ToString('o')
    $record | ConvertTo-Json | Set-Content -LiteralPath $stateFile -Encoding UTF8
    Write-Output "$Stage  $($record['changed'])"
}
try {
    $active=[DateTimeOffset]::Now
    $prev=-1
    Write-TimeAnalysisRecord 'waiting'
    while ($true) {
        $done=0
        $bytes=0L
        foreach($key in $scenes){
            $status=Join-Path $folder "$key\status.json"
            $probe=Join-Path $folder "$key\Rcs\checkpoints.f64"
            if (Test-Path -LiteralPath $probe) { $bytes+=(Get-Item -LiteralPath $probe).Length }
            if (-not (Test-Path -LiteralPath $status)){continue}
            try { $st=Get-Content -LiteralPath $status -Raw -Encoding UTF8 | ConvertFrom-Json } catch { if($WaitForSolver){continue}else{throw} }
            if ($st.state -eq 'failed'){throw "$key failed. Inspect the solver log."}
            if ($st.state -eq 'complete' -and $st.exit_code -eq 0 -and $st.steps -eq 400000){$done++}
        }
        if ($done -eq $scenes.Count){break}
        if (-not $WaitForSolver){throw "Only $done of $($scenes.Count) scenes finished"}
        if ($prev -ne $bytes){$active=[DateTimeOffset]::Now; $prev=$bytes}
        if (([DateTimeOffset]::Now-$active).TotalMinutes -gt 25){throw 'No progress for 25 minutes. Inspect the solver log.'}
        Start-Sleep -Seconds 30
    }
    Write-TimeAnalysisRecord 'matlab'
    $log=Join-Path $validation ($Name+'_matlab.log')
    Push-Location -LiteralPath $mat
    try {
        $call="ff=dir('*.m');for i=1:numel(ff), a=checkcode(ff(i).name,'-id');fprintf('%s %d\n',ff(i).name,numel(a));end;R=time_windows('$Name');disp(R.legacy);"
        & matlab.exe -wait -nosplash -nodesktop -logfile $log -batch $call
        $record['matlab_exit']=$LASTEXITCODE
        if($LASTEXITCODE -ne 0){throw "MATLAB analysis failed. See $log"}
    } finally { Pop-Location }
    Write-TimeAnalysisRecord 'independent_audit'
    $env:PYTHONDONTWRITEBYTECODE='1'
    $env:OPENBLAS_NUM_THREADS='1'
    $env:MKL_NUM_THREADS='1'
    & python.exe -X utf8 -u (Join-Path $validation 'verify_time.py') $Name 2>&1 |
        Tee-Object -FilePath (Join-Path $validation ($Name+'_audit.log'))
    $record['audit_exit']=$LASTEXITCODE
    if ($LASTEXITCODE -ne 0){throw 'Independent verification failed'}
    Write-TimeAnalysisRecord 'render'
    & python.exe -X utf8 (Join-Path $mat 'make_report.py') $Name
    $record['html_exit']=$LASTEXITCODE
    if($LASTEXITCODE -ne 0){throw 'Report failed'}
    $report=Join-Path $folder 'analysis\report.html'
    $record['report_sha256']=(Get-FileHash -LiteralPath $report -Algorithm SHA256).Hash
    Write-TimeAnalysisRecord 'complete'
} catch {
    $record['reason']=$_.Exception.Message
    Write-TimeAnalysisRecord 'failed'
    throw
}
