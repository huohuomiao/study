param([string]$Name='Case001_100k',[switch]$WaitForPair)
$ErrorActionPreference='Stop'
if($Name -notmatch '^[a-zA-Z0-9_-]+$'){ throw 'Invalid name' }
$base=Split-Path (Split-Path $PSScriptRoot -Parent) -Parent
$run=Join-Path $base "05_Results\$Name"
if(-not (Test-Path -LiteralPath $run)){throw 'Missing parent run'}
if($WaitForPair){
    $until=(Get-Date).AddHours(6)
    do {
        $done=$true
        foreach($scene in 'plasma','vacuum'){
            $status=Join-Path $run "$scene\status.json"
            if(-not (Test-Path -LiteralPath $status)){$done=$false;continue}
            try{$obj=Get-Content -LiteralPath $status -Raw | ConvertFrom-Json}catch{$done=$false;continue}
            if ($obj.state -eq 'failed'){throw 'Parent run failed'}
            if ($obj.state -ne 'complete'){$done=$false}
        }
        if(-not $done){Start-Sleep -Seconds 10}
        if((Get-Date) -gt $until){throw 'Timed out waiting for pair'}
    } until ($done)
}
foreach ($scene in 'plasma','vacuum'){
    $stats=Get-Content -LiteralPath (Join-Path $run "$scene\status.json") -Raw | ConvertFrom-Json
    if($stats.state -ne 'complete'){throw 'Parent simulation not complete'}
    $dir=Join-Path $run "coord_check\$scene"
    if (Test-Path -LiteralPath $dir){throw 'Do not overwrite previous coordinate diagnostics'}
    New-Item -ItemType Directory -Path $dir | Out-Null
    Copy-Item -LiteralPath (Join-Path $run "$scene\case.in") -Destination $dir
    Push-Location -LiteralPath $dir
    try {
        & "$PSScriptRoot\D2Check.exe" $scene $stats.steps 2>&1 | Tee-Object -FilePath 'diagnostic.log'
        $code=$LASTEXITCODE
        "exit=$code" | Tee-Object -FilePath 'diagnostic.log' -Append
        if ($code -ne 0){throw "D2 exit $code"}
    } finally {Pop-Location}
}
