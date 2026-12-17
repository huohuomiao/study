# Run the full two-dimensional and three-dimensional solver serially on GPU 0.
# Examples (PowerShell 7)
# .\run_suite.ps1 -Name test1 -Steps 100000
# .\run_suite.ps1 -Name test2 -Models 'three,myprofile' -Steps 100000
# .\run_suite.ps1 -Name test1 -Resume
[CmdletBinding()]
param(
 [Parameter(Mandatory=$true)][ValidatePattern('^[A-Za-z0-9][A-Za-z0-9_-]{0,49}$')][string]$Name,
 [ValidateRange(1,500000)][int]$Steps=100000,
 [string]$Models='three,uniform,ten,continuous',
 [switch]$Resume
)
$ErrorActionPreference='Stop'
$root=Split-Path $PSScriptRoot -Parent
$base=Join-Path $root "05_Results\$Name"
$source=Join-Path $base 'sources'
$def=Join-Path $base 'batch.json'
function Get-SlabFileHash([string]$Path) {
    (Get-FileHash -LiteralPath $Path -Algorithm SHA256).Hash
}
function Write-SlabState($Record,[string]$Path) {
    $Record | ConvertTo-Json -Depth 5 | Set-Content -LiteralPath $Path -Encoding utf8
}
if(-not $Resume) {
    if(Test-Path -LiteralPath $base){throw "Name already in use. Pick a new name or resume the existing snapshot."}
    $set=@($Models.Split(',') | ForEach-Object {$_.Trim()})
    if($set.Count -lt 1 -or ($set | Sort-Object -Unique | Measure-Object).Count -ne $set.Count){throw 'Require unique models'}
    foreach($key in $set){
        if($key -notmatch '^[a-zA-Z0-9][a-zA-Z0-9_-]{0,49}$' -or $key -in 'vacuum','sources','analysis','matlab','archive'){throw "Bad model name $key"}
        if(-not (Test-Path -LiteralPath "$root\03_Models\$key.csv" -PathType Leaf)){throw "Missing 03_Models\$key.csv"}
    }
    if(-not (Test-Path -LiteralPath "$root\01_CUDA\SlabFDTD.exe")){throw 'Compile 01_CUDA first'}
    New-Item -ItemType Directory -Path $source | Out-Null
    foreach($item in 'SlabFDTD.exe','kernel.cu','func_set.cuh','profile.hpp','slab_step.cuh','CudaRuntime1.vcxproj','build.ps1'){
        Copy-Item -LiteralPath "$root\01_CUDA\$item" -Destination $source
    }
    foreach($key in $set){Copy-Item -LiteralPath "$root\03_Models\$key.csv" -Destination $source}
    Copy-Item -LiteralPath $PSCommandPath -Destination $source
    $hashes=[ordered]@{}
    Get-ChildItem -LiteralPath $source -File | ForEach-Object { $hashes[$_.Name]=Get-SlabFileHash $_.FullName }
    $cfg=[ordered]@{version='SLAB_V2';name=$Name;steps=$Steps;models=$set;reference='vacuum';vacuum_input=$set[0];started=[DateTimeOffset]::Now.ToString('o');sha256=$hashes}
    Write-SlabState $cfg $def
}
$cfg=Get-Content -LiteralPath $def -Raw -Encoding utf8 | ConvertFrom-Json
if($cfg.name -ne $Name -or $cfg.version -ne 'SLAB_V2'){throw 'Bad snapshot'}
foreach($pair in $cfg.sha256.PSObject.Properties){
    if($pair.Value -ne (Get-SlabFileHash (Join-Path $source $pair.Name))){throw "Snapshot modified: $($pair.Name)"}
}
$exe=Join-Path $source 'SlabFDTD.exe'
$Steps=$cfg.steps
foreach($key in (@('vacuum')+@($cfg.models))){
    $dir=Join-Path $base $key
    $status=Join-Path $dir 'status.json'
    $log=Join-Path $dir 'run.log'
    $scene=if($key -eq 'vacuum'){'vacuum'}else{'plasma'}
    $from=if($scene -eq 'vacuum'){$cfg.vacuum_input}else{$key}
    if(Test-Path -LiteralPath $dir){
        if(-not $Resume){throw "Already exists: $dir"}
        $prev=Get-Content -LiteralPath $status -Raw | ConvertFrom-Json
        if($prev.state -eq 'complete'){
            if($prev.steps -ne $Steps -or $prev.exit_code -ne 0 -or $prev.exe_sha256 -ne $cfg.sha256.'SlabFDTD.exe' -or $prev.input_sha256 -ne $cfg.sha256."$from.csv"){throw 'Prior run mismatch'}
            foreach($pair in $prev.output_sha256.PSObject.Properties){
                if($pair.Value -ne (Get-SlabFileHash "$dir\Rcs\$($pair.Name)")){throw "Output changed $key $($pair.Name)"}
            }
            Write-Output "Verified $key. Skipping."
            continue
        }
        throw "Keep unfinished output and use a new experiment name or archive the failed scene before resuming."
    }
    New-Item -ItemType Directory -Path $dir|Out-Null
    Copy-Item -LiteralPath "$source\$from.csv" -Destination "$dir\model.csv"
    $stamp=[DateTimeOffset]::Now
    $state=[ordered]@{name=$key;scene=$scene;steps=$Steps;state='running';started=$stamp.ToString('o');gpu=(& nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader -i 0);exe_sha256=(Get-SlabFileHash $exe);input_sha256=(Get-SlabFileHash "$dir\model.csv")}
    Write-SlabState $state $status
    Write-Output "$key start $($state.started)"
    Push-Location -LiteralPath $dir
    try{
        & $exe $scene $Steps 2>&1 | Tee-Object -FilePath $log
        $code=$LASTEXITCODE
        $state['exit_code']=$code
        if($code -ne 0){throw "CUDA exit $code, $key"}
        if((Get-Item -LiteralPath "$dir\Rcs\checkpoints.f64").Length -ne ([long]$Steps*320)){throw 'Invalid 40-channel snapshot'}
        if((Get-Item -LiteralPath "$dir\Rcs\aligned_BA.f64").Length -ne ([long]$Steps*16)){throw 'Invalid projected samples'}
        if(([System.IO.File]::ReadLines("$dir\Rcs\probe_data.txt") | Measure-Object).Count -ne 5+$Steps){throw 'Invalid 41-column text file'}
        $outputs=[ordered]@{}
        foreach($file in 'checkpoints.f64','aligned_BA.f64','probe_data.txt','geometry.txt','d2_z.csv','slab_cells.csv','yee_z.csv'){
            $outputs[$file]=Get-SlabFileHash "$dir\Rcs\$file"
        }
        if($state.input_sha256 -ne (Get-SlabFileHash "$dir\model.csv") -or $state.exe_sha256 -ne (Get-SlabFileHash $exe)){throw 'File changed during solve'}
        $state['output_sha256']=$outputs
        $state['state']='complete'
    } catch {
        $state['state']='failed'
        $state['reason']=$_.Exception.Message
        throw
    } finally {
        Pop-Location
        $state['finished']=[DateTimeOffset]::Now.ToString('o')
        $state['elapsed_s']=([DateTimeOffset]::Now-$stamp).TotalSeconds
        Write-SlabState $state $status
    }
    Write-Output "$key done $($state.finished)"
}
Write-Output "Batch $Name complete"
