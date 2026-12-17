param(
 [Parameter(Mandatory=$true)][ValidatePattern('^[a-zA-Z0-9_-]+$')][string]$Name,
 [ValidateRange(1,500000)][int]$Steps=100000,
 [string]$Config='Case001.in'
)
$ErrorActionPreference='Stop'
$root=Split-Path $PSScriptRoot -Parent
$exe=Join-Path $root '01_CUDA\TF23D.exe'
$inputFile=Join-Path $PSScriptRoot $Config
if (-not (Test-Path -LiteralPath $exe) -or -not (Test-Path -LiteralPath $inputFile)) { throw "Build 01_CUDA first and provide a valid input file." }
$run=Join-Path (Join-Path $root '05_Results') $Name
if(Test-Path -LiteralPath $run){throw "Choose a new result name. Existing result: $run"}
New-Item -ItemType Directory -Path $run | Out-Null
$snapshot=Join-Path $run 'sources'
New-Item -ItemType Directory -Path $snapshot | Out-Null
foreach($file in @('TF23D.exe','kernel.cu','func_set.cuh','slab_step.cuh','CudaRuntime1.vcxproj','build.ps1')){
 Copy-Item -LiteralPath (Join-Path $root "01_CUDA\$file") -Destination $snapshot
}
Copy-Item -LiteralPath $inputFile -Destination (Join-Path $snapshot 'case.in')
Copy-Item -LiteralPath $PSCommandPath -Destination $snapshot
Get-ChildItem -LiteralPath $snapshot -File | Get-FileHash -Algorithm SHA256 | Select-Object @{N='file';E={Split-Path $_.Path -Leaf}},Hash | Export-Csv -LiteralPath (Join-Path $run 'source_hashes.csv') -Encoding utf8 -NoTypeInformation
$actualExe=Join-Path $snapshot 'TF23D.exe'
foreach ($scene in 'plasma','vacuum'){
 $folder=Join-Path $run $scene
 New-Item -ItemType Directory -Path $folder | Out-Null
 Copy-Item -LiteralPath (Join-Path $snapshot 'case.in') -Destination $folder
 $log=Join-Path $folder 'run.log'
 $stamp=[DateTimeOffset]::Now
 $record=[ordered]@{scene=$scene;steps=$Steps;state='running';started=$stamp.ToString('o');gpu=(& nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader -i 0);exe_sha256=(Get-FileHash -LiteralPath $actualExe).Hash;input_sha256=(Get-FileHash -LiteralPath (Join-Path $folder 'case.in')).Hash}
 $status=Join-Path $folder 'status.json'
 $record | ConvertTo-Json | Set-Content -LiteralPath $status -Encoding utf8
 Push-Location -LiteralPath $folder
 try {
   & $actualExe $scene $Steps 2>&1 | Tee-Object -FilePath $log
   $code=$LASTEXITCODE
   $record['exit_code']=$code
   if ($code -ne 0) {throw "$scene failed (exit $code)"}
   $probe=Join-Path $folder 'Rcs\probe_data.txt'
   if ((Get-Item -LiteralPath (Join-Path $folder 'Rcs\checkpoints.f64')).Length -ne [long]$Steps*40*8) {throw 'Incomplete checkpoint'}
   if (([System.IO.File]::ReadLines($probe) | Measure-Object).Count -ne (5+$Steps)) {throw 'Incomplete 41-column trace'}
   $record['probe_sha256']=(Get-FileHash -LiteralPath $probe).Hash
   $record['state']='complete'
 } catch {
   $record['state']='failed'
   $record['error']=$_.Exception.Message
   throw
 } finally {
   Pop-Location
   $record['finished']=[DateTimeOffset]::Now.ToString('o')
   $record['elapsed_s']=([DateTimeOffset]::Now-$stamp).TotalSeconds
   $record | ConvertTo-Json | Set-Content -LiteralPath $status -Encoding utf8
 }
}
