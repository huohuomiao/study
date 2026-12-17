$ErrorActionPreference='Stop'
$vswhere=Join-Path ${env:ProgramFiles(x86)} 'Microsoft Visual Studio\Installer\vswhere.exe'
$msb=& $vswhere -latest -products '*' -requires Microsoft.Component.MSBuild -find 'MSBuild\**\Bin\MSBuild.exe' | Select-Object -First 1
if(-not $msb){throw 'MSBuild not found'}
$stamp=Get-Date -Format 'yyyyMMdd_HHmmss_fff'
$staging=Join-Path $env:TEMP "zlayer_$stamp"
New-Item -ItemType Directory -Path $staging | Out-Null
$files=@('kernel.cu','func_set.cuh','slab_step.cuh','profile.hpp','CudaRuntime1.vcxproj')
foreach ($name in $files){Copy-Item -LiteralPath (Join-Path $PSScriptRoot $name) -Destination $staging}
$log=Join-Path $PSScriptRoot "build_$stamp.log"
& $msb (Join-Path $staging 'CudaRuntime1.vcxproj') /p:Platform=x64 /p:Configuration=Release /t:Rebuild /nologo /v:minimal 2>&1 | Out-File -LiteralPath $log -Encoding utf8
if($LASTEXITCODE -ne 0){Get-Content -LiteralPath $log -Tail 24;throw "Build failed: $log"}
foreach ($name in $files){if ((Get-FileHash -LiteralPath (Join-Path $PSScriptRoot $name)).Hash -ne (Get-FileHash -LiteralPath (Join-Path $staging $name)).Hash){throw 'Build sources changed'}}
Copy-Item -LiteralPath (Join-Path $staging 'x64\Release\CudaRuntime1.exe') -Destination (Join-Path $PSScriptRoot 'SlabFDTD.exe')
Write-Output "Build OK. Details $log"
