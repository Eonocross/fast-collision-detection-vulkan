param(
    [string]$Arch = "",
    [Parameter(ValueFromRemainingArguments = $true)]
    [string[]]$BenchmarkArgs
)
$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent (Split-Path -Parent $MyInvocation.MyCommand.Path)
Push-Location $Root
try {
    if (-not (Test-Path ".build\cuda\FastCollisionCUDA.lib")) {
        & .\scripts\build_cuda.ps1 -Arch $Arch
        if ($LASTEXITCODE -ne 0) { throw "CUDA backend build failed" }
    }
    $VcVars = ""
    if (-not (Get-Command cl.exe -ErrorAction SilentlyContinue)) {
        $Candidates = @(
            "C:\Program Files\Microsoft Visual Studio\2022\Enterprise\VC\Auxiliary\Build\vcvars64.bat",
            "C:\Program Files\Microsoft Visual Studio\2022\Professional\VC\Auxiliary\Build\vcvars64.bat",
            "C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat",
            "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat"
        )
        foreach ($Candidate in $Candidates) {
            if (Test-Path -LiteralPath $Candidate) { $VcVars = $Candidate; break }
        }
        if (-not $VcVars) { throw "Run from a Visual Studio developer shell or install VS 2022." }
    }
    $Parts = @()
    if ($VcVars) { $Parts += "call `"$VcVars`" >nul" }
    $CudaPath = $env:CUDA_PATH
    if (-not $CudaPath) {
        $CudaPath = Split-Path -Parent (Split-Path -Parent (Get-Command nvcc.exe).Source)
    }
    New-Item -ItemType Directory -Force .build\rigid-deformable | Out-Null
    $Parts += "cl /std:c++17 /O2 /MD /EHsc /W4 /Iinclude /Icuda/include /Icore/include /Icore/src /I`"$CudaPath\include`" cuda/bench/rigid_deformable.cpp core/src/collision_mesh.cpp .build/cuda/FastCollisionCUDA.lib `"$CudaPath\lib\x64\cudart.lib`" /Fo.build\rigid-deformable\ /Fe.build\cuda\fcd-bench-rigid-deformable.exe"
    cmd.exe /c ($Parts -join " && ")
    if ($LASTEXITCODE -ne 0) { throw "Benchmark build failed" }
    & .\.build\cuda\fcd-bench-rigid-deformable.exe @BenchmarkArgs
    if ($LASTEXITCODE -ne 0) { throw "Benchmark failed (exit $LASTEXITCODE)" }
} finally {
    Pop-Location
}
