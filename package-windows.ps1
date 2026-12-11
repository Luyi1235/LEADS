$ErrorActionPreference = 'Stop'
$PSNativeCommandUseErrorActionPreference = $true
$bundleName = 'LEADS-Windows-x64'
$root = (New-Item -Type Directory -Path $bundleName).FullName
$leads = 'ebddeb64a9d8192db9e8d7c275e1be7458d30946'
$gui = '6a430f56ac3e3b2e4c363bae0117592199808e1d'
$rcaide = '32a9bb151816f8a9dbcd70f6c340fe9fbb8d4469'

function Export-Source($repo, $commit, $destination) {
    $target = (New-Item -ItemType Directory -Path $destination -Force).FullName
    Write-Output "Downloading $repo $commit"
    curl.exe --fail --location --retry 3 --output source.tar.gz "https://codeload.github.com/$repo/tar.gz/$commit"
    Write-Output "Extracting $repo to $destination"
    tar.exe -xf source.tar.gz -C $target --strip-components 1
}
Export-Source 'Luyi1235/LEADS' $leads (Join-Path $root 'LEADS')
Export-Source 'Luyi1235/LEADS' $gui (Join-Path $root 'RCAIDE_GUI')
Export-Source 'leadsgroup/RCAIDE_LEADS' $rcaide (Join-Path $root 'LEADS/upstream/RCAIDE_LEADS')

$pythonRoot = Split-Path (Get-Command python.exe).Source
$runtime = (New-Item -Type Directory -Path (Join-Path $root 'runtime')).FullName
$deps = Join-Path $runtime 'site-packages'
foreach ($leaf in @('python.exe', 'pythonw.exe', 'python3.dll', 'python311.dll', 'vcruntime140.dll', 'vcruntime140_1.dll', 'LICENSE.txt', 'NEWS.txt')) {
    $file = Join-Path $pythonRoot $leaf
    if (Test-Path -LiteralPath $file) { Copy-Item -LiteralPath $file -Destination $runtime }
}
foreach ($leaf in @('DLLs', 'Lib')) {
    Write-Output "Copying Python $leaf from $pythonRoot"
    $PSNativeCommandUseErrorActionPreference = $false
    robocopy (Join-Path $pythonRoot $leaf) (Join-Path $runtime $leaf) /E /XD '__pycache__' 'site-packages' /XF '*.pyc' '*.pyo' '*.cat' /NJH /NJS /NFL /NDL /NP
    if ($LASTEXITCODE -ge 8) { throw "Could not copy Python $leaf" }
    $global:LASTEXITCODE = 0
    $PSNativeCommandUseErrorActionPreference = $true
}
Write-Output "Installing pinned Windows wheels"
python -m pip install --only-binary=:all: --no-deps --no-compile --target $deps -r requirements-portable.txt
@('.', 'DLLs', 'Lib', 'site-packages', '../RCAIDE_GUI', '../LEADS', '../LEADS/upstream/RCAIDE_LEADS') | Set-Content -Encoding ascii (Join-Path $runtime 'python311._pth')
Copy-Item Start-LEADS.cmd, README-START.zh-CN.md, runtime-versions.json -Destination $root

$env:QT_QPA_PLATFORM='offscreen'
$env:OPENBLAS_NUM_THREADS='1'
$env:MPLCONFIGDIR = Join-Path $env:RUNNER_TEMP 'leads-mpl'
& (Join-Path $runtime 'python.exe') -B -c "import sys, main, RCAIDE, cross_layout_morphing; from PyQt6.QtWidgets import QApplication; app = QApplication([]); assert sys.flags.isolated and sys.version_info[:3] == (3, 11, 9)"
$missionSmoke = Join-Path $env:RUNNER_TEMP 'leads-build-0324'
& (Join-Path $runtime 'python.exe') -B -X utf8 (Join-Path $root 'RCAIDE_GUI/scripts/evaluate_hwb_mission.py') --fraction 0.324 --timeout 180 --build-only --output $missionSmoke
$missionSummary = Get-Content (Join-Path $missionSmoke 'mission.json') -Raw | ConvertFrom-Json
if ($missionSummary.status -ne 'BUILT') { throw 'RCAIDE Mission inputs were not built' }
$zip = 'LEADS-Windows-x64-2026-12-11.zip'
python -m zipfile -c $zip $bundleName
$hash = (Get-FileHash -Algorithm SHA256 $zip).Hash.ToLowerInvariant()
"$hash  $zip" | Set-Content -Encoding ascii "$zip.sha256"


