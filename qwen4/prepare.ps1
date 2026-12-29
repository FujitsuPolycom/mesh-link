# Prepare the isolated component experiment from exact local Git objects.
# Run on workstation with the lab's existing rtx5090-host SSH alias and CUDA Python environment.
$ErrorActionPreference='Stop'
Set-Location -LiteralPath $PSScriptRoot
function Invoke-CheckedTool {
    param([string]$Program,[Parameter(ValueFromRemainingArguments=$true)][string[]]$Arguments)
    & $Program @Arguments
    if ($LASTEXITCODE -ne 0) { throw "$Program exited with $LASTEXITCODE" }
}
$workspace=Resolve-Path ../..
$repos=@(
    @('core','hyperflare-inference','f5df933f89d07c4a4a08bd2fb6440d91f3b50627','ignition','pyproject.toml','LICENSE'),
    @('recipes','hyperflare-recipes','05d0c86f44132cd848ff2b641e15766fcbe6e7b0','hyperflare_recipes','pyproject.toml','LICENSE','tests/recipes'),
    @('fi','wt-pr-flashinfer-mxfp8-moe','69ede0835dd76d2f76d35015b938451f5247760e','flashinfer','_flashinfer_device_constants.py','_flashinfer_filelock.py','LICENSE')
)
$cache=New-Item -ItemType Directory -Force -Path cache
$volume=ssh -T -o BatchMode=yes rtx5090-host 'realpath /var/tmp/models; findmnt -T /var/tmp/models -no SOURCE,FSTYPE'
if($volume[0] -ne '/var/tmp/models' -or $volume[1] -notmatch '^/dev/nvme[0-9]+n[0-9]+p[0-9]+ +ext4$'){throw 'Expected local NVMe'}
$peer=if(Test-Path cache/peer.txt){(Get-Content cache/peer.txt).Trim()}else{ssh -T rtx5090-host 'mktemp -d /var/tmp/models/mesh-qwen4.XXXXXXXXXX'}
if($peer -cnotmatch '^/var/tmp/models/mesh-qwen4\.[a-zA-Z0-9]{10}$'){throw 'Unexpected peer directory'}
Set-Content -LiteralPath cache/peer.txt -Value $peer -Encoding ascii
Invoke-CheckedTool ssh rtx5090-host "cd $peer && mkdir -p recipes core fi artifacts frames && test -x /opt/venvs/b12x/bin/python"
foreach($row in $repos){
    $folder,$repository,$sha,$paths=$row
    $path=Join-Path "$workspace/post-split" $repository
    $archive=Join-Path $cache.FullName "$folder-source.tar"
    git -C $path cat-file -e "$sha^{commit}" 2>$null
    if($LASTEXITCODE){throw "Fetch $sha from origin into $path first"}
    git -C $path archive -o $archive $sha -- @paths
    if($LASTEXITCODE){throw "Archive failed for $repository"}
    $expected=(Get-FileHash $archive).Hash.ToLowerInvariant()
    Invoke-CheckedTool scp -q $archive "rtx5090-host:${peer}/"
    Invoke-CheckedTool ssh rtx5090-host "cd $peer && echo '$expected  $folder-source.tar' | sha256sum -c - && tar xf $folder-source.tar -C $folder"
}
# Extract matching headers privately without installing a system package.
Invoke-CheckedTool ssh rtx5090-host "cd $peer && (test -f headers/usr/include/python3.13/Python.h || (apt-get download libpython3.13-dev && dpkg-deb -x libpython3.13-dev*.deb headers))"
Invoke-CheckedTool python -B fetch_boundary.py
Invoke-CheckedTool scp -q cache/layer20.safetensors cache/tensors.json probe.py receive.py measure.py "rtx5090-host:${peer}/"
$prefix="cd $peer && export CPATH=$peer/headers/usr/include/python3.13:$peer/headers/usr/include/x86_64-linux-gnu:$peer/headers/usr/include PYTHONPATH=$peer/recipes:$peer/core:$peer/fi/flashinfer/experimental/b12x/_compat:$peer/fi TRITON_CACHE_DIR=$peer/artifacts/triton CUDA_CACHE_PATH=$peer/artifacts/cuda XDG_CACHE_HOME=$peer/artifacts"
$runName='capture-'+[Guid]::NewGuid().ToString('N')+'.json'
Invoke-CheckedTool ssh rtx5090-host "$prefix && /opt/venvs/b12x/bin/python -Bu probe.py --frames frames --out $runName"
Invoke-CheckedTool scp -q "rtx5090-host:${peer}/$runName" "cache/$runName"
New-Item -ItemType Directory -Force -Path cache/frames | Out-Null
Invoke-CheckedTool scp -q "rtx5090-host:${peer}/frames/*.bf16" cache/frames/
Invoke-CheckedTool cargo +stable-x86_64-pc-windows-msvc build --release --offline --locked
wsl.exe -d Ubuntu -e bash -lc 'export LIBRARY_PATH=/usr/lib/wsl/lib CARGO_TARGET_DIR=target-linux; ~/.cargo/bin/cargo build --release --offline --locked'
if ($LASTEXITCODE -ne 0) { throw 'Linux build failed' }
Invoke-CheckedTool scp -q target-linux/release/mesh-carry "rtx5090-host:${peer}/frames/"
Invoke-CheckedTool ssh rtx5090-host "cd $peer && chmod 700 frames/mesh-carry"
Write-Output "Prepared test frames and replay evidence in cache/$runName"
