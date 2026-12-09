$ErrorActionPreference = 'Stop'

$root = Split-Path -Parent $PSScriptRoot
$server = Join-Path $root 'server\dist\NeuroFighterServer'
$game = Join-Path $root 'godotProject\neuro-fighter\build'
$readme = Join-Path $root 'README.md'
$release = Join-Path $root 'release'
$archive = Join-Path $root 'NeuroFighter-release.zip'
$token = [Guid]::NewGuid().ToString('N')
$staging = Join-Path $root ('.release-' + $token)
$tempZip = Join-Path $root ('.release-' + $token + '.zip')

try {
    if (-not (Test-Path -LiteralPath (Join-Path $server 'NeuroFighterServer.exe') -PathType Leaf)) {
        throw 'Server EXE not found. Run build.bat first.'
    }
    if (-not (Test-Path -LiteralPath (Join-Path $server 'models\model.pt') -PathType Leaf)) {
        throw 'Bundled model not found. Train and rebuild the server first.'
    }
    if (-not (Test-Path -LiteralPath $game -PathType Container)) {
        throw "Godot build not found: $game"
    }
    if (-not (Get-ChildItem -LiteralPath $game -Filter '*.exe' -File -Force)) {
        throw "No game EXE in: $game"
    }
    if (-not (Test-Path -LiteralPath $readme -PathType Leaf)) {
        throw 'README.md not found in project root.'
    }

    New-Item -ItemType Directory -Path $staging | Out-Null
    $serverOut = Join-Path $staging 'server'
    $gameOut = Join-Path $staging 'godotProject'
    New-Item -ItemType Directory -Path $serverOut, $gameOut | Out-Null

    Get-ChildItem -LiteralPath $server -Force | ForEach-Object {
        Copy-Item -LiteralPath $_.FullName -Destination $serverOut -Recurse -Force
    }
    Get-ChildItem -LiteralPath $game -Force | ForEach-Object {
        Copy-Item -LiteralPath $_.FullName -Destination $gameOut -Recurse -Force
    }
    Copy-Item -LiteralPath $readme -Destination $staging

    Add-Type -AssemblyName System.IO.Compression.FileSystem
    [System.IO.Compression.ZipFile]::CreateFromDirectory($staging, $tempZip)

    if (Test-Path -LiteralPath $release) {
        Remove-Item -LiteralPath $release -Recurse -Force
    }
    Move-Item -LiteralPath $staging -Destination $release
    Move-Item -LiteralPath $tempZip -Destination $archive -Force

    Write-Host "Release: $release"
    Write-Host "Archive: $archive"
} catch {
    Write-Host $_.Exception.Message -ForegroundColor Red
    exit 1
} finally {
    if (Test-Path -LiteralPath $staging) {
        Remove-Item -LiteralPath $staging -Recurse -Force
    }
    if (Test-Path -LiteralPath $tempZip) {
        Remove-Item -LiteralPath $tempZip -Force
    }
}
