$ErrorActionPreference = 'Stop'

Set-Location (Join-Path $PSScriptRoot '..\server')

$root = Resolve-Path '..'
$out = Join-Path $root 'release'

if (Test-Path $out) {
    Remove-Item $out -Recurse -Force
}

New-Item -ItemType Directory $out | Out-Null

Copy-Item 'dist\NeuroFighterServer' `
    (Join-Path $out 'server') -Recurse

Copy-Item '..\godotProject' `
    (Join-Path $out 'godotProject') -Recurse

$cache = Join-Path $out 'godotProject\.godot'

if (Test-Path $cache) {
    Remove-Item $cache -Recurse -Force
}

Copy-Item '..\README.md' $out

Compress-Archive `
    -Path (Join-Path $out '*') `
    -DestinationPath (Join-Path $root 'NeuroFighter-release.zip') `
    -Force
