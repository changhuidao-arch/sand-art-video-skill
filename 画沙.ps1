# .\画沙.ps1 -Image 'D:\photos\example.jpg' [-Preview]
# .\画沙.ps1 -Portrait [-Preview] renders the 186-stroke portrait in portrait/.
param([string]$Image, [switch]$Preview, [switch]$Portrait)
$ErrorActionPreference = 'Stop'
if ($Image -and $Portrait) { throw '-Portrait uses its own reference and stroke positions.' }
if (-not $Image -and -not $Portrait) { throw 'Use -Image <path> or -Portrait. Add -Preview for a still preview.' }
if ($Image) { $Image = (Get-Item -LiteralPath $Image).FullName }
Push-Location -LiteralPath $PSScriptRoot
try {
    $python = '.\.venv\Scripts\python.exe'
    if (-not (Test-Path -LiteralPath $python)) { $python = 'python' }
    $scripts = '.\scripts'
    if ($Portrait) {
        $options = @()
        if ($Preview) { $options += '--preview' }
        & $python -X utf8 "$scripts\draw_portrait.py" portrait @options
        if ($LASTEXITCODE) { throw 'Portrait render failed' }
        if ($Preview) { Get-Item -LiteralPath 'portrait\finished.png' }
        else { Get-Item -LiteralPath 'portrait\portrait.mp4' }
        return
    }
    $work = 'sand-' + (Get-Date -Format 'yyyyMMdd-HHmmss-fff')
    New-Item -ItemType Directory -Path $work | Out-Null
    Copy-Item -LiteralPath $Image -Destination "$work\source.img"
    & $python "$scripts\sand_target.py" "$work\source.img" $work --fit 0.98 --cy 0.52
    if ($LASTEXITCODE) { throw 'Image preparation failed' }
    if ($Preview) {
        & $python "$scripts\sand_draw.py" preview $work 58 165 456 582 815 966 1215 1439
        if ($LASTEXITCODE) { throw 'Preview failed' }
        Get-Item -LiteralPath "$work\prev_1439.png"
        return
    }
    & $python "$scripts\sand_draw.py" render $work "$work\seg.mp4"
    if ($LASTEXITCODE) { throw 'Video render failed' }
    & $python "$scripts\sand_audio.py" $work
    if ($LASTEXITCODE) { throw 'Audio synthesis failed' }
    & ffmpeg -hide_banner -loglevel error -y -i "$work\seg.mp4" -i "$work\audio.wav" -c:v copy -c:a aac -b:a 160k -movflags +faststart -shortest "$work\sand.mp4"
    if ($LASTEXITCODE) { throw 'Video mux failed' }
    Get-Item -LiteralPath "$work\sand.mp4"
} finally {
    Pop-Location
}
