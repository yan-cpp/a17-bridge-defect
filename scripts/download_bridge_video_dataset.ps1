param(
    [ValidateSet("Metadata", "Images", "Results", "Videos")]
    [string]$Kind = "Metadata",
    [string]$OutputDir = "data\raw\kansas_bridge_defect"
)

$ErrorActionPreference = "Stop"
$recordId = "19268973"
$apiUrl = "https://zenodo.org/api/records/$recordId"

$record = Invoke-RestMethod -Uri $apiUrl -TimeoutSec 60
$fileMap = @{
    Images = "01_curated_dataset_images_annotations.zip"
    Results = "02_curated_inference_results_images.zip"
    Videos = "03_curated_dataset_bridge_videos.zip"
}

Write-Host "Dataset: $($record.metadata.title)"
Write-Host "DOI: $($record.doi)"
Write-Host "License: $($record.metadata.license.id)"
$record.files | Select-Object key, size, checksum | Format-Table -AutoSize

if ($Kind -eq "Metadata") {
    exit 0
}

$targetName = $fileMap[$Kind]
$target = $record.files | Where-Object { $_.key -eq $targetName }
if (-not $target) {
    throw "Expected dataset file was not found: $targetName"
}

New-Item -ItemType Directory -Force -Path $OutputDir | Out-Null
$outputPath = Join-Path $OutputDir $targetName
$partialPath = "$outputPath.part"

if ((Test-Path $outputPath) -and ((Get-Item $outputPath).Length -eq $target.size)) {
    Write-Host "File already exists: $outputPath"
} else {
    Write-Host "Downloading $targetName ($([math]::Round($target.size / 1GB, 2)) GB)"
    Invoke-WebRequest -Uri $target.links.self -OutFile $partialPath
    Move-Item -LiteralPath $partialPath -Destination $outputPath
}

$expected = ($target.checksum -split ":")[-1].ToLowerInvariant()
$actual = (Get-FileHash -Algorithm MD5 -LiteralPath $outputPath).Hash.ToLowerInvariant()
if ($actual -ne $expected) {
    throw "MD5 mismatch for $outputPath. Expected $expected, got $actual."
}

Write-Host "Download verified: $outputPath"
