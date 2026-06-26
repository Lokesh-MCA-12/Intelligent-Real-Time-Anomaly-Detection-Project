$src = 'C:\Users\dtham\Downloads\Intelligent Real-Time Anomaly Detection'
$dst = 'C:\Users\dtham\Downloads\Intelligent Real-Time Anomaly Detection.zip'

# Remove existing zip if it exists
if (Test-Path $dst) { Remove-Item $dst -Force }

Add-Type -AssemblyName System.IO.Compression.FileSystem
$zip = [System.IO.Compression.ZipFile]::Open($dst, [System.IO.Compression.ZipArchiveMode]::Create)

Get-ChildItem $src -File -Recurse | Where-Object {
    $_.FullName -notmatch '\\.git\\' -and
    $_.FullName -notmatch '\\__pycache__\\' -and
    $_.Name -ne 'NUL' -and
    $_.Extension -ne '.pyc'
} | ForEach-Object {
    $relPath = [System.IO.Path]::GetRelativePath($src, $_.FullName)
    $entryName = "Intelligent Real-Time Anomaly Detection/$relPath"
    try {
        [System.IO.Compression.ZipFileExtensions]::CreateEntryFromFile($zip, $_.FullName, $entryName, [System.IO.Compression.CompressionLevel]::Optimal) | Out-Null
    } catch {
        Write-Host "Skipping $relPath ..."
    }
}

$zip.Dispose()
Write-Host "Created zip file: $dst"
