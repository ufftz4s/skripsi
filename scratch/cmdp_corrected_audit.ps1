Add-Type -AssemblyName System.IO.Compression.FileSystem
Add-Type -AssemblyName System.Drawing

# Define paths to the two CMDP zip archives
$zipPaths = @{
    'CMDP_1' = 'D:\\JOSEP\\PROPOSAL SKIPSI\\dataset\\CMDP_1.zip'
    'CMDP_2' = 'D:\\JOSEP\\PROPOSAL SKIPSI\\dataset\\CMDP_2.zip'
}

# Prepare collections
$manifest = @()
$subjectDist = @{}
$resolutionDist = @{}
$hashDict = @{}

foreach ($archiveName in $zipPaths.Keys) {
    $zipPath = $zipPaths[$archiveName]
    if (-not (Test-Path $zipPath)) {
        Write-Error "ZIP file not found: $zipPath"
        continue
    }
    $zip = [System.IO.Compression.ZipFile]::OpenRead($zipPath)
    foreach ($entry in $zip.Entries) {
        # Skip directories and system files
        if ($entry.Name -eq '' -or $entry.FullName -match '(?i)__MACOSX|\.DS_Store') {
            continue
        }
        $relativePath = $entry.FullName.TrimStart('/')
        $ext = [System.IO.Path]::GetExtension($entry.Name).ToLower()
        $isImage = $ext -in '.jpg', '.jpeg'
        $isMat = $ext -eq '.mat'

        $subjectId = ''
        $distanceFeet = ''
        $distanceCm = ''
        $width = ''
        $height = ''
        $sha256 = ''
        $annotationFile = ''
        $annotationExists = $false
        $parsingStatus = 'OK'

        if ($isImage) {
            # Try to parse filename pattern: SUBJECTID_DISTANCE.jpg (e.g., JFZC-050419_12.jpg)
            if ($entry.Name -match '^(?<id>[^_]+)_(?<dist>\d+)\.jpe?g$') {
                $subjectId = $matches['id']
                $distanceFeet = $matches['dist']
                $distanceCm = [math]::Round([double]$distanceFeet * 30.48, 2)
            } else {
                $parsingStatus = 'FAILED_PARSE'
            }
            # Get image dimensions
            try {
                $stream = $entry.Open()
                $img = [System.Drawing.Image]::FromStream($stream)
                $width = $img.Width
                $height = $img.Height
                $img.Dispose()
                $stream.Close()
            } catch {
                $parsingStatus = 'FAILED_DIM'
            }
            # Compute SHA256 hash of the image bytes
            try {
                $stream = $entry.Open()
                $sha = [System.Security.Cryptography.SHA256]::Create()
                $hashBytes = $sha.ComputeHash($stream)
                $sha256 = ($hashBytes | ForEach-Object { $_.ToString('x2') }) -join ''
                $stream.Close()
                # Record for duplicate detection
                if (-not $hashDict.ContainsKey($sha256)) { $hashDict[$sha256] = @() }
                $hashDict[$sha256] += "$archiveName|$relativePath"
            } catch {
                $sha256 = ''
            }
        } elseif ($isMat) {
            # Attempt to extract subject id from .mat filename (e.g., JFZC-050419.mat)
            if ($entry.Name -match '^(?<id>[^_]+)\.mat$') {
                $subjectId = $matches['id']
            }
        }

        # Add entry to manifest
        $manifest += [pscustomobject]@{
            filename          = $entry.Name
            archive_source    = $archiveName
            relative_path     = $relativePath
            subject_id        = $subjectId
            distance_feet     = $distanceFeet
            distance_cm       = $distanceCm
            image_width       = $width
            image_height      = $height
            image_sha256      = $sha256
            annotation_file   = $annotationFile
            annotation_exists = $annotationExists
            parsing_status    = $parsingStatus
        }

        # Update subject‑distance matrix if we have a parsable image
        if ($isImage -and $parsingStatus -eq 'OK') {
            if (-not $subjectDist.ContainsKey($subjectId)) { $subjectDist[$subjectId] = @{} }
            if (-not $subjectDist[$subjectId].ContainsKey($distanceFeet)) { $subjectDist[$subjectId][$distanceFeet] = 0 }
            $subjectDist[$subjectId][$distanceFeet]++
        }

        # Update resolution distribution
        if ($isImage -and $width -ne '' -and $height -ne '') {
            $resKey = "${width}x${height}"
            if (-not $resolutionDist.ContainsKey($resKey)) { $resolutionDist[$resKey] = 0 }
            $resolutionDist[$resKey]++
        }
    }
    $zip.Dispose()
}

# Paths for output files
$reportDir = 'D:\\JOSEP\\PROPOSAL SKIPSI\\reports'
$manifestPath = Join-Path $reportDir 'cmdp_manifest_corrected.csv'
$matrixPath   = Join-Path $reportDir 'cmdp_subject_distance_matrix.csv'
$resDistPath  = Join-Path $reportDir 'cmdp_resolution_distribution.csv'
$dupPath      = Join-Path $reportDir 'cmdp_duplicate_candidates.csv'
$mdPath       = Join-Path $reportDir 'cmdp_corrected_audit.md'

# Export manifest CSV
$manifest | Export-Csv -Path $manifestPath -NoTypeInformation -Encoding UTF8

# Build subject‑distance matrix CSV
$distances = @('2','3','4','6','8','12','16')
$matrixLines = @()
$header = 'subject_id,' + ($distances -join ',')
$matrixLines += $header
foreach ($subject in $subjectDist.Keys) {
    $row = $subject
    foreach ($d in $distances) {
        $count = if ($subjectDist[$subject].ContainsKey($d)) { $subjectDist[$subject][$d] } else { 0 }
        $row += ",${count}"
    }
    $matrixLines += $row
}
$matrixLines | Set-Content -Path $matrixPath -Encoding UTF8

# Export resolution distribution CSV
$resLines = @('resolution,count')
foreach ($k in $resolutionDist.Keys) {
    $resLines += "${k},${resolutionDist[$k]}"
}
$resLines | Set-Content -Path $resDistPath -Encoding UTF8

# Export duplicate candidates CSV (only hashes with more than one occurrence)
$dupLines = @('image_sha256,archive_source,relative_path')
foreach ($hash in $hashDict.Keys) {
    if ($hashDict[$hash].Count -gt 1) {
        foreach ($entryInfo in $hashDict[$hash]) {
            $parts = $entryInfo -split '\\|'
            $dupLines += "${hash},${parts[0]},${parts[1]}"
        }
    }
}
$dupLines | Set-Content -Path $dupPath -Encoding UTF8

# Generate concise markdown audit report
$totalImages = ($manifest | Where-Object { $_.image_sha256 -ne '' }).Count
$totalMats   = ($manifest | Where-Object { $_.filename -like '*.mat' }).Count
$uniqueSubjects = $subjectDist.Keys.Count

$md = @()
$md += "# CMDP Corrected Audit Report"
$md += ""
$md += "## Summary"
$md += "- Total JPEG images processed: $totalImages"
$md += "- Total .mat annotation files: $totalMats"
$md += "- Unique subject IDs detected: $uniqueSubjects"
$md += "- Distance categories (feet): $([string]::Join(', ', $distances))"
$md += ""
$md += "## Subject‑Distance Matrix"
$md += $header
$md += $matrixLines[1..$matrixLines.Count]
$md += ""
$md += "## Resolution Distribution"
foreach ($k in $resolutionDist.Keys) { $md += "- $k : $($resolutionDist[$k])" }
$md += ""
$md += "## Duplicate Candidates (SHA‑256)"
if ($dupLines.Count -gt 1) { $md += $dupLines[1..$dupLines.Count] } else { $md += "- None detected" }

Set-Content -Path $mdPath -Value ($md -join "`n") -Encoding UTF8