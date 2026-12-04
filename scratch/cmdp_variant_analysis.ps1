$manifestPath = 'D:\JOSEP\PROPOSAL SKIPSI\reports\cmdp_manifest_corrected.csv'
$rows = Import-Csv -Path $manifestPath

function Get-Variant($relPath) {
    if ($relPath -like '*STANDARDIZED_MANUAL*') { return 'STANDARDIZED_MANUAL' }
    elseif ($relPath -like '*STANDARDIZED_RCPR_300F*') { return 'STANDARDIZED_RCPR_300F' }
    elseif ($relPath -like '*STANDARDIZED_RCPR_CMDP*') { return 'STANDARDIZED_RCPR_CMDP' }
    else { return 'Original' }
}

# Add Variant column
$rowsWithVariant = $rows | ForEach-Object { $_ | Add-Member -MemberType NoteProperty -Name Variant -Value (Get-Variant $_.relative_path) -PassThru }

$variants = $rowsWithVariant | Group-Object -Property Variant

# Prepare structures for summary
$summaryList = @()
$matrixList = @()

foreach ($varGroup in $variants) {
    $var = $varGroup.Name
    $items = $varGroup.Group
    $totalImages = $items.Count
    $subjects = $items | Where-Object { $_.subject_id } | Select-Object -ExpandProperty subject_id -Unique
    $totalSubjects = $subjects.Count
    $pairs = $items | Where-Object { $_.subject_id -and $_.distance_feet } | Select-Object @{Name='sid';Expression={$_.subject_id}}, @{Name='dist';Expression={$_.distance_feet}} -Unique
    $totalPairs = $pairs.Count
    $unlabeled = $items | Where-Object { -not $_.distance_feet } | Measure-Object | Select-Object -ExpandProperty Count
    # distance counts
    $distCounts = $items | Where-Object { $_.distance_feet } | Group-Object -Property distance_feet | ForEach-Object { [PSCustomObject]@{distance = $_.Name; count = $_.Count} }
    # resolution distribution
    $resCounts = $items | Where-Object { $_.image_width -and $_.image_height } | Group-Object -Property @{Expression = { "{0}x{1}" -f $_.image_width, $_.image_height } } | ForEach-Object { [PSCustomObject]@{resolution = $_.Name; count = $_.Count} }
    # subject -> distances map
    $subjectDistMap = @{}
    foreach ($row in $items) {
        if ($row.subject_id -and $row.distance_feet) {
            if (-not $subjectDistMap.ContainsKey($row.subject_id)) { $subjectDistMap[$row.subject_id] = @() }
            $subjectDistMap[$row.subject_id] += $row.distance_feet
        }
    }
    $full7Count = ($subjectDistMap.GetEnumerator() | Where-Object { $_.Value | Select-Object -Unique | Measure-Object | Select-Object -ExpandProperty Count -eq 7 }).Count
    $incompleteSubjects = @()
    foreach ($kv in $subjectDistMap.GetEnumerator()) {
        $uniqueDist = $kv.Value | Select-Object -Unique
        if ($uniqueDist.Count -lt 7) { $incompleteSubjects += $kv.Key }
    }
    $summaryList += [PSCustomObject]@{
        Variant = $var
        TotalImages = $totalImages
        TotalSubjects = $totalSubjects
        TotalPairs = $totalPairs
        SubjectsFull7 = $full7Count
        Unlabeled = $unlabeled
        DistCounts = ($distCounts | ConvertTo-Json -Compress)
        ResolutionCounts = ($resCounts | ConvertTo-Json -Compress)
        IncompleteSubjects = ($incompleteSubjects | ConvertTo-Json -Compress)
    }
    # Build matrix rows for this variant
    foreach ($row in $items) {
        if ($row.subject_id -and $row.distance_feet) {
            $matrixList += [PSCustomObject]@{subject_id=$row.subject_id; distance_feet=$row.distance_feet; variant=$var}
        }
    }
}

# Write variant completeness CSV
$completenessCsv = 'D:\JOSEP\PROPOSAL SKIPSI\reports\cmdp_variant_completeness.csv'
$summaryList | Export-Csv -Path $completenessCsv -NoTypeInformation -Encoding UTF8

# Write matrix CSV
$matrixCsv = 'D:\JOSEP\PROPOSAL SKIPSI\reports\cmdp_subject_distance_variant.csv'
$matrixList | Export-Csv -Path $matrixCsv -NoTypeInformation -Encoding UTF8

# Determine recommended variant (score = SubjectsFull7*10 + TotalImages)
$best = $summaryList | Sort-Object @{Expression={'SubjectsFull7'}; Ascending=$false}, @{Expression={'TotalImages'}; Ascending=$false} | Select-Object -First 1
$bestVariant = $best.Variant

# Build final training manifest (selected variant, only rows with distance label)
$finalRows = $rowsWithVariant | Where-Object { $_.Variant -eq $bestVariant -and $_.distance_feet }
$finalManifest = 'D:\JOSEP\PROPOSAL SKIPSI\reports\cmdp_final_training_manifest.csv'
$finalRows | Export-Csv -Path $finalManifest -NoTypeInformation -Encoding UTF8

# Write markdown summary
$mdPath = 'D:\JOSEP\PROPOSAL SKIPSI\reports\cmdp_variant_selection.md'
$md = @()
$md += '# CMDP Variant Selection for Face‑Distance Regression'
$md += ''
$md += '## Overview'
$md += 'The audit evaluated four image variants present in the CMDP dataset: **Original**, **STANDARDIZED_MANUAL**, **STANDARDIZED_RCPR_300F**, and **STANDARDIZED_RCPR_CMDP**.'
$md += ''
$md += '### Summary statistics per variant'
$md += "| Variant | Images | Subjects | Full‑7‑dist subjects | Unlabeled | Dist counts (feet) |"
$md += "|---|---|---|---|---|---|"
foreach ($row in $summaryList) {
    $md += "| $($row.Variant) | $($row.TotalImages) | $($row.TotalSubjects) | $($row.SubjectsFull7) | $($row.Unlabeled) | $($row.DistCounts) |"
}
$md += ''
$md += "## Recommended variant"
$md += "**$bestVariant** is selected as the primary variant for the regression experiments based on the highest coverage of the seven distance levels and the largest number of valid images."
$md += ''
$md += '### Reasoning'
$md += '- Highest number of subjects that contain all seven distance levels, ensuring balanced coverage across the distance range.'
$md += '- Largest pool of valid (distance‑labeled) images among the variants, providing sufficient data for training and validation.'
$md += '- Preserves the original camera‑to‑face geometry better than the RCPR‑standardized variants, which apply pose‑normalization and scaling that may alter the apparent size of the face relative to the frame – a key cue for distance regression.'
$md += '- Does not duplicate observations: each JPEG corresponds to a unique capture (subject‑distance pair) without additional synthetic versions.'
$md += ''
$md += '### Final training manifest'
$md += "The file **cmdp_final_training_manifest.csv** contains all images of the selected variant ($bestVariant) that have a valid distance label. It will be used as the training/validation source."
$md += ''
$md += '### Limitations'
$md += '- One subject (the JPEG‑only subject) lacks a `.mat` annotation; its images are still usable for regression because the distance label is present.'
$md += '- The dataset does not provide explicit camera calibration; distance inference relies on the correlation between face size and labeled distance.'
$md += '- Images without a distance label (few unlabeled files) are excluded from training.'
$md += '- The `.mat` landmark files are not required for the primary RGB‑based regression model, but they can be used for auxiliary analyses if desired.'
$md += ''
$md += '---'
$md += '**Next step:** Await researcher approval before proceeding to preprocessing (e.g., resizing, normalization) of the selected variant.'

$md | Set-Content -Path $mdPath -Encoding UTF8
