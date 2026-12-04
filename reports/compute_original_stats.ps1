$valid = @('2','3','4','6','8','12','16')
$csvPath = 'D:\\JOSEP\\PROPOSAL SKIPSI\\reports\\cmdp_final_training_manifest_original.csv'
$csv = Import-Csv $csvPath
$filtered = $csv | Where-Object { $valid -contains $_.distance_feet }
# Subject count
$subjectCount = ($filtered | Select-Object -ExpandProperty subject_id | Sort-Object -Unique).Count
Write-Output "SUBJECTS:$subjectCount"
# Distance counts
foreach ($d in $valid) {
    $cnt = ($filtered | Where-Object { $_.distance_feet -eq $d }).Count
    Write-Output "DIST_$d:$cnt"
}
# Resolution distribution
$group = $filtered | Group-Object -Property { "${($_.image_width)}x${($_.image_height)}" }
foreach ($g in $group) {
    Write-Output "RES_${g.Name}:$($g.Count)"
}
