$valid = @('2','3','4','6','8','12','16')
$csv = Import-Csv 'D:\\JOSEP\\PROPOSAL SKIPSI\\reports\\cmdp_manifest_corrected.csv'
$filtered = $csv | Where-Object {
    $_.relative_path -notmatch 'STANDARDIZED' -and
    $_.filename -like '*.jpg' -and
    $valid -contains $_.distance_feet -and
    $_.subject_id -ne 'IMG'
}
$filtered | Export-Csv -NoTypeInformation -Path 'D:\\JOSEP\\PROPOSAL SKIPSI\\reports\\cmdp_final_training_manifest_original.csv'
