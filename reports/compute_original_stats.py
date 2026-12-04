import csv, json, collections, pathlib

manifest_path = pathlib.Path(r'D:\JOSEP\PROPOSAL SKIPSI\reports\cmdp_final_training_manifest_original.csv')
with manifest_path.open(newline='') as f:
    reader = csv.DictReader(f)
    rows = list(reader)

# Count subjects
subjects = {row['subject_id'] for row in rows}
subject_count = len(subjects)

# Distance counts
valid_dist = ['2','3','4','6','8','12','16']
dist_counts = {d:0 for d in valid_dist}
for row in rows:
    d=row['distance_feet']
    if d in dist_counts:
        dist_counts[d]+=1

# Resolution distribution
res_counts = collections.Counter()
for row in rows:
    res = f"{row['image_width']}x{row['image_height']}"
    res_counts[res]+=1

print('SUBJECTS', subject_count)
print('DIST_COUNTS', dist_counts)
print('RES_COUNTS', dict(res_counts))

# Write stats to a json file for later use
stats_path = pathlib.Path(r'D:\JOSEP\PROPOSAL SKIPSI\reports\original_stats.json')
with stats_path.open('w') as f:
    json.dump({
        'subjects': subject_count,
        'dist_counts': dist_counts,
        'res_counts': dict(res_counts)
    }, f, indent=2)
