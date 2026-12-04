import csv, json, collections, pathlib, sys

manifest_path = pathlib.Path(r'D:\JOSEP\PROPOSAL SKIPSI\reports\cmdp_final_training_manifest_original.csv')
if not manifest_path.exists():
    print('Manifest not found', file=sys.stderr)
    sys.exit(1)

with manifest_path.open(newline='') as f:
    reader = csv.DictReader(f)
    rows = list(reader)

# Verify counts
subject_ids = {r['subject_id'] for r in rows}
subject_count = len(subject_ids)

distances = ['2','3','4','6','8','12','16']
# distance counts
dist_counts = {d:0 for d in distances}
for r in rows:
    d = r['distance_feet']
    if d in dist_counts:
        dist_counts[d] += 1

# resolution distribution
res_counts = collections.Counter()
for r in rows:
    res = f"{r['image_width']}x{r['image_height']}"
    res_counts[res] += 1

print('TOTAL_ROWS', len(rows))
print('SUBJECTS', subject_count)
print('DIST_COUNTS', dist_counts)
print('RES_COUNTS', dict(res_counts))

# Save json for later
stats_path = pathlib.Path(r'D:\JOSEP\PROPOSAL SKIPSI\reports\original_stats_computed.json')
with stats_path.open('w') as f:
    json.dump({
        'total_rows': len(rows),
        'subjects': subject_count,
        'dist_counts': dist_counts,
        'res_counts': dict(res_counts)
    }, f, indent=2)
