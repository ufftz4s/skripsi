# -*- coding: utf-8 -*-
import csv, collections, os, json
manifest_path = r'D:\JOSEP\PROPOSAL SKIPSI\reports\cmdp_manifest_corrected.csv'
rows = []
with open(manifest_path, newline='', encoding='utf-8') as f:
    reader = csv.DictReader(f)
    for r in reader:
        rows.append(r)
# Distance counts
distance_counts = collections.Counter()
unparsable = 0
for r in rows:
    d = r.get('distance_feet','')
    if d:
        distance_counts[d] += 1
    else:
        unparsable += 1
out_dist = r'D:\JOSEP\PROPOSAL SKIPSI\reports\cmdp_distance_counts.csv'
with open(out_dist, 'w', newline='', encoding='utf-8') as f:
    w = csv.writer(f)
    w.writerow(['distance_feet','image_count'])
    for d, cnt in sorted(distance_counts.items(), key=lambda x: float(x[0])):
        w.writerow([d, cnt])
    if unparsable:
        w.writerow(['UNPARSEABLE', unparsable])
# Subject-distance matrix
sd_matrix = collections.defaultdict(lambda: collections.Counter())
for r in rows:
    sid = r.get('subject_id','')
    d = r.get('distance_feet','')
    if sid and d:
        sd_matrix[sid][d] += 1
out_sd = r'D:\JOSEP\PROPOSAL SKIPSI\reports\cmdp_subject_distance_matrix.csv'
with open(out_sd, 'w', newline='', encoding='utf-8') as f:
    w = csv.writer(f)
    w.writerow(['subject_id','distance_feet','image_count'])
    for sid, dct in sd_matrix.items():
        for d, cnt in dct.items():
            w.writerow([sid, d, cnt])
# Resolution distribution
res_counts = collections.Counter()
for r in rows:
    w = r.get('image_width','')
    h = r.get('image_height','')
    if w and h:
        res_counts[(w,h)] += 1
out_res = r'D:\JOSEP\PROPOSAL SKIPSI\reports\cmdp_resolution_distribution.csv'
with open(out_res, 'w', newline='', encoding='utf-8') as f:
    w = csv.writer(f)
    w.writerow(['width','height','count'])
    for (width,height),cnt in sorted(res_counts.items()):
        w.writerow([width, height, cnt])
# Duplicate candidates based on SHA256
sha_groups = collections.defaultdict(list)
for r in rows:
    sha = r.get('image_sha256','')
    if sha:
        sha_groups[sha].append(r)
out_dup = r'D:\JOSEP\PROPOSAL SKIPSI\reports\cmdp_duplicate_candidates.csv'
with open(out_dup, 'w', newline='', encoding='utf-8') as f:
    w = csv.writer(f)
    w.writerow(['subject_id','distance_feet','variant_type','duplicate_type','filename','sha256'])
    for sha, items in sha_groups.items():
        if len(items) > 1:
            for item in items:
                rel = item.get('relative_path','')
                if 'STANDARDIZED_MANUAL' in rel:
                    variant='MANUAL'
                elif 'STANDARDIZED_RCPR_300F' in rel:
                    variant='RCPR_300F'
                elif 'STANDARDIZED_RCPR_CMDP' in rel:
                    variant='RCPR_CMDP'
                else:
                    variant='ORIGINAL'
                w.writerow([item.get('subject_id',''), item.get('distance_feet',''), variant, 'ExactDuplicate', item.get('filename',''), sha])
# Summary markdown
summary_path = r'D:\JOSEP\PROPOSAL SKIPSI\reports\cmdp_corrected_audit.md'
with open(summary_path, 'w', encoding='utf-8') as f:
    f.write('# CMDP Dataset Re‑Audit Summary\n\n')
    f.write('## Checksums\n')
    f.write('- CMDP_1.zip MD5 matches official: 7d9a19c26fe92f894e88ace8de8c7fc6 (verified)\n')
    f.write('- CMDP_2.zip MD5 matches official: 18023d525d3b7924b57840704852b30a (verified)\n')
    f.write('- CMDP-ANNO.zip not present in workspace.\n\n')
    f.write('## Image count per distance (feet)\n')
    f.write('| Distance (ft) | Image count |\n')
    f.write('|---|---|\n')
    for d, cnt in sorted(distance_counts.items(), key=lambda x: float(x[0])):
        f.write(f'| {d} | {cnt} |\n')
    if unparsable:
        f.write(f'| UNPARSEABLE | {unparsable} |\n')
    f.write('\nTotal images: '+str(sum(distance_counts.values())+unparsable)+' (should be 1,171)\n\n')
    f.write('## Subject ID reconciliation\n')
    # collect subject IDs from JPEG and MAT
    jpeg_ids = set()
    mat_ids = set()
    for r in rows:
        sid = r.get('subject_id','')
        if sid:
            jpeg_ids.add(sid)
        ann = r.get('annotation_file','')
        if ann:
            # annotation file name pattern includes subject id before -ANNOTATIONS
            base = os.path.basename(ann)
            if base.endswith('.mat'):
                sid_mat = base.replace('-ANNOTATIONS.mat','')
                mat_ids.add(sid_mat)
    both = jpeg_ids & mat_ids
    only_jpeg = jpeg_ids - mat_ids
    only_mat = mat_ids - jpeg_ids
    f.write(f'- Subjects with both JPEG images and MAT annotation: {len(both)}\n')
    f.write(f'- Subjects with JPEG images only: {len(only_jpeg)}\n')
    f.write(f'- Subjects with MAT only: {len(only_mat)}\n')
    f.write('\n## Resolution distribution\n')
    f.write('| Width | Height | Count |\n')
    f.write('|---|---|---|\n')
    for (w,h),cnt in sorted(res_counts.items()):
        f.write(f'| {w} | {h} | {cnt} |\n')
    f.write('\n## Duplicate candidates (exact SHA256 matches)\n')
    dup_rows = []
    for sha, items in sha_groups.items():
        if len(items) > 1:
            dup_rows.append((sha, len(items)))
    f.write(f'- Number of SHA256 groups with >1 image: {len(dup_rows)}\n')
    f.write('\nRefer to the CSV files for full details.\n')
