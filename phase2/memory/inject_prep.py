# rows.jsonl of gen_merged.py DUMP -> sys.txt + rows.txt for inject_test.   usage: inject_prep.py dump_dir
import json, sys
d = sys.argv[1]; R = [json.loads(l) for l in open(d + '/rows.jsonl')]
open(d + '/sys.txt', 'w').write(' '.join(map(str, R[0]['sys_ids'])))
R.sort(key=lambda r: (r['ep'], r['merges']))
open(d + '/rows.txt', 'w').write(''.join(f"{r['ep']} {r['merges']} {len(r['head_ids'])} {' '.join(map(str, r['head_ids']))}\n" for r in R))
json.dump(R, open(d + '/rows_sorted.json', 'w'), ensure_ascii=False); print(len(R), 'rows')
