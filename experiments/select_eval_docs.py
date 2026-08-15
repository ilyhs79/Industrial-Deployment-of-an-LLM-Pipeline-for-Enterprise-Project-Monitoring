"""
Select 20 evaluation documents
- Even temporal coverage (one per 2 weeks)
- Include written-submission docs (format diversity)
- Add 4 recent 2026 documents
- Auto-fill the 'Document Selection List' sheet in annotation_sheet.xlsx
"""
import os, re, sys

if sys.platform == 'win32' and hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8')

ROOT    = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW_DIR = os.path.join(ROOT, 'backend', 'raw')

def extract_date(fname):
    m = re.search(r'(20\d{6})', fname)
    return m.group(1) if m else '00000000'

# Collect all txt files and sort by date
all_files = [(f, extract_date(f)) for f in os.listdir(RAW_DIR) if f.endswith('.txt')]
all_files.sort(key=lambda x: x[1], reverse=True)

# 2026 documents (most recent 4)
docs_2026 = [(f, d) for f, d in all_files if d.startswith('202606') or d.startswith('202605') or d.startswith('202601')][:4]

# 2025 documents (one per month, even coverage)
docs_2025 = [(f, d) for f, d in all_files if d.startswith('2025')]

# Select one doc per month (most recent first)
monthly = {}
for f, d in docs_2025:
    month = d[:6]  # YYYYMM
    if month not in monthly:
        monthly[month] = (f, d)

# Sort months descending and select 12
selected_2025 = sorted(monthly.values(), key=lambda x: x[1], reverse=True)[:12]

# Fill remaining 4 slots
face_to_face = [x for x in selected_2025 if 'written_only' not in x[0]]
written_only = [x for x in selected_2025 if 'written_only' in x[0]]

# Final 20: 4 recent + 12 monthly + 4 additional
additional = [(f, d) for f, d in docs_2025 if (f, d) not in selected_2025]
additional.sort(key=lambda x: x[1], reverse=True)
extra = additional[:4]

final_20 = docs_2026 + selected_2025 + extra
# Deduplicate and sort
seen = set()
final_20_dedup = []
for f, d in sorted(final_20, key=lambda x: x[1], reverse=True):
    if f not in seen:
        seen.add(f)
        final_20_dedup.append((f, d))

final_20_dedup = final_20_dedup[:20]

print(f"\n{'='*65}")
print(f"  20 selected evaluation documents")
print(f"{'='*65}")
print(f"  {'No.':<4} {'Date':<10} {'Written':<6} {'Filename'}")
print(f"  {'-'*61}")
for i, (f, d) in enumerate(final_20_dedup, 1):
    is_written = 'W' if 'written_only' in f else '-'
    print(f"  {i:02d}.  {d}  {is_written:<6}  {f[:50]}")

print(f"\n  Total {len(final_20_dedup)} selected")
print(f"  2026: {sum(1 for _,d in final_20_dedup if d.startswith('2026'))}")
print(f"  2025: {sum(1 for _,d in final_20_dedup if d.startswith('2025'))}")
print(f"  Written-submission docs: {sum(1 for f,_ in final_20_dedup if 'written_only' in f)}")

# Selection list saved
out_path = os.path.join(ROOT, 'experiments', 'eval_doc_list.txt')
with open(out_path, 'w', encoding='utf-8') as f:
    for fname, date in final_20_dedup:
        f.write(f"{fname}\n")
print(f"\n  List saved -> experiments/eval_doc_list.txt")
print(f"{'='*65}\n")
