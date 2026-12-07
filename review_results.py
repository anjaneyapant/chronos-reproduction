"""Offline review of recorded experiments, not a new forecast run."""
from pathlib import Path
import csv, math
p=Path(__file__).resolve().parent/'artifacts/custom_final/matched_metrics.csv'
with p.open() as f: rows=list(csv.DictReader(f))
base={r['dataset']:r for r in rows if r['model']=='naive'}
for model in dict.fromkeys(r['model'] for r in rows):
    rr=[r for r in rows if r['model']==model]
    vals=[math.exp(sum(math.log(float(r[k])/float(base[r['dataset']][k])) for r in rr)/len(rr)) for k in ['MASE','WQL']]
    print(f'{model:12s} cases={sum(int(r["evaluated"]) for r in rr):3d} relative MASE={vals[0]:.4f} WQL={vals[1]:.4f}')

print("\nOfficial full-dataset metrics (MASE / WQL):")
for name in ("mixed", "synthetic", "real", "public"):
    with (Path(__file__).resolve().parent / "artifacts/official" / f"{name}.csv").open() as f:
        for row in csv.DictReader(f):
            print(f"{name:10s} {row['dataset']:24s} {float(row['MASE']):.4f} / {float(row['WQL']):.5f}")
