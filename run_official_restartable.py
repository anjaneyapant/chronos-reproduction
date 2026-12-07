"""Proposed recovery workflow; not yet GPU-tested. One output per model/dataset."""
import argparse, csv, subprocess, sys, os
from pathlib import Path
import yaml
ROOT = Path(__file__).resolve().parent
p=argparse.ArgumentParser(); p.add_argument('--batch-size',type=int,default=2); p.add_argument('--device',default='cuda'); p.add_argument('--dtype',default='bfloat16'); a=p.parse_args()
out=ROOT/'results_official_parts'; out.mkdir(exist_ok=True)
configs=yaml.safe_load((ROOT/'evaluation.yaml').read_text())
for name in ('mixed','synthetic','real','public'):
    model='amazon/chronos-t5-mini' if name=='public' else str(ROOT/'runs'/name/'model')
    if name!='public' and not (Path(model)/'model.safetensors').exists(): raise FileNotFoundError(model)
    for cfg in configs:
        ds=cfg['name']; stem=f'{name}_{ds}'; final=out/f'{stem}.csv'; tmp=out/f'{stem}.tmp.csv'; config=out/f'{stem}.yaml'
        def valid(path):
            if not path.exists(): return False
            try:
                import math
                with path.open() as f: rows=list(csv.DictReader(f))
                return len(rows)==1 and rows[0]['dataset']==ds and rows[0]['model']==model and all(math.isfinite(float(rows[0][k])) for k in ('MASE','WQL'))
            except (ValueError,KeyError,OSError): return False
        if valid(final): print('Skipping completed',stem,flush=True); continue
        config.write_text(yaml.safe_dump([cfg])); tmp.unlink(missing_ok=True)
        cmd=[sys.executable,'-u',str(ROOT/'run_official_seeded.py'),str(config),str(tmp),'--chronos-model-id',model,'--device',a.device,'--torch-dtype',a.dtype,'--batch-size',str(a.batch_size),'--num-samples','100']
        print('Running',stem,flush=True)
        with (out/f'{stem}.log').open('w') as log:
            proc=subprocess.Popen(cmd,cwd=ROOT,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True)
            for line in proc.stdout: print(line,end='',flush=True); log.write(line); log.flush()
            if proc.wait(): raise SystemExit(f'Failed: {stem}')
        if not valid(tmp): raise RuntimeError(f'Invalid results: {stem}')
        os.replace(tmp,final)
