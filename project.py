import argparse, json, time, random, os, csv, math, hashlib, warnings
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
ROOT=Path(__file__).resolve().parent
Q=np.arange(1,10)/10
BENCH={'exchange_rate':30,'monash_weather':30,'ercot':24,'monash_nn5_weekly':8,'monash_tourism_monthly':24}

def dump(p,x):
 p=Path(p); p.parent.mkdir(parents=True,exist_ok=True); p.write_text(json.dumps(x,indent=2))
def seed(s=42):
 random.seed(s); np.random.seed(s); torch.manual_seed(s)
 if torch.cuda.is_available(): torch.cuda.manual_seed_all(s)
def gp(r,n=256):
 # Random sums/products of PSD kernels, sampled exactly by Cholesky.
 x=np.arange(n)/n; d=x[:,None]-x[None,:]
 def kernel():
  k=r.integers(4); l=r.uniform(.03,.35)
  if k==0: return np.exp(-d*d/(2*l*l))
  if k==1: return np.exp(-abs(d)/l)
  if k==2: return np.exp(-2*np.sin(np.pi*d/r.uniform(.08,.7))**2/l)
  return (x[:,None]-.5)*(x[None,:]-.5)+.1
 K=kernel()
 for _ in range(r.integers(1,4)):
  B=kernel(); K=K+B if r.random()<.5 else K*B
 return (np.linalg.cholesky(K+1e-5*np.eye(n))@r.normal(size=n)).astype('float32')
def clean(x):
 x=np.array(x,dtype='float32',copy=True); x[~np.isfinite(x)]=np.nan
 if x.ndim!=1 or len(x)<124 or np.isnan(x).mean()>.1: return None
 # No future-derived imputation; missing values are excluded by tokenizer.
 return x[-4096:]
def save_series(name,series):
 r=np.random.default_rng(42); ids=r.permutation(len(series)); cut=int(.95*len(ids)); stats={}
 for split,idx in [('train',ids[:cut]),('val',ids[cut:])]:
  p=ROOT/'data'/f'{name}_{split}.npz'; p.parent.mkdir(exist_ok=True)
  arrays=[series[i] for i in idx]; np.savez_compressed(p,*arrays)
  stats[split]={'series':len(arrays),'observations':sum(map(len,arrays)),'observed_tokens':sum(int(np.isfinite(x).sum()) for x in arrays),'MB':p.stat().st_size/1e6}
 return stats
def read_series(name,split):
 with np.load(ROOT/'data'/f'{name}_{split}.npz') as z: return [z[k] for k in z.files]
def data_fingerprint():
 h=hashlib.sha256()
 for p in sorted((ROOT/'data').glob('*.npz')):
  h.update(p.name.encode())
  with p.open('rb') as f:
   for block in iter(lambda:f.read(1024*1024),b''): h.update(block)
 h.update((ROOT/'data/manifest.json').read_bytes())
 return h.hexdigest()
def synthetic_series(r):
 n=int(r.integers(128,1025)); x=gp(r,n)
 # Affine perturbations increase variation in relative level and drift.
 return (x+r.normal(0,1.5)+r.normal(0,.75)*np.linspace(-1,1,n)).astype('float32')
def prepare(a):
 from threadpoolctl import threadpool_limits
 r=np.random.default_rng(42)
 with threadpool_limits(limits=1): syn=[synthetic_series(r) for _ in range(a.synthetic)]
 if a.offline: real=[gp(r,256)+np.linspace(0,2,256) for _ in range(a.real)]
 else:
  from datasets import load_dataset
  ds=load_dataset('autogluon/chronos_datasets','training_corpus_tsmixup_10m',split='train',streaming=True).shuffle(seed=42,buffer_size=1000)
  real=[]
  for row in ds:
   x=clean(row['target'])
   if x is not None: real.append(x)
   if len(real)>=a.real: break
 if len(real)<20 or len(syn)<20 or len(real)!=a.real: raise ValueError('Insufficient series for requested split')
 dump(ROOT/'data/manifest.json',{'offline_proxy':a.offline,'generator':'random GP kernels with affine perturbations; lengths 128-1024','synthetic':save_series('synthetic',syn),'real':save_series('real',real)})
 import matplotlib.pyplot as plt
 fig,axs=plt.subplots(3,2,figsize=(10,6))
 for ax,x in zip(axs.flat,syn): ax.plot(x)
 fig.tight_layout(); fig.savefig(ROOT/'data/synthetic_examples.png'); plt.close(fig)

def tokenizer(context=512):
 from chronos import ChronosConfig
 c=ChronosConfig(tokenizer_class='MeanScaleUniformBins',tokenizer_kwargs={'low_limit':-15.,'high_limit':15.},context_length=context,prediction_length=64,n_tokens=4096,n_special_tokens=2,pad_token_id=0,eos_token_id=1,use_eos_token=True,model_type='causal',num_samples=20,temperature=1.,top_k=50,top_p=1.)
 return c,c.create_tokenizer()
def encode(tok,x,y):
 t,m,s=tok.context_input_transform(torch.tensor(x)[None]); u,n=tok.label_input_transform(torch.tensor(y)[None],s)
 ids=torch.cat([t,u],1)[0]; mask=torch.cat([m,n],1)[0]; labels=ids.clone(); labels[~mask]=-100
 # Predict future tokens and EOS only; scale derived exclusively from context.
 labels[:len(x)]=-100
 return ids,mask,labels
class Windows(Dataset):
 def __init__(self,mode,split,size,context=512):
  self.data={k:read_series(k,split) for k in ['synthetic','real']}; self.mode=mode; self.size=size; self.context=context; self.split=split; self.tok=tokenizer(context)[1]
 def __len__(self): return self.size
 def __getitem__(self,i):
  r=np.random.default_rng(i+(100000000 if self.split=='val' else 42)); k=self.mode if self.mode!='mixed' else ('real' if r.random()<.9 else 'synthetic')
  for attempt in range(100):
   z=self.data[k][r.integers(len(self.data[k]))]; end=int(r.integers(60,len(z)-64+1)); x=z[max(0,end-self.context):end]; y=z[end:end+64]
   if np.isfinite(x).any() and np.isfinite(y).any():
    x=np.pad(x,(self.context-len(x),0),constant_values=np.nan); return encode(self.tok,x,y)
  raise RuntimeError(f'No valid window for {k} index {i}')
def train(a):
 from transformers import GPT2Config,GPT2LMHeadModel,get_linear_schedule_with_warmup
 seed(); device='cuda' if torch.cuda.is_available() else 'cpu'; torch.set_num_threads(2)
 if not 1<=a.context<=512 or min(a.steps,a.batch,a.val_batches,a.interval)<=0: raise ValueError('Invalid training dimensions')
 if a.stop_after<0 or a.stop_after>a.steps: raise ValueError('Invalid stop-after step')
 if json.loads((ROOT/'data/manifest.json').read_text())['offline_proxy'] and not a.tiny: raise RuntimeError('Replace proxy data with actual TSMixup before full training')
 c,_=tokenizer(a.context); cfg=GPT2Config(vocab_size=4096,n_positions=1024,n_embd=64 if a.tiny else 384,n_layer=2 if a.tiny else 8,n_head=4 if a.tiny else 6,pad_token_id=0,eos_token_id=1,bos_token_id=1,tie_word_embeddings=False); cfg.chronos_config=vars(c)
 model=GPT2LMHeadModel(cfg).to(device); opt=torch.optim.AdamW(model.parameters(),lr=a.lr,weight_decay=.01,fused=device=='cuda'); warm=max(1,int(.02*a.steps)); sched=get_linear_schedule_with_warmup(opt,num_warmup_steps=warm,num_training_steps=a.steps)
 out=ROOT/'runs'/a.name; out.mkdir(parents=True,exist_ok=True); ck=out/'state.pt'; start=0; tokens=0; supervised=0; positions_total=0; elapsed=0.; logs=[]
 settings={'mode':a.mode,'steps':a.steps,'batch':a.batch,'lr':a.lr,'tiny':a.tiny,'context':a.context,'val_batches':a.val_batches,'interval':a.interval,'parameters':sum(p.numel() for p in model.parameters()),'hardware':torch.cuda.get_device_name() if device=='cuda' else 'CPU','data_sha256':data_fingerprint(),'warmup_steps':warm,'schedule':'linear','weight_decay':.01,'precision':'bf16 autocast' if device=='cuda' else 'float32','seed':42,'width':cfg.n_embd,'blocks':cfg.n_layer,'heads':cfg.n_head,'prediction_length':64,'vocabulary':4096}
 if ck.exists():
  if not a.resume: raise RuntimeError('Run exists; use --resume or new name')
  st=torch.load(ck,map_location=device,weights_only=False); assert st['settings']==settings,'Resume settings mismatch'; model.load_state_dict(st['model']); opt.load_state_dict(st['opt']); sched.load_state_dict(st['sched']); start=st['step']; tokens=st['tokens']; supervised=st['supervised']; positions_total=st['positions_total']; elapsed=st['elapsed']; logs=st['logs']; torch.set_rng_state(st['rng'].cpu());
  if device=='cuda': torch.cuda.set_rng_state_all([x.cpu() for x in st['cuda_rng']])
 dump(out/'settings.json',settings); ds=Windows(a.mode,'train',a.steps*a.batch,a.context); val=Windows('mixed','val',a.val_batches*a.batch,a.context); t0=time.monotonic()
 def loss(batch):
  ids,mask,labels=[x.to(device) for x in batch]; positions=(mask.long().cumsum(1)-1).clamp(min=0); return model(input_ids=ids,attention_mask=mask,position_ids=positions,labels=labels,use_cache=False).loss
 def validate():
  model.eval(); total=0.; count=0
  with torch.no_grad():
   for b in DataLoader(val,batch_size=a.batch,generator=torch.Generator().manual_seed(123)):
    n=int((b[2][:,1:]!=-100).sum()); total+=float(loss(b))*n; count+=n
  model.train(); return total/count
 accum=[]
 for step,b in enumerate(DataLoader(ds,batch_size=a.batch,sampler=range(start*a.batch,len(ds)),generator=torch.Generator().manual_seed(456)),start+1):
  opt.zero_grad(set_to_none=True)
  with torch.autocast(device_type=device,dtype=torch.bfloat16,enabled=device=='cuda'):
   l=loss(b)
  if not torch.isfinite(l): raise RuntimeError('Nonfinite loss')
  l.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(),1.); opt.step(); sched.step(); tokens+=int(b[1].sum()); supervised+=int((b[2][:,1:]!=-100).sum()); positions_total+=b[0].numel(); accum.append(l.detach().item())
  if step==1 or step%a.interval==0 or step==a.steps or step==a.stop_after:
   logs.append({'step':step,'train_loss':float(np.mean(accum)),'val_loss':validate(),'tokens':tokens,'supervised_tokens':supervised,'token_positions':positions_total,'seconds':elapsed+time.monotonic()-t0,'lr':sched.get_last_lr()[0]}); accum=[]; dump(out/'loss.json',logs); print(logs[-1],flush=True)
   state=dict(model=model.state_dict(),opt=opt.state_dict(),sched=sched.state_dict(),step=step,tokens=tokens,supervised=supervised,positions_total=positions_total,elapsed=logs[-1]['seconds'],logs=logs,settings=settings,rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state_all() if device=='cuda' else [])
   torch.save(state,out/'state.tmp'); os.replace(out/'state.tmp',ck)
  if a.stop_after and step>=a.stop_after and step<a.steps:
   print(f'Intentional stop at step {step}; resume with identical settings and --resume, without --stop-after.'); return
 model.save_pretrained(out/'model'); plot_loss(out)
def plot_loss(out):
 import matplotlib.pyplot as plt
 rows=json.loads((out/'loss.json').read_text()); fig,ax=plt.subplots();
 for k in ['train_loss','val_loss']: ax.plot([r['step'] for r in rows],[r[k] for r in rows],label=k)
 ax.legend(); ax.set_xlabel('Optimizer step'); ax.set_ylabel('Cross entropy'); fig.savefig(out/'loss.png'); plt.close(fig)

def metrics(hist,y,s,m):
 q=np.quantile(s,Q,axis=0); err=np.abs(y-q[4]); d=np.mean(np.abs(hist[m:]-hist[:-m])) if len(hist)>m else np.nan; u=y[None]-q; pin=2*np.maximum(Q[:,None]*u,(Q[:,None]-1)*u); return (float(err.mean()/d) if d>0 else np.nan,float(pin.mean(axis=0).sum()),float(np.abs(y).sum()),float(((y>=q[0])&(y<=q[-1])).mean()))
def baseline(kind,x,h,m,r,n):
 from statsmodels.tsa.arima.model import ARIMA
 from statsmodels.tsa.holtwinters import ExponentialSmoothing
 x=np.asarray(x[-1024:]); m=m if len(x)>=2*m else 1
 if kind=='naive': point=np.resize(x[-m:],h); res=x[m:]-x[:-m]
 elif kind=='arima':
  fit=ARIMA(x,order=(1,1,1)).fit(); point=np.asarray(fit.forecast(h)); res=np.asarray(fit.resid)[1:]
 else:
  fit=ExponentialSmoothing(x,trend='add',seasonal='add' if m>1 else None,seasonal_periods=m if m>1 else None,initialization_method='estimated').fit(); point=np.asarray(fit.forecast(h)); res=np.asarray(fit.resid)
 res=res[np.isfinite(res)]; res=res-res.mean(); return point+r.choice(res,(n,h),replace=True)
def evaluate(a):
 from datasets import load_dataset
 from chronos import ChronosPipeline
 from gluonts.time_feature import get_seasonality
 import pandas as pd
 import matplotlib.pyplot as plt
 seed(); device='cuda' if torch.cuda.is_available() else 'cpu'; out=ROOT/('results_offline' if a.offline else 'results'); out.mkdir(exist_ok=True); r=np.random.default_rng(42); rows=[]
 dump(out/'evaluation_settings.json',{'offline':a.offline,'limit':a.limit,'samples':a.samples,'seed':42,'horizons':BENCH,'history_preprocessing':'forward-fill; drop leading missing','baseline_context_limit':1024})
 names=['naive','arima','ets','public','mixed','synthetic','real'] if not a.offline else ['naive','arima','ets','mixed']
 completed=[]
 for name in names:
  pipe=None
  if name not in ['naive','arima','ets']:
   if name!='public' and not (ROOT/'runs'/name/'model'/'config.json').is_file():
    print(f'Skipping {name}: trained model not found.'); continue
   path='amazon/chronos-t5-mini' if name=='public' else str(ROOT/'runs'/name/'model'); pipe=ChronosPipeline.from_pretrained(path,device_map=device,torch_dtype=torch.float32 if device=='cpu' else torch.bfloat16)
  for ds,h in BENCH.items():
   cases=[]
   if a.offline: cases=[(gp(np.random.default_rng(100+list(BENCH).index(ds)),256),1,'proxy')]
   else:
    data=load_dataset('autogluon/chronos_datasets',ds,split='train')
    for j,row in enumerate(data):
     ts=pd.DatetimeIndex(row['timestamp']); freq=pd.infer_freq(ts);  
     if freq is None: raise ValueError(f'Cannot infer frequency: {ds}')
     m=get_seasonality(freq)
     for key,v in row.items():
      if key=='timestamp' or not isinstance(v,(list,np.ndarray)): continue
      try: x=np.asarray(v,dtype=float)
      except (TypeError,ValueError): continue
      if x.ndim==1 and len(x)==len(ts) and len(x)>h+max(10,m) and np.isfinite(x[-h:]).all() and np.isfinite(x[:-h]).any(): cases.append((x,m,f'{j}:{key}'))
   if a.limit and len(cases) > a.limit:
    subset_rng = np.random.default_rng(42)
    selected = subset_rng.choice(
        len(cases), size=a.limit, replace=False
    )
    cases = [cases[int(i)] for i in sorted(selected)]
   scores=[]; examples=[]; failures=[]; case_rows=[]; warning_rows=[]
   for x,m,ident in cases:
    hist=x[:-h]; y=x[-h:]; hist=pd.Series(hist).replace([np.inf,-np.inf],np.nan).ffill().dropna().to_numpy();
    if len(hist)<=m: failures.append({'id':ident,'error':'Insufficient history after imputation'}); continue
    try:
     case_seed=int.from_bytes(hashlib.sha256(f'{ds}:{ident}'.encode()).digest()[:4],'little'); r=np.random.default_rng(case_seed); torch.manual_seed(case_seed)
     if pipe: s=pipe.predict(torch.tensor(hist,dtype=torch.float32),prediction_length=h,num_samples=a.samples)[0].cpu().numpy()
     else:
      with warnings.catch_warnings(record=True) as caught:
       warnings.simplefilter('always'); s=baseline(name,hist,h,m,r,a.samples)
      warning_rows.extend({'id':ident,'category':w.category.__name__,'message':str(w.message)} for w in caught)
     if s.shape!=(a.samples,h) or not np.isfinite(s).all(): raise ValueError('Invalid forecast samples')
     score=metrics(hist,y,s,m); scores.append(score); case_rows.append(dict(id=ident,MASE=score[0],pinball=score[1],absolute_target=score[2],coverage80=score[3])); examples.append((score[0],hist[-100:],y,s,ident));
    except Exception as e: failures.append({'id':ident,'error':str(e)}); print(name,ds,ident,e,flush=True)
   if not scores: raise RuntimeError(f'No forecasts: {name} {ds}')
   z=np.asarray(scores); row={'model':name,'dataset':ds,'MASE':float(np.nanmean(z[:,0])),'WQL':float(z[:,1].sum()/z[:,2].sum()),'coverage80':float(z[:,3].mean()),'evaluated':len(scores),'undefined_MASE':int(np.isnan(z[:,0]).sum()),'failed':len(failures),'total':len(cases),'warnings':len(warning_rows)}; rows.append(row); print(row,flush=True); dump(out/f'{name}_{ds}_failures.json',failures); dump(out/f'{name}_{ds}_warnings.json',warning_rows); pd.DataFrame(case_rows).to_csv(out/f'{name}_{ds}_cases.csv',index=False)
   for label,ex in [('best',min(examples,key=lambda e:np.nan_to_num(e[0],nan=np.inf))),('worst',max(examples,key=lambda e:np.nan_to_num(e[0],nan=-np.inf)))]:
    _,hist,y,s,ident=ex; q=np.quantile(s,[.1,.5,.9],axis=0); fig,ax=plt.subplots(); k=min(100,len(hist)); ax.plot(np.arange(-k,0),hist[-k:],label='history'); ax.plot(y,label='actual'); ax.plot(q[1],label='median'); ax.fill_between(np.arange(h),q[0],q[2],alpha=.25,label='80% interval'); ax.axvline(-.5,color='gray',linestyle='--'); ax.set_xlabel('Time relative to forecast origin'); ax.set_ylabel('Value'); ax.legend(); ax.set_title(f'{name} / {ds} / {ident}'); fig.savefig(out/f'{name}_{ds}_{label}.png'); plt.close(fig)
   pd.DataFrame(rows).to_csv(out/'metrics.csv',index=False)
  completed.append(name)
  del pipe
  if torch.cuda.is_available(): torch.cuda.empty_cache()
 if not a.offline:
  matched=[]
  for ds in BENCH:
   frames={name:pd.read_csv(out/f'{name}_{ds}_cases.csv').set_index('id') for name in completed}
   common=set.intersection(*(set(f.index) for f in frames.values()))
   if not common: raise RuntimeError(f'No common cases for {ds}')
   for name,f in frames.items():
    z=f.loc[sorted(common)]; matched.append(dict(model=name,dataset=ds,MASE=z.MASE.mean(),WQL=z.pinball.sum()/z.absolute_target.sum(),coverage80=z.coverage80.mean(),evaluated=len(z)))
  pd.DataFrame(matched).to_csv(out/'matched_metrics.csv',index=False)
 dump(out/'evaluation_completed.json',{'models':completed,'skipped':sorted(set(names)-set(completed)),'combinations':len(rows)})
def inspect(a):
 c,t=tokenizer(); x=torch.tensor([[10.,20.,30.,20.,10.]]); ids,mask,s=t.context_input_transform(x); print('scale',s.tolist(),'scaled',(x/s[:,None]).tolist(),'tokens',ids.tolist(),'decoded',t.output_transform(ids[:,None],s).tolist())
def main():
 p=argparse.ArgumentParser(); sub=p.add_subparsers(dest='cmd',required=True)
 q=sub.add_parser('prepare'); q.add_argument('--synthetic',type=int,default=10000); q.add_argument('--real',type=int,default=100000); q.add_argument('--offline',action='store_true'); q.set_defaults(fn=prepare)
 q=sub.add_parser('train'); q.add_argument('--name',required=True); q.add_argument('--mode',choices=['mixed','synthetic','real'],default='mixed'); q.add_argument('--steps',type=int,default=50000); q.add_argument('--batch',type=int,default=32); q.add_argument('--lr',type=float,default=.001); q.add_argument('--context',type=int,default=512); q.add_argument('--val-batches',type=int,default=10); q.add_argument('--interval',type=int,default=500); q.add_argument('--tiny',action='store_true'); q.add_argument('--resume',action='store_true'); q.add_argument('--stop-after',type=int,default=0); q.set_defaults(fn=train)
 q=sub.add_parser('evaluate'); q.add_argument('--samples',type=int,default=100); q.add_argument('--limit',type=int,default=0); q.add_argument('--offline',action='store_true'); q.set_defaults(fn=evaluate)
 q=sub.add_parser('inspect'); q.set_defaults(fn=inspect); a=p.parse_args(); a.fn(a)
if __name__=='__main__': main()
