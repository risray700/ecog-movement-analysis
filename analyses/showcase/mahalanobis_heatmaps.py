"""Ordinary per-electrode Mahalanobis maps + conditional GLS gesture tests.

The distance remains descriptive. P-values concern adjusted signal means,
not the biased positive distance estimate or crossnobis. See README.md.
Imports are safe. Run --help; configuration specifies actual data and metadata.
"""
from pathlib import Path
import argparse,json,hashlib,ast,inspect,importlib,sys,re,textwrap
from itertools import combinations
import numpy as np
import pandas as pd
from scipy import stats
from showcase_config import DEFAULT_CONFIG, read_config

DEAD=(107,112,117)
PAIRS=list(combinations(range(6),2))
NAMES=['Bottle','Pen','Ball','Coin','Card','Book']
RHOS=(0.,)

def holm(p):
 p=np.asarray(p,float);good=np.isfinite(p);out=np.full(p.shape,np.nan)
 v=p[good];ix=np.argsort(v);q=np.empty(len(v));q[ix]=np.minimum(1,np.maximum.accumulate(v[ix]*(len(v)-np.arange(len(v)))))
 out[good]=q;return out

def crossnobis_timecourses(data,y,runs,position,meta,selected,rate):
 """Run-level cross-validated multichannel squared Mahalanobis distances.

 Each fold holds out one occurrence of every gesture, estimates shrinkage
 covariance from the other trials, and cross-multiplies held-out and training
 gesture contrasts. Values may be negative; that is expected for an unbiased
 cross-validated distance estimate.
 """
 from sklearn.covariance import ledoit_wolf_shrinkage
 times=np.asarray(selected,float)/rate;run_rows=[]
 for run in np.unique(runs):
  ix=np.flatnonzero(runs==run);order=np.argsort(position[ix]);ix=ix[order]
  by_g=[ix[y[ix]==g] for g in range(6)]
  counts=[len(v) for v in by_g]
  if len(set(counts))!=1 or min(counts)<2:
   raise ValueError(f'Crossnobis needs equal repeat counts (>=2) for all gestures in each run; {run}: {counts}')
  # Randomize fold membership independently within gesture. File order is not
  # treated as continuous trial order or as a shared repeat pairing.
  seed=int(hashlib.sha256(run.encode()).hexdigest()[:8],16)
  rng=np.random.default_rng(seed);by_g=[rng.permutation(v) for v in by_g]
  reps=len(by_g[0]);day=next(m['day'] for m in meta if m['run']==run)
  for fi,frame in enumerate(selected):
   fold_scores=np.zeros((reps,len(PAIRS)))
   for fold in range(reps):
    test_ix=np.array([by_g[g][fold] for g in range(6)])
    train_ix=np.array([v[np.arange(reps)!=fold] for v in by_g]).reshape(-1)
    train=data[train_ix,:,fi];train_y=y[train_ix]
    means=np.stack([train[train_y==g].mean(0) for g in range(6)])
    residual=np.concatenate([train[train_y==g]-means[g] for g in range(6)],axis=0)
    # Exact Ledoit-Wolf inverse using Woodbury: residual rows are far fewer
    # than channels, so invert an n-by-n matrix instead of a 253-by-253 one.
    n,p=residual.shape;alpha=ledoit_wolf_shrinkage(residual,assume_centered=True)
    mu=float(np.sum(residual*residual)/(n*p));lam=max(alpha*mu,np.finfo(float).eps*max(mu,1.))
    scale=(1-alpha)/n;small=np.eye(n)+(scale/lam)*(residual@residual.T)
    held=data[test_ix,:,fi]
    for j,(g,h) in enumerate(PAIRS):
     test_delta=held[g]-held[h];train_delta=means[g]-means[h]
     fold_scores[fold,j]=(test_delta@train_delta)/lam-(scale/(lam*lam))*((test_delta@residual.T)@np.linalg.solve(small,residual@train_delta))
   for j,(g,h) in enumerate(PAIRS):
    run_rows.append(dict(paradigm=None,band=None,run=run,day=day,frame=int(frame),time_s=times[fi],
                         gesture_a=g,gesture_b=h,crossnobis_squared=float(fold_scores[:,j].mean())))
 # Estimate each recording run's linear distance trajectory. Day summaries
 # are descriptive only; independent runs are the inferential unit.
 d=pd.DataFrame(run_rows);slopes=[]
 for (run,day,g,h),q in d.groupby(['run','day','gesture_a','gesture_b']):
  slopes.append(dict(run=run,day=day,gesture_a=g,gesture_b=h,
                     slope_per_second=np.polyfit(q.time_s,q.crossnobis_squared,1)[0]))
 return d,pd.DataFrame(slopes)

def distance_slope_tests(frame_distances,run_slopes):
 day_slopes=(run_slopes.groupby(['paradigm','band','day','gesture_a','gesture_b'],as_index=False)
             .slope_per_second.mean())
 rows=[]
 for (paradigm,band,g,h),q in run_slopes.groupby(['paradigm','band','gesture_a','gesture_b']):
  x=q.slope_per_second.to_numpy()
  tt=stats.ttest_1samp(x,0.) if len(x)>=2 else None
  rows.append(dict(test='within_paradigm_time_slope',paradigm=paradigm,band=band,
                   gesture_a=g,gesture_b=h,estimate=np.mean(x),standard_error=np.std(x,ddof=1)/np.sqrt(len(x)),
                   n_runs=len(x),statistic=float(tt.statistic) if tt else np.nan,
                   degrees_freedom=len(x)-1 if len(x)>=2 else np.nan,
                   p_raw=float(tt.pvalue) if tt else np.nan,
                   paradigm_a=paradigm,paradigm_b=None,comparison_method='one_sample_run_level_t'))
 paradigms=list(run_slopes.paradigm.unique())
 for band in run_slopes.band.unique():
  for g,h in PAIRS:
   for pa,pb in combinations(paradigms,2):
    a=run_slopes[(run_slopes.paradigm==pa)&(run_slopes.band==band)&(run_slopes.gesture_a==g)&(run_slopes.gesture_b==h)].slope_per_second.to_numpy()
    b=run_slopes[(run_slopes.paradigm==pb)&(run_slopes.band==band)&(run_slopes.gesture_a==g)&(run_slopes.gesture_b==h)].slope_per_second.to_numpy()
    tt=stats.ttest_ind(a,b,equal_var=False)
    est=float(np.mean(a)-np.mean(b));se=float(np.sqrt(np.var(a,ddof=1)/len(a)+np.var(b,ddof=1)/len(b)));n=len(a)+len(b)
    va=np.var(a,ddof=1)/len(a);vb=np.var(b,ddof=1)/len(b)
    df=(va+vb)**2/(va**2/(len(a)-1)+vb**2/(len(b)-1));statistic=float(tt.statistic);p=float(tt.pvalue)
    rows.append(dict(test='between_paradigm_time_slope',paradigm=';'.join([pa,pb]),band=band,
                     gesture_a=g,gesture_b=h,estimate=est,standard_error=se,n_runs_a=len(a),n_runs_b=len(b),p_raw=p,
                     statistic=statistic,degrees_freedom=df,
                     paradigm_a=pa,paradigm_b=pb,comparison_method='independent_run_level_welch_t'))
 out=pd.DataFrame(rows)
 if not out.empty:out['p_holm']=holm(out.p_raw)
 return day_slopes,out

def design(y,runs,position,rho):
 n=len(y);X0=np.zeros((n,len(np.unique(runs))))
 for j,run in enumerate(np.unique(runs)):
  ix=np.flatnonzero(runs==run)
  if len(ix)<12:raise ValueError('Each recording run needs at least 12 trials.')
  if set(y[ix])!=set(range(6)):raise ValueError('Every included run must contain all six gestures.')
  X0[ix,j]=1
 X1=np.column_stack([X0,np.eye(6)[y,:5]])
 A=X1;A0=X0
 rank=np.linalg.matrix_rank(A);r0=np.linalg.matrix_rank(A0)
 if rank!=A.shape[1] or rank-r0!=5 or n-rank<6:raise ValueError('Insufficient full-rank design or residual degrees of freedom.')
 return np.eye(n),A,A0

def test_features(Y,y,runs,position,rho):
 W,A,A0=design(y,runs,position,rho);Z=W@Y
 beta=np.linalg.lstsq(A,Z,rcond=None)[0];res=Z-A@beta;ss=np.sum(res**2,axis=0)
 res0=Z-A0@np.linalg.lstsq(A0,Z,rcond=None)[0];ss0=np.sum(res0**2,axis=0)
 df=len(y)-A.shape[1];s2=ss/df;valid=s2>np.finfo(float).eps*np.maximum(np.mean(Z**2,axis=0),1)
 F=np.full(Y.shape[1],np.nan);F[valid]=np.maximum(ss0[valid]-ss[valid],0)/(5*s2[valid]);p=stats.f.sf(F,5,df)
 inv=np.linalg.inv(A.T@A);pp=[];diff=[];se=[]
 for g,h in PAIRS:
  c=np.zeros(A.shape[1]);
  if g<5:c[-5+g]=1
  if h<5:c[-5+h]-=1
  delta=c@beta;stderr=np.sqrt(np.maximum(c@inv@c,0)*s2);tv=np.divide(delta,stderr,out=np.full_like(delta,np.nan),where=valid)
  pp.append(2*stats.t.sf(abs(tv),df));diff.append(delta);se.append(stderr)
 return dict(p=p,F=F,pair_p=np.array(pp),difference=np.array(diff),se=np.array(se),df=df)

def load_legacy_loader(loader_dir, task):
 """Attach source metadata to an existing lab loader when explicitly configured.

 This instruments the loader function in memory; it does not change its feature
 extraction, baseline correction, file order, filtering or on-disk source.
 """
 sys.path.insert(0,str(Path(loader_dir).resolve()))
 module=importlib.import_module('LoadSmoothNeuralFeatures')
 fn=module.load_neural_features;tree=ast.parse(textwrap.dedent(inspect.getsource(fn)))
 captured=[]
 def capture(ctx):
  file=next((ctx[k] for k in ['f','file_path','filepath','mat_file','file'] if isinstance(ctx.get(k),(str,Path)) and str(ctx[k]).lower().endswith('.mat')),None)
  if file is None:raise ValueError('Cannot identify source MAT path inside loader; supported names: f, file_path, filepath, mat_file, file.')
  data=ctx.get('data_dict',{});position=None
  for key in ['TrialNumber','TrialNum','TrialIndex']:
   if key in data:
    v=np.asarray(data[key]).reshape(-1)
    if len(v)==1 and np.isfinite(v[0]):position=int(v[0]);break
  captured.append(dict(source=str(file),native_position=position))
 class Attach(ast.NodeTransformer):
  count=0
  def visit_Expr(self,node):
   call=node.value
   if isinstance(call,ast.Call) and isinstance(call.func,ast.Attribute) and isinstance(call.func.value,ast.Name) and call.func.value.id=='all_features' and call.func.attr=='append':
    self.count+=1
    return [ast.Expr(value=ast.Call(func=ast.Name(id='_heatmap_capture',ctx=ast.Load()),args=[ast.Call(func=ast.Name(id='locals',ctx=ast.Load()),args=[],keywords=[])],keywords=[])),node]
   return self.generic_visit(node)
 attach=Attach();tree=attach.visit(tree)
 if attach.count!=1:raise ValueError('Loader does not match expected all_features.append structure; do not guess trial/run alignment.')
 ast.fix_missing_locations(tree);namespace=dict(fn.__globals__);namespace['_heatmap_capture']=capture
 exec(compile(tree,inspect.getsourcefile(fn) or '<loader>', 'exec'),namespace)
 result=namespace[fn.__name__](base_dir=task['base_dir'],day_dirs=task['day_dirs'])
 features,targets,indices=result[:3]
 if len(features)!=len(captured):raise ValueError('Source metadata and successful loader trials differ in length.')
 return features, targets, indices, captured

def load_with_metadata(cfg, task):
 if cfg.get('loader_dir'):
  features,targets,_,captured=load_legacy_loader(cfg['loader_dir'],task)
 else:
  from LoadSmoothNeuralFeatures import load_neural_features

  features,targets,_,captured=load_neural_features(task['base_dir'],task['day_dirs'],include_sources=True)
 for item in captured:
  file=Path(item['source']);dates=re.findall(r'20[0-9]{6}',str(file))
  item['day']=dates[-1] if dates else 'date_not_in_path'
  item['run']=str(file.parent)
 # Trial number if available, otherwise natural filename order within each source
 # directory. This fallback is documented, not inferred from gesture labels.
 def natural(path):return [int(t) if t.isdigit() else t.lower() for t in re.split(r'(\d+)',Path(path).name)]
 for run in sorted({m['run'] for m in captured}):
  rows=[m for m in captured if m['run']==run]
  use_native=all(m['native_position'] is not None for m in rows)
  ordered=sorted(rows,key=lambda m:natural(m['source']))
  for order,m in enumerate(ordered):m['position']=m['native_position'] if use_native else order;m['position_source']='MAT trial number' if use_native else 'natural filename order (assumed presentation order)'
 if len(set(m['source'] for m in captured))!=len(captured):raise ValueError('Duplicate source files; check overlapping day_dirs.')
 bands=['Delta','Theta','Mu','Beta','LG','HG'];arrays=[];labels=[];meta=[]
 for f,y,m in zip(features,targets,captured):
  if 3 not in f:continue
  z=np.asarray(f[3])
  if z.ndim!=2 or z.shape[0]!=1792:raise ValueError('Expected 1792 feature rows as in the original band slices.')
  arrays.append(np.stack([z[256*(i+1):256*(i+2)] for i in range(6)]));labels.append(y);meta.append(m)
 if not arrays:raise ValueError('No state-3 trials loaded.')
 if len({x.shape for x in arrays})!=1:raise ValueError('State-3 lengths differ: explicitly align frames; no silent truncation.')
 y=np.asarray(labels).astype(int)
 if set(y)==set(range(1,7)):y=y-1
 if set(y)!=set(range(6)):raise ValueError('Expected six gesture labels 0..5 or 1..6.')
 return np.stack(arrays),y,np.array([m['run'] for m in meta]),np.array([m['position'] for m in meta]),bands,meta

def run(config):
 cfg=read_config(config,'mahalanobis_heatmaps');out=Path(cfg['output_dir']);out.mkdir(parents=True,exist_ok=True)
 frames=cfg.get('frames',[0,5,10,15,20]);bands=cfg['selected_bands'];rate=cfg.get('sampling_hz',5)
 grid=np.load(cfg['index_map_path']).astype(float)
 if grid.shape==(11,23):grid=grid.T
 ids=grid[np.isfinite(grid)&(grid>=0)]
 if set(ids.astype(int))!=set(range(256))-set(DEAD) or len(ids)!=253:raise ValueError('Expected exact 253-channel physical map excluding 107,112,117.')
 channels=np.array([i for i in range(256) if i not in DEAD]);omni=[];pairs=[];trends=[];audit=[];cv_distance_rows=[];cv_slope_rows=[]
 for paradigm,original_task in cfg['tasks'].items():
  task=dict(original_task)
  excluded_days=set(map(str,task.get('excluded_days',[])))
  task['day_dirs']=[v for v in task['day_dirs'] if str(v) not in excluded_days]
  X,y,runs,position,names,meta=load_with_metadata(cfg,task)
  keep=np.array([m['day'] not in excluded_days for m in meta]);nexcluded=int((~keep).sum())
  X,y,runs,position=X[keep],y[keep],runs[keep],position[keep];meta=[m for m,k in zip(meta,keep) if k]
  pd.DataFrame(meta).to_csv(out/f'{paradigm}_trial_metadata.csv',index=False)
  prep=cfg['preprocessing_description']
  selected=list(range(X.shape[-1])) if frames is None else list(frames)
  if not selected or len(set(selected))!=len(selected) or any(f<0 or f>=X.shape[-1] for f in selected):raise ValueError('Invalid/duplicate frame selection: no truncation or silent dropping allowed.')
  for band in bands:
   parts=band.split('+')
   if any(b not in names for b in parts):raise ValueError(f'Unknown band {band}; available {names}')
   data=X[:,[names.index(b) for b in parts]].mean(axis=1)[:,channels][:,:,selected]
   if not np.isfinite(data).all():raise ValueError('Nonfinite live-channel data: resolve explicitly before testing.')
   cvdist,cvslope=crossnobis_timecourses(data,y,runs,position,meta,selected,rate)
   for row in cvdist.to_dict('records'):row.update(paradigm=paradigm,band=band);cv_distance_rows.append(row)
   for row in cvslope.to_dict('records'):row.update(paradigm=paradigm,band=band);cv_slope_rows.append(row)
   # One aggregate measurement per trial; frames are not extra independent trials.
   Y=np.concatenate([data.mean(-1,keepdims=True),data],axis=-1).reshape(len(y),-1)
   results=[test_features(Y,y,runs,position,rho) for rho in RHOS]
   # Per-trial linear temporal slope, then the same run-adjusted GLS gesture
   # contrasts. This tests whether the signal's temporal slope differs by
   # gesture; it does not turn the descriptive distance into an inferential test.
   time=np.asarray(selected,dtype=float)/rate
   if len(np.unique(time))>=2:
    slopes=np.stack([np.polyfit(time,data[trial,ci],1)[0] for trial in range(len(y)) for ci in range(len(channels))]).reshape(len(y),len(channels))
    slope_result=[test_features(slopes,y,runs,position,rho) for rho in RHOS]
   else:
    slope_result=None
   primary=results[0];worst=np.max(np.stack([v['p'] for v in results]),axis=0);pw=np.max(np.stack([v['pair_p'] for v in results]),axis=0)
   mu=np.stack([Y[y==g].mean(0) for g in range(6)]);var=np.stack([Y[y==g].var(0,ddof=1) for g in range(6)])
   distances=[]
   for g,h in PAIRS:
    denom=(var[g]+var[h])/2;distances.append(np.divide((mu[g]-mu[h])**2,denom,out=np.full_like(denom,np.nan),where=denom>0))
   distances=np.array(distances);assert np.nanmin(distances)>=0
   labels=['aggregate']+[f'frame_{f}' for f in selected]
   for ci,ch in enumerate(channels):
    for ti,label in enumerate(labels):
     k=ci*len(labels)+ti;key=dict(paradigm=paradigm,band=band,electrode=int(ch),outcome=label,time_s=np.nan if ti==0 else selected[ti-1]/rate)
     omni.append(dict(key,mean_ordinary_squared_distance=np.mean(distances[:,k]),p_raw=primary['p'][k],p_worst_noise=worst[k],F=primary['F'][k],df_residual=primary['df']))
     for j,(g,h) in enumerate(PAIRS):
      row=dict(key,gesture_a=g,gesture_b=h,ordinary_squared_distance=distances[j,k],adjusted_signal_difference=primary['difference'][j,k],standard_error=primary['se'][j,k],p_raw=primary['pair_p'][j,k],p_worst_noise=pw[j,k])
      for ri,rho in enumerate(RHOS):row[f'p_rho_{rho:g}']=results[ri]['pair_p'][j,k]
      pairs.append(row)
   if slope_result is not None:
    sw=slope_result[0];s_worst=np.max(np.stack([v['pair_p'] for v in slope_result]),axis=0)
    for ci,ch in enumerate(channels):
     for j,(g,h) in enumerate(PAIRS):
      row=dict(paradigm=paradigm,band=band,electrode=int(ch),gesture_a=g,gesture_b=h,
               slope_difference_per_second=sw['difference'][j,ci],standard_error=sw['se'][j,ci],
               p_raw=sw['pair_p'][j,ci],p_worst_noise=s_worst[j,ci],df_residual=sw['df'])
      for ri,rho in enumerate(RHOS):row[f'p_rho_{rho:g}']=slope_result[ri]['pair_p'][j,ci]
      trends.append(row)
   print(f'Completed {paradigm} | {band}: crossnobis distances for {len(np.unique(runs))} runs.',flush=True)
  audit.append(dict(paradigm=paradigm,base_dir=task['base_dir'],preprocessing=prep,trials=len(y),runs=len(np.unique(runs)),frames=selected,excluded_issue_day_trials=nexcluded,run_definition='source MAT parent directory',position_sources=sorted({m['position_source'] for m in meta})))
 o=pd.DataFrame(omni);p=pd.DataFrame(pairs)
 # One primary family over ALL loaded paradigms/bands/channels/outcomes.
 o['p_holm']=holm(o.p_raw);o['p_worst_holm']=holm(o.p_worst_noise)
 p['p_holm']=holm(p.p_raw);p['p_worst_holm']=holm(p.p_worst_noise)
 t=pd.DataFrame(trends)
 if not t.empty:
  t['p_holm']=holm(t.p_raw);t['p_worst_holm']=holm(t.p_worst_noise)
  t.to_csv(out/'gesture_temporal_slope_tests.csv',index=False)
 keys=['paradigm','band','electrode','outcome']
 p=p.merge(o[keys+['p_worst_holm']].rename(columns={'p_worst_holm':'parent_p_worst_holm'}),on=keys,validate='many_to_one')
 p['supported']=(p.p_worst_holm<.05)&(p.parent_p_worst_holm<.05)
 o.to_csv(out/'overall_gesture_tests.csv',index=False);p.to_csv(out/'pair_tests_and_distances.csv',index=False)
 matrices=p[p.outcome!='aggregate'].groupby(['paradigm','band','outcome','gesture_a','gesture_b'],as_index=False).ordinary_squared_distance.mean()
 matrices.to_csv(out/'gesture_distance_confusion_matrices_long.csv',index=False)
 cvdist=pd.DataFrame(cv_distance_rows);cvslope=pd.DataFrame(cv_slope_rows)
 cvdist.to_csv(out/'crossnobis_distance_by_run_frame.csv',index=False)
 cvmat=(cvdist.groupby(['paradigm','band','frame','time_s','gesture_a','gesture_b'],as_index=False)
        .crossnobis_squared.mean())
 cvmat.to_csv(out/'crossnobis_confusion_matrices_long.csv',index=False)
 day_slopes,dist_tests=distance_slope_tests(cvdist,cvslope)
 day_slopes.to_csv(out/'crossnobis_day_slopes.csv',index=False)
 dist_tests.to_csv(out/'crossnobis_distance_change_tests.csv',index=False)
 (out/'methods.json').write_text(json.dumps(dict(inputs=audit,sampling_hz=rate,dead_electrodes=list(DEAD),metric='Primary legacy output: ordinary single-electrode squared standardized mean difference. Added distance output: cross-validated multichannel squared Mahalanobis (crossnobis), which can be negative.',test='Legacy OLS tests use independent trial errors and run intercepts; no trial-order drift or AR(1) is assumed. New crossnobis distance-change tests use within-trial frame slopes for each recording run, one-sample run-level t tests, and independent-run Welch comparisons between paradigms. Holm correction is across all new distance-slope tests.',crossnobis='For each run/frame, hold out one occurrence of each gesture, estimate Ledoit-Wolf shrinkage covariance from remaining trials, cross-multiply held-out and training gesture contrasts, and average folds. All 253 live electrodes enter jointly. Fold membership is randomized within gesture with a fixed run-specific seed; file order is not treated as continuous.',distance_inference='Distance slope is linear change per second over selected within-trial frames. Run is the inferential unit; day-level averages are also saved descriptively.',legacy_temporal_change='gesture_temporal_slope_tests.csv tests signal slopes within trials and is retained as a separate signal analysis; it is not a distance test.',assumptions='Trials are treated as independent observations within recording run, and recording runs as independent units for the run-level distance-slope comparisons. No temporal dependency between separate trial files is modeled. Fixed gesture order within the experiment can still confound gesture effects.',rho_grid=RHOS,primary_family=len(o),pair_family=len(p),temporal_slope_family=len(t),distance_slope_family=len(dist_tests),correction='Holm across each saved family. Legacy pair tests also require corrected omnibus gate. New distance-change p-values are Holm-adjusted across all within- and between-paradigm pair/band tests.',baseline='No new baseline normalization performed; preprocessing metadata recorded',inference_scope='Exploratory effects in the recorded dataset; one participant does not support population-level generalization.',display='Crossnobis matrices use common symmetric color scale centered at zero; negative estimates are expected.'),indent=2))
 plot(o,p,grid,out);plot_confusion_matrices(matrices,out);plot_crossnobis_matrices(cvmat,out)
 print(f'Saved {len(o)} omnibus, {len(p)} pair, and {len(t)} temporal-slope rows; {int(p.supported.sum())} corrected/gated pairs. No PDF.')

def plot(o,p,grid,out):
 import matplotlib;matplotlib.use('Agg')
 import matplotlib.pyplot as plt
 vmax=np.nanpercentile(p.ordinary_squared_distance,99);vmax=max(vmax,1e-12)
 def spatial(values):
  arr=np.full(grid.shape,np.nan)
  for ch,value in values.items():arr[grid==int(ch)]=value
  return arr
 for (paradigm,band,label),q in o.groupby(['paradigm','band','outcome']):
  rows=p[(p.paradigm==paradigm)&(p.band==band)&(p.outcome==label)]
  fig,axs=plt.subplots(1,2,figsize=(7,8))
  im=axs[0].imshow(spatial(q.set_index('electrode').mean_ordinary_squared_distance),vmin=0,vmax=vmax,cmap='viridis');fig.colorbar(im,ax=axs[0],shrink=.6,label='Ordinary squared distance')
  hit=rows.groupby('electrode').supported.sum();im=axs[1].imshow(spatial(hit),vmin=0,vmax=15,cmap='viridis');fig.colorbar(im,ax=axs[1],shrink=.6,label='Supported signal-mean contrasts (0–15)')
  axs[0].set_title('Average separation');axs[1].set_title('Model-based signal tests')
  for ax in axs:ax.set_xticks([]);ax.set_yticks([])
  fig.suptitle(f'{paradigm} | {band} | {label}');fig.text(.04,.015,'Fixed-order confounding remains. Significance is model-dependent, not a test of distance magnitude.',fontsize=8)
  fig.tight_layout(rect=[0,.04,1,.95]);fig.savefig(out/f'{paradigm}_{band}_{label}.png',dpi=150);plt.close(fig)

def plot_confusion_matrices(matrices,out):
 """Save symmetric gesture-by-gesture distance confusion matrices per frame."""
 import matplotlib;matplotlib.use('Agg')
 import matplotlib.pyplot as plt
 if matrices.empty:return
 vmax=max(float(matrices.ordinary_squared_distance.quantile(.99)),1e-12)
 for (paradigm,band,frame),q in matrices.groupby(['paradigm','band','outcome']):
  mat=np.zeros((6,6),float)
  for row in q.itertuples():mat[int(row.gesture_a),int(row.gesture_b)]=mat[int(row.gesture_b),int(row.gesture_a)]=row.ordinary_squared_distance
  fig,ax=plt.subplots(figsize=(7,6));im=ax.imshow(mat,vmin=0,vmax=vmax,cmap='magma')
  ax.set_xticks(range(6),NAMES,rotation=35,ha='right');ax.set_yticks(range(6),NAMES)
  for i in range(6):
   for j in range(6):ax.text(j,i,f'{mat[i,j]:.2f}',ha='center',va='center',fontsize=7,color='white' if mat[i,j]<vmax*.65 else 'black')
  fig.colorbar(im,ax=ax,label='Mean ordinary squared distance across electrodes')
  ax.set_title(f'{paradigm} | {band} | {frame}')
  fig.tight_layout();fig.savefig(out/f'{paradigm}_{band}_{frame}_gesture_distance_matrix.png',dpi=160);plt.close(fig)

def plot_crossnobis_matrices(matrices,out):
 import matplotlib;matplotlib.use('Agg')
 import matplotlib.pyplot as plt
 if matrices.empty:return
 lim=max(float(np.nanpercentile(np.abs(matrices.crossnobis_squared),99)),1e-12)
 for (paradigm,band,frame),q in matrices.groupby(['paradigm','band','frame']):
  mat=np.zeros((6,6),float)
  for row in q.itertuples():mat[int(row.gesture_a),int(row.gesture_b)]=mat[int(row.gesture_b),int(row.gesture_a)]=row.crossnobis_squared
  fig,ax=plt.subplots(figsize=(7,6));im=ax.imshow(mat,vmin=-lim,vmax=lim,cmap='coolwarm')
  ax.set_xticks(range(6),NAMES,rotation=35,ha='right');ax.set_yticks(range(6),NAMES)
  for i in range(6):
   for j in range(6):ax.text(j,i,f'{mat[i,j]:.2f}',ha='center',va='center',fontsize=7,color='black')
  fig.colorbar(im,ax=ax,label='Cross-validated squared Mahalanobis distance')
  ax.set_title(f'{paradigm} | {band} | frame {frame}')
  fig.tight_layout();fig.savefig(out/f'{paradigm}_{band}_frame_{frame}_crossnobis_matrix.png',dpi=160);plt.close(fig)

def self_test():
 rng=np.random.default_rng(53);y=np.tile([0,4,1,0,1,0,4,3,2,1,3,3,3,5,4,2,5,1,5,2,2,0,4,5],4);runs=np.repeat(np.arange(4),24);pos=np.tile(np.arange(24),4)
 checks=[]
 for rho in [0.]:
  W,A,A0=design(y,runs,pos,rho);L=np.linalg.inv(W)
  # Many synthetic independent channels are repetitions solely for calibration.
  nuisance=np.column_stack([np.ones(len(y)),pos])@rng.normal(size=(2,500))
  Y=nuisance+rng.normal(size=(len(y),500));r=test_features(Y,y,runs,pos,rho)
  rate=float(np.mean(r['p']<.05));assert .02<rate<.09,rate
  r1=test_features(Y+np.eye(6)[y]@rng.normal(scale=3,size=(6,500)),y,runs,pos,rho);assert np.mean(r1['p']<.05)>.95
  checks.append(dict(error_model='independent trials',null_rejection_rate=rate,power=float(np.mean(r1['p']<.05))))
 np.testing.assert_allclose(holm([.01,.03,.9]),[.03,.06,.9])
 print(json.dumps(dict(status='passed',scope='Gaussian model calibration only, not validation of real recording assumptions',checks=checks),indent=2))

if __name__=='__main__':
 ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--config',default=DEFAULT_CONFIG);ap.add_argument('--self-test',action='store_true');args=ap.parse_args()
 if args.self_test:self_test()
 else:run(args.config)
