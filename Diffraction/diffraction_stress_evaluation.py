"""Evaluate the saved v2 global diffraction KNN without changing the submission.
Run via exec in Colab. Set DIFF_STRESS_RUN_DIR and optionally DIFF_STRESS_OPTIONS.
"""
from pathlib import Path
import json, hashlib, runpy, shutil
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.ndimage import map_coordinates
from sklearn.neighbors import NearestNeighbors
from tqdm.auto import tqdm
from docx import Document
from docx.shared import Inches, Pt

DEFAULT_STRESS = dict(SEED=98765, SAMPLES_PER_SPECIMEN_CAMERA=10,
    DOSES=[1,5,10,20,50,200,1000,None],
    LATTICE_STRESS=True, LATTICE_STRESS_RANGES=[(0.95,0.98),(1.02,1.05)],
    LATTICE_STRESS_DOSE=200, SAVE_ALL_PATTERNS=False, SHOW_FIGURES=True,
    SOURCE_SCRIPT='/content/global_diffraction_knn_v2.py',
    REFERENCE_FILE='/content/diffraction_reference_patterns.npz')


def run_diffraction_stress(run_dir, references=None, options=None):
    opt={**DEFAULT_STRESS,**(options or {})}; run=Path(run_dir)
    info=json.loads((run/'config.json').read_text()); cfg=info['config']; gen=info['generator']
    selected=json.loads((run/'selected_model.json').read_text()); n,k=int(selected['N']),int(selected['K'])
    src=runpy.run_path(str(opt['SOURCE_SCRIPT']),init_globals={'GLOBAL_DIFF_SKIP_RUN':True})
    feature=src['_features']; fingerprint=src['_hash']; table=src['_table']; nominal=np.asarray(gen['nominal']); specimens=tuple(src['SPECIMENS'])
    settings=[(float(s[0]),int(s[1]),s[2],float(s[3]),tuple(s[4])) for s in gen['settings']]
    cameras=list(dict.fromkeys((s[1],s[3]) for s in settings)); trained_doses=list(dict.fromkeys(s[2] for s in settings)); shape=settings[0][4]
    if len(set(c for c,_ in cameras))!=len(cameras): raise ValueError('Multiple calibrations per camera are not supported by this reference format.')
    lo,hi=map(float,gen['scale']); seed=int(opt['SEED']); m=int(opt['SAMPLES_PER_SPECIMEN_CAMERA'])
    if m<1 or seed in [cfg['SEED'],cfg['VALIDATION_SEED'],cfg['TEST_SEED']]: raise ValueError('Use a new seed and a positive sample count.')
    if references is None:
        with np.load(opt['REFERENCE_FILE'],allow_pickle=False) as z:
            references={(key.rsplit('_',1)[0],int(key.rsplit('_',1)[1])):z[key].copy() for key in z.files}
    for c in specimens:
        for cam,_ in cameras:
            ref=np.asarray(references[(c,cam)],dtype=np.float32)
            if fingerprint(ref)!=gen['templates'][str((c,cam))]: raise ValueError(f'Reference template differs from original training: {(c,cam)}. Load the original saved references.')
    with np.load(run/'best_global_knn_bank.npz',allow_pickle=False) as z:
        X=z['features']; A=z['lattice_A']; C=z['specimen']; hashes=z['hashes']; saved_k=int(z['K'])
    if len(X)!=n or k!=saved_k: raise ValueError('Bank does not match selected_model.json')
    # Check against selected bank and, where available, original full train/validation/test caches.
    seen=set(hashes.tolist()); checked=['selected training bank']; base=Path(cfg['OUTPUT_DIR']); cache=base.parent/(base.name+'_cache')
    for tag,count,s in [('train',max(cfg['N_SAMPLES_LIST']),cfg['SEED']),('validation',cfg['N_VALIDATION'],cfg['VALIDATION_SEED']),('test',cfg['N_TEST'],cfg['TEST_SEED'])]:
        key=hashlib.sha256(json.dumps([gen,int(count),int(s)],sort_keys=True,default=str).encode()).hexdigest()[:20]
        path=cache/f'{tag}_{key}.npz'
        if path.exists():
            with np.load(path,allow_pickle=False) as z: seen.update(z['hashes'].tolist())
            checked.append(tag+' cache')
    yy,xx=np.indices(shape,dtype=float); cy,cx=(shape[0]-1)/2,(shape[1]-1)/2
    mask=(np.hypot(yy-cy,xx-cx)>=5)&(np.hypot(yy-cy,xx-cx)<=min(shape)/2-2)
    fshape=tuple((v+cfg['DOWNSAMPLE']-1)//cfg['DOWNSAMPLE'] for v in shape); pixels=int(np.prod(fshape)); context_size=len(cameras)+len(trained_doses)
    if X.shape[1]!=pixels+context_size: raise ValueError('Feature dimensions do not match saved bank')
    def context(cam,cal,dose):
        v=np.zeros(context_size,np.float32)
        v[cameras.index((cam,cal))]=cfg['CAMERA_WEIGHT']/np.sqrt(2)
        if dose in trained_doses: v[len(cameras)+trained_doses.index(dose)]=cfg['DOSE_WEIGHT']/np.sqrt(2)
        return v
    model=NearestNeighbors(n_neighbors=k,metric='euclidean',algorithm='brute',n_jobs=cfg['N_JOBS']).fit(X)
    out=run/'diffraction_stress_evaluation'; j=1
    while out.exists(): out=run/f'diffraction_stress_evaluation_{j:02d}'; j+=1
    out.mkdir(); (out/'examples').mkdir()
    rng=np.random.default_rng(seed); all_rows=[]; figures=[]; examples=[]
    def label(d): return 'noise-free' if d is None else f'{float(d):g}'
    def make_clean(c,cam,scale):
        raw=map_coordinates(np.asarray(references[(c,cam)],dtype=np.float32),[(yy-cy)/scale+cy,(xx-cx)/scale+cx],order=1,mode='constant',cval=0)
        return np.clip(raw.astype(np.float64),0,None)
    def savefig(fig,path):
        fig.tight_layout(); fig.savefig(path,dpi=160,bbox_inches='tight')
        if opt['SHOW_FIGURES']: plt.show()
        plt.close(fig)
    def evaluate(kind,band,dose,base_rows,group_id):
        feats=[]; rows=[]; raw_patterns=[]
        for c,cam,cal,scale,rep in tqdm(base_rows,desc=f'{kind} | {band} | {label(dose)}',leave=False):
            clean=make_clean(c,cam,scale); ctx=context(cam,cal,dose)
            for attempt in range(100):
                noise_seed=int(rng.integers(0,2**63-1)); rr=np.random.default_rng(noise_seed)
                raw=clean if dose is None else rr.poisson(clean/clean.mean()*dose)
                x=np.concatenate((feature(raw,cfg,mask),ctx)).astype(np.float32)
                # For unseen dose, its one-hot slot would be new; include dose in the duplicate key.
                h=fingerprint(x) if dose in trained_doses else f'{label(dose)}:{fingerprint(x)}'
                if h not in seen: break
                if dose is None: raise RuntimeError('Duplicate noise-free target; change SEED.')
            else: raise RuntimeError('Unable to generate a unique feature vector.')
            seen.add(h); feats.append(x); raw_patterns.append(np.asarray(raw,np.float32))
            a0=float(nominal[specimens.index(c)]); truth=a0/scale
            rows.append(dict(split='independent_stress',experiment=kind,scale_band=band,N=n,K=k,seed=seed,noise_seed=noise_seed,
                sample_id=f'{group_id}-{len(rows):04d}',replicate=rep,true_specimen=c,camera_length_mm=cam,k_per_px_invA=cal,
                dose=label(dose),dose_seen_in_training=dose in trained_doses,scale=scale,true_a_A=truth,feature_hash=h,
                scale_seen_in_training=lo<=scale<=hi))
        Q=np.stack(feats); d,idx=model.kneighbors(Q)
        # Unknown dose: zero vector omits query's new one-hot coordinate. Add the missing constant to squared distances.
        # Training dose vectors already contribute weight^2/2, so total mismatch is weight^2.
        if dose not in trained_doses: d=np.sqrt(d.astype(float)**2+cfg['DOSE_WEIGHT']**2/2)
        d=d.astype(float); zero=d==0; w=np.where(zero.any(axis=1,keepdims=True),zero.astype(float),1/np.maximum(d,1e-12)); w/=w.sum(axis=1,keepdims=True)
        pred=(w*A[idx]).sum(axis=1); pred_c=np.array(specimens)[np.abs(pred[:,None]-nominal).argmin(axis=1)]
        df=pd.DataFrame(rows); df['pred_a_A']=pred; df['pred_specimen']=pred_c; df['lattice_error_A']=abs(pred-df.true_a_A); df['correct_specimen']=pred_c==df.true_specimen
        df['score']=50*df.correct_specimen+50*np.exp(-(df.lattice_error_A/.02)**2); df['failed']=(~df.correct_specimen)|(df.lattice_error_A>cfg['FAILURE_TOLERANCE']); df['nearest_distance']=d[:,0]
        df['lattice_margin_A']=np.sort(abs(df.true_a_A.to_numpy()[:,None]-nominal),axis=1)[:,1]-np.sort(abs(df.true_a_A.to_numpy()[:,None]-nominal),axis=1)[:,0]
        df['oracle_specimen']=np.array(specimens)[np.abs(df.true_a_A.to_numpy()[:,None]-nominal).argmin(axis=1)]; df['oracle_correct']=df.oracle_specimen==df.true_specimen
        all_rows.append(df)
        # One worst-scoring target per group, even if there are no failures.
        r=int(df.score.idxmin()); row=df.iloc[r]; path=out/'examples'/f'{group_id}.png'
        fig,axes=plt.subplots(2,4,figsize=(12,6)); axes=axes.ravel()
        axes[0].imshow(np.log1p(raw_patterns[r]),cmap='gray'); axes[0].set_title('Raw target')
        axes[1].imshow(Q[r,:pixels].reshape(fshape),cmap='gray',vmin=-2.5,vmax=2.5); axes[1].set_title(f'True {row.true_specimen} {row.true_a_A:.4f} Å\nPred {row.pred_specimen} {row.pred_a_A:.4f} Å',fontsize=10)
        for h,jj in enumerate(idx[r,:min(k,5)],2):
            axes[h].imshow(X[jj,:pixels].reshape(fshape),cmap='gray',vmin=-2.5,vmax=2.5); axes[h].set_title(f'Neighbor {h-1}: {C[jj]}\n{A[jj]:.4f} Å | d={d[r,h-2]:.2f}',fontsize=10)
        for ax in axes: ax.axis('off')
        fig.suptitle(f'{kind} | {band} | dose {label(dose)} | {row.camera_length_mm} mm | N={n}, K={k}\n{row.sample_id} | score {row.score:.3f} | {"FAIL" if row.failed else "worst score, not a failure"}')
        savefig(fig,path); examples.append(path)
        np.savez_compressed(out/'examples'/f'{group_id}.npz',raw_pattern=raw_patterns[r],sample_id=row.sample_id,neighbor_indices=idx[r],distances=d[r])
        if opt['SAVE_ALL_PATTERNS']: np.savez_compressed(out/f'{group_id}_patterns.npz',patterns=np.stack(raw_patterns),sample_ids=df.sample_id.to_numpy(dtype=str))
    def draw_band(a,b): return [(c,cam,cal,float(rng.uniform(a,b)),rep) for c in specimens for cam,cal in cameras for rep in range(m)]
    # Matched true lattice values across doses isolate the effect of counting noise.
    base_rows=draw_band(lo,hi)
    doses=list(dict.fromkeys(opt['DOSES']))
    if not doses or any(d is not None and float(d)<=0 for d in doses): raise ValueError('Doses must be positive or None')
    for j,dose in enumerate(doses): evaluate('dose_sweep',f'{lo:g}–{hi:g}',dose,base_rows,f'dose_{j:02d}')
    if opt['LATTICE_STRESS']:
        dose=opt['LATTICE_STRESS_DOSE']
        for j,(a,b) in enumerate(opt['LATTICE_STRESS_RANGES']):
            if not 0<a<b or (a<hi and b>lo): raise ValueError('Stress scale ranges must be outside training range (touching endpoints allowed).')
            evaluate('lattice_stress',f'{a:g}–{b:g}',dose,draw_band(a,b),f'lattice_{j:02d}')
    results=pd.concat(all_rows,ignore_index=True)
    def summarize(df,group):
        q=df.groupby(group,sort=False,dropna=False).agg(samples=('score','size'),specimen_accuracy_pct=('correct_specimen','mean'),lattice_MAE_A=('lattice_error_A','mean'),mean_score=('score','mean'),failure_rate_pct=('failed','mean'),oracle_accuracy_pct=('oracle_correct','mean')).reset_index()
        for col in ['specimen_accuracy_pct','failure_rate_pct','oracle_accuracy_pct']: q[col]*=100
        q.insert(0,'K',k); q.insert(0,'N',n); q.insert(0,'split','independent_stress'); return q
    dose_df=results[results.experiment=='dose_sweep']; by_dose=summarize(dose_df,['dose','dose_seen_in_training']); by_camera=summarize(dose_df,['camera_length_mm']); by_specimen=summarize(dose_df,['true_specimen']); by_combo=summarize(dose_df,['dose','camera_length_mm','true_specimen'])
    lattice_df=results[(results.experiment=='lattice_stress')|((results.experiment=='dose_sweep')&(results.dose==label(opt['LATTICE_STRESS_DOSE'])))]; by_scale=summarize(lattice_df,['scale_band','dose']) if not lattice_df.empty else pd.DataFrame()
    failed=results[results.failed].sort_values('score'); results.to_csv(out/'stress_per_sample.csv',index=False); failed.to_csv(out/'failed_predictions.csv',index=False)
    summaries={'by_dose':by_dose,'by_camera':by_camera,'by_specimen':by_specimen,'by_dose_camera_specimen':by_combo,'by_lattice_scale':by_scale}
    for name,df in summaries.items(): df.to_csv(out/f'{name}.csv',index=False)
    for metric,y in [('specimen_accuracy_pct','Specimen accuracy (%)'),('lattice_MAE_A','Lattice MAE (Å)'),('mean_score','Mean diffraction score'),('failure_rate_pct','Failure rate (%)')]:
        fig,ax=plt.subplots(figsize=(7,4)); ax.plot(range(len(by_dose)),by_dose[metric],marker='o'); ax.set_xticks(range(len(by_dose)),by_dose.dose); ax.set(xlabel='Dose (counts/pixel)',ylabel=y,title=f'Independent dose stress | N={n}, K={k}'); ax.grid(alpha=.3); path=out/f'{metric}_by_dose.png'; savefig(fig,path); figures.append(path)
    fig,ax=plt.subplots(figsize=(7,4)); heat=dose_df.groupby(['camera_length_mm','dose']).score.mean().unstack().reindex(columns=by_dose.dose); im=ax.imshow(heat,aspect='auto',vmin=0,vmax=100); ax.set_xticks(range(len(heat.columns)),heat.columns); ax.set_yticks(range(len(heat.index)),heat.index); ax.set(xlabel='Dose (counts/pixel)',ylabel='Camera length (mm)',title=f'Mean score | N={n}, K={k}'); fig.colorbar(im,ax=ax)
    for i in range(len(heat.index)):
        for j in range(len(heat.columns)): ax.text(j,i,f'{heat.iloc[i,j]:.1f}',ha='center',va='center',fontsize=9,color='white' if heat.iloc[i,j]<45 else 'black')
    path=out/'score_camera_dose.png'; savefig(fig,path); figures.append(path)
    if not by_scale.empty:
        fig,ax=plt.subplots(figsize=(6,4)); ax.bar(by_scale.scale_band,by_scale.mean_score); ax.set(ylim=(0,100),xlabel='Lattice scaling range',ylabel='Mean score',title=f'Lattice stress at dose {label(opt["LATTICE_STRESS_DOSE"])} | N={n}, K={k}'); path=out/'score_lattice_scale.png'; savefig(fig,path); figures.append(path)
    (out/'stress_config.json').write_text(json.dumps(dict(source_run=str(run),model=selected,training_config=cfg,stress_options=opt,duplicate_checks=checked),indent=2,default=str))
    doc=Document(); sec=doc.sections[0]; sec.page_width=Inches(11.7); sec.page_height=Inches(8.3); sec.top_margin=sec.bottom_margin=Inches(.6); sec.left_margin=sec.right_margin=Inches(.65); doc.styles['Normal'].font.size=Pt(10)
    doc.add_heading('Diffraction | Independent failure analysis',0); doc.add_paragraph(f'Source: {run}. Frozen model N={n}, K={k}; training scale {lo:g}–{hi:g}. Stress seed {seed}; {m} samples per specimen and camera per condition. No model selection or retraining. {len(results)} fresh synthetic patterns; {len(failed)} failures.')
    doc.add_paragraph('Dose sweep uses matched lattice values across doses. Doses absent from training use the original camera/dose metric extended to a new one-hot category (constant mismatch penalty to all references). Lattice stress uses out-of-range scaling. The oracle specimen accuracy applies the same nearest-nominal decision rule to the true lattice, separating ambiguity from regression errors.')
    doc.add_paragraph(f'Failure: incorrect specimen or error > {cfg["FAILURE_TOLERANCE"]} Å. Duplicate checks: {", ".join(checked)}. Templates are identical to training; this is controlled synthetic stress testing, not independent physical simulation or hidden challenge accuracy. Original predictions are unchanged.')
    for name in ['by_dose','by_camera','by_specimen','by_lattice_scale']:
        if not summaries[name].empty:
            doc.add_heading(name.replace('_',' ').title(),1); table(doc,summaries[name].drop(columns=['split','N','K']))
    for p in figures+examples:
        doc.add_page_break(); doc.add_heading(p.stem.replace('_',' '),1); doc.add_picture(str(p),width=Inches(8 if p in examples else 7))
    doc.add_page_break(); doc.add_heading('Worst failed predictions (up to 50)',1); table(doc,failed.head(50)[['sample_id','dose','camera_length_mm','true_specimen','pred_specimen','true_a_A','pred_a_A','lattice_error_A','score']]); doc.add_paragraph('All failed and successful predictions are in the accompanying CSV files.')
    report=out/'Diffraction_Failure_Analysis.docx'; doc.save(report); archive=Path(shutil.make_archive(str(out),'zip',out))
    print('\nDose sweep (frozen selected model):\n',by_dose.to_string(index=False)); print('\nLattice stress:\n',by_scale.to_string(index=False)); print('Results:',out,'\nReport:',report)
    return dict(output_dir=out,report=report,archive=archive,results=results,by_dose=by_dose,by_scale=by_scale)

if not globals().get('DIFF_STRESS_SKIP_RUN',False):
    DIFF_STRESS_RESULTS=run_diffraction_stress(globals().get('DIFF_STRESS_RUN_DIR',globals().get('GLOBAL_DIFF_OUTPUT_PATH','/content/Global_Diffraction_KNN_Results_v2')),globals().get('reference_patterns'),globals().get('DIFF_STRESS_OPTIONS',{}))
    DIFF_STRESS_REPORT_PATH=DIFF_STRESS_RESULTS['report']
