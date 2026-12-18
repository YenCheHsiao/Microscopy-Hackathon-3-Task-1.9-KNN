"""Global diffraction KNN regression -> nearest nominal lattice specimen.
Run in the existing TEM-view Colab namespace with reference_patterns available.
No DCGA search; no use of challenge labels or target-dependent sample selection.
"""
from pathlib import Path
import hashlib
import json
import shutil
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.ndimage import gaussian_filter, map_coordinates
from sklearn.neighbors import NearestNeighbors
from tqdm.auto import tqdm
from docx import Document
from docx.shared import Inches, Pt
from docx.oxml import OxmlElement

GLOBAL_DIFF_DEFAULTS = dict(
    DATA_PATH='/content/TEM-view-hackathon-2026/challenges/03-analysis-ground-truth/data',
    OUTPUT_DIR='/content/Global_Diffraction_KNN_Results_v2',
    FULL_CAMERA_DOSE_GRID=True,
    N_SAMPLES_LIST=[300,600,1000,2000,4000,8000], # TOTAL across all specimens/settings
    K_LIST=[1,3,5,10,20],
    N_VALIDATION=600, N_TEST=600,
    SEED=42, VALIDATION_SEED=12345, TEST_SEED=54321,
    LATTICE_SCALE_RANGE=(0.90,1.10),
    SMOOTH_SIGMA=1.5, DOWNSAMPLE=2,
    CAMERA_WEIGHT=30.0, DOSE_WEIGHT=10.0,
    FAILURE_TOLERANCE=0.02, MAX_FAILED_FIGURES=12,
    SHOW_FIGURES=True, CACHE_BANKS=True, N_JOBS=-1,
)
SPECIMENS=('au','si','sto')
NOMINAL=np.array([4.078,5.431,3.905],dtype=float)
PRED_COLUMNS=['case','defocus_nm','astigmatism_nm','astigmatism_deg','specimen','a_A']


def _dose(v):
    s=str(v).strip().lower()
    return None if s in ('noise-free','noise_free','none','nan','') else float(s)


def _hash(x):
    x=np.array(x,dtype=np.float32,order='C',copy=True); x[x==0]=0
    return hashlib.sha256(str(x.shape).encode()+x.tobytes()).hexdigest()


def _setting(row,shape):
    return (float(row.kV),int(row.camera_length_mm),_dose(row.counts_per_px),float(row.k_per_px_invA),tuple(shape))


def _features(raw,cfg,mask):
    # Same image-domain feature convention as DCGA v3.
    p=np.clip(np.asarray(raw,dtype=np.float64),0,None)
    if not np.isfinite(p).all() or p.mean()<=0: raise ValueError('Invalid diffraction pattern')
    p=gaussian_filter(np.log1p(100*p/(p.mean()+1e-12)),cfg['SMOOTH_SIGMA'])
    p=(p-p[mask].mean())/(p[mask].std()+1e-8); p[~mask]=0
    return np.ascontiguousarray(p[::cfg['DOWNSAMPLE'],::cfg['DOWNSAMPLE']],dtype=np.float32).ravel()


def _unique_output(base):
    out=base; i=1
    while out.exists(): out=base.with_name(f'{base.name}_{i:02d}'); i+=1
    out.mkdir(parents=True); return out


def _table(doc,df):
    t=doc.add_table(rows=1,cols=len(df.columns)); t.style='Light Shading Accent 1'
    for cell,col in zip(t.rows[0].cells,df.columns): cell.text=str(col).replace('_',' ')
    t.rows[0]._tr.get_or_add_trPr().append(OxmlElement('w:tblHeader'))
    for row in df.itertuples(index=False,name=None):
        tr=t.add_row(); tr._tr.get_or_add_trPr().append(OxmlElement('w:cantSplit'))
        for cell,v in zip(tr.cells,row):
            cell.text='' if pd.isna(v) else (f'{v:.4f}' if isinstance(v,(float,np.floating)) else str(v))
            for p in cell.paragraphs:
                for r in p.runs:r.font.size=Pt(9)
    doc.add_paragraph()


def run_global_diffraction_knn(references, overrides=None):
    cfg={**GLOBAL_DIFF_DEFAULTS,**(overrides or {})}
    ns=sorted(set(map(int,cfg['N_SAMPLES_LIST']))); ks=sorted(set(map(int,cfg['K_LIST'])))
    nv=int(cfg['N_VALIDATION']); nt=int(cfg['N_TEST']); lo,hi=map(float,cfg['LATTICE_SCALE_RANGE'])
    if not ns or not ks or min(ns)<max(ks) or min(ks)<1 or min(nv,nt)<3: raise ValueError('Invalid sample sizes or K values')
    if len({cfg['SEED'],cfg['VALIDATION_SEED'],cfg['TEST_SEED']})!=3: raise ValueError('Use distinct seeds')
    if not 0<lo<hi or cfg['DOWNSAMPLE']<1 or cfg['SMOOTH_SIGMA']<0 or min(cfg['CAMERA_WEIGHT'],cfg['DOSE_WEIGHT'])<0: raise ValueError('Invalid feature or scale settings')
    if references is None: raise RuntimeError('Run the original diffraction reference-pattern setup first: reference_patterns is required.')
    data=Path(cfg['DATA_PATH']); base=Path(cfg['OUTPUT_DIR'])
    meta=pd.read_csv(data/'cases.csv',dtype={'counts_per_px':str})
    meta=meta[meta.part=='diffraction'].sort_values('case').reset_index(drop=True)
    if meta.empty: raise ValueError('No diffraction cases')
    raw_targets=[]; keys=[]
    for row in meta.itertuples(index=False):
        with np.load(data/row.file) as f: raw=f['pattern'].copy()
        raw_targets.append(raw); keys.append(_setting(row,raw.shape))
    observed_settings=list(dict.fromkeys(keys)); observed_set=set(observed_settings)
    # Cross observed camera/calibration pairs with all observed doses.
    # Calibration stays paired with its camera; never cross calibration independently.
    camera_settings=list(dict.fromkeys((s[0],s[1],s[3],s[4]) for s in observed_settings))
    all_doses=list(dict.fromkeys(s[2] for s in observed_settings))
    settings=([ (kv,cam,dose,cal,shape) for kv,cam,cal,shape in camera_settings for dose in all_doses ]
              if cfg['FULL_CAMERA_DOSE_GRID'] else observed_settings)
    setting_index={s:i for i,s in enumerate(settings)}
    observed_mask=np.array([s in observed_set for s in settings],dtype=bool)
    print(f'Camera-dose settings: {len(settings)} ({len(observed_settings)} observed in challenge, {sum(~observed_mask)} additional); {len(settings)*len(SPECIMENS)} specimen/settings categories.')
    for s in settings:
        if s not in observed_set: print(f'  Added: camera={s[1]} mm, dose={s[2] if s[2] is not None else "noise-free"}, calibration={s[3]} Å^-1/pixel')
    shapes={s[-1] for s in settings}; volts={s[0] for s in settings}
    if len(shapes)!=1 or len(volts)!=1: raise ValueError('This version requires one image shape and accelerating voltage, as in Challenge 3.')
    shape=next(iter(shapes)); yy,xx=np.indices(shape,dtype=float); cy,cx=(shape[0]-1)/2,(shape[1]-1)/2
    mask=(np.hypot(yy-cy,xx-cx)>=5)&(np.hypot(yy-cy,xx-cx)<=min(shape)/2-2)
    feature_shape=tuple((x+cfg['DOWNSAMPLE']-1)//cfg['DOWNSAMPLE'] for x in shape)
    n_pixel=int(np.prod(feature_shape))
    cameras=list(dict.fromkeys((s[1],s[3]) for s in settings)); doses=list(dict.fromkeys(s[2] for s in settings))
    # One global Euclidean metric: image features + soft camera/calibration and dose penalties.
    # A differing one-hot block contributes weight^2 to squared distance, no hard filtering.
    context=[]
    for s in settings:
        z=np.zeros(len(cameras)+len(doses),np.float32)
        z[cameras.index((s[1],s[3]))]=cfg['CAMERA_WEIGHT']/np.sqrt(2)
        z[len(cameras)+doses.index(s[2])]=cfg['DOSE_WEIGHT']/np.sqrt(2)
        context.append(z)
    context=np.asarray(context); n_feat=n_pixel+context.shape[1]
    templates={}
    for c in SPECIMENS:
        for camera,_ in cameras:
            key=(c,camera)
            if key not in references: raise KeyError(f'Missing reference pattern {key}')
            raw=np.asarray(references[key],dtype=np.float32)
            if raw.shape!=shape or not np.isfinite(raw).all() or raw.mean()<=0: raise ValueError(f'Invalid reference {key}')
            templates[key]=raw
    strata=[(i,j) for i in range(len(settings)) for j in range(3)]
    if min(ns[0],nv,nt)<len(strata): raise ValueError(f'Each bank/split should have at least {len(strata)} samples to cover every specimen and setting.')
    def make_features(raw,i): return np.concatenate((_features(raw,cfg,mask),context[i])).astype(np.float32,copy=False)
    out=_unique_output(base); cache=base.parent/(base.name+'_cache'); cache.mkdir(parents=True,exist_ok=True)
    identity=dict(version=2,settings=settings,nominal=NOMINAL.tolist(),scale=[lo,hi],sigma=cfg['SMOOTH_SIGMA'],downsample=cfg['DOWNSAMPLE'],camera_weight=cfg['CAMERA_WEIGHT'],dose_weight=cfg['DOSE_WEIGHT'],templates={str(k):_hash(v) for k,v in templates.items()})
    (out/'config.json').write_text(json.dumps(dict(config=cfg,generator=identity),indent=2,default=str))
    seen=set()
    def bank(n,seed,tag):
        # Nested prefixes for the training-size sweep; stratified random order per cycle.
        key=hashlib.sha256(json.dumps([identity,n,seed],sort_keys=True,default=str).encode()).hexdigest()[:20]
        path=cache/f'{tag}_{key}.npz'
        start=time.perf_counter()
        if cfg['CACHE_BANKS'] and path.exists():
            with np.load(path,allow_pickle=False) as z: X=z['X']; A=z['a']; C=z['c']; S=z['s']; hashes=z['hashes']
            if len(X)!=n or X.shape[1]!=n_feat or len(set(hashes))!=n or any(h in seen for h in hashes): raise ValueError(f'Invalid/overlapping cache: {path}. Delete it and rerun.')
            seen.update(hashes.tolist()); print(f'Loaded {tag}: {n} samples from {path.name}'); return X,A,C,S,hashes
        rng=np.random.default_rng(seed); X=np.empty((n,n_feat),np.float32); A=np.empty(n); C=np.empty(n,np.int8); S=np.empty(n,np.int16); hashes=[]
        order=[]
        for i in tqdm(range(n),desc=f'Generate {tag}'):
            if not order: order=rng.permutation(len(strata)).tolist()
            g,j=strata[order.pop()]; _,camera,dose,_,_=settings[g]
            for attempt in range(100):
                scale=rng.uniform(lo,hi)
                clean=map_coordinates(templates[(SPECIMENS[j],camera)],[(yy-cy)/scale+cy,(xx-cx)/scale+cx],order=1,mode='constant',cval=0)
                clean=np.clip(clean.astype(np.float64),0,None)
                if clean.mean()<=0: continue
                raw=clean if dose is None else rng.poisson(clean/clean.mean()*dose)
                x=make_features(raw,g)
                # Reject exact duplicates across ALL train/validation/test splits.
                h=_hash(x)
                if h not in seen: break
            else: raise RuntimeError(f'Could not obtain distinct {tag} sample for {g}, {SPECIMENS[j]}')
            seen.add(h); hashes.append(h); X[i]=x; A[i]=NOMINAL[j]/scale; C[i]=j; S[i]=g
        hashes=np.asarray(hashes,dtype='U64')
        if cfg['CACHE_BANKS']:
            tmp=path.with_suffix('.tmp.npz'); np.savez(tmp,X=X,a=A,c=C,s=S,hashes=hashes); tmp.replace(path)
        print(f'{tag}: {n} samples, {time.perf_counter()-start:.1f} s')
        return X,A,C,S,hashes
    X,A,C,S,H=bank(max(ns),int(cfg['SEED']),'train')
    V,VA,VC,VS,VH=bank(nv,int(cfg['VALIDATION_SEED']),'validation')
    T,TA,TC,TS,TH=bank(nt,int(cfg['TEST_SEED']),'test')
    target_X=np.stack([make_features(raw,setting_index[s]) for raw,s in zip(raw_targets,keys)])
    coverage=[]
    for g,j in strata:
        setting=settings[g]
        entry=dict(camera_length_mm=setting[1],dose=setting[2] if setting[2] is not None else 'noise-free',
                   k_per_px_invA=setting[3],specimen=SPECIMENS[j],present_in_challenge=bool(observed_mask[g]))
        for m in ns: entry[f'train_N{m}']=int(((S[:m]==g)&(C[:m]==j)).sum())
        entry['validation']=int(((VS==g)&(VC==j)).sum())
        entry['test']=int(((TS==g)&(TC==j)).sum())
        coverage.append(entry)
    pd.DataFrame(coverage).to_csv(out/'sample_category_counts.csv',index=False)
    # Entire bank is shared; K is the number of nearest samples used for regression.
    def fit(n): return NearestNeighbors(n_neighbors=max(ks),metric='euclidean',algorithm='brute',n_jobs=cfg['N_JOBS']).fit(X[:n])
    def regress(d,idx,k):
        d=d[:,:k].astype(float); idx=idx[:,:k]
        zero=d==0; w=np.divide(1,np.maximum(d,1e-12)); w=np.where(zero.any(axis=1,keepdims=True),zero.astype(float),w)
        w/=w.sum(axis=1,keepdims=True)
        a=(w*A[idx]).sum(axis=1)  # uses ONLY lattice labels; no class vote
        c=np.abs(a[:,None]-NOMINAL[None,:]).argmin(axis=1)
        return a,c
    def records(a,c,d,truth_a,truth_c,groups,split,n,k):
        err=np.abs(a-truth_a); correct=c==truth_c
        return pd.DataFrame(dict(split=split,N=n,K=k,sample_id=[f'{split}-{i:04d}' for i in range(len(a))],
            true_specimen=np.array(SPECIMENS)[truth_c],pred_specimen=np.array(SPECIMENS)[c],true_a_A=truth_a,pred_a_A=a,
            lattice_error_A=err,correct_specimen=correct,score=50*correct+50*np.exp(-(err/.02)**2),
            failed=(~correct)|(err>cfg['FAILURE_TOLERANCE']),nearest_distance=d[:,0],
            camera_length_mm=[settings[g][1] for g in groups],dose=[settings[g][2] if settings[g][2] is not None else 'noise-free' for g in groups],
            present_in_challenge=observed_mask[groups],
            setting_group=np.where(observed_mask[groups],'Challenge settings','Additional settings')))
    def stats(v):
        same=v[v.correct_specimen]
        return dict(samples=len(v),specimen_accuracy_pct=100*v.correct_specimen.mean(),lattice_MAE_A=v.lattice_error_A.mean(),
            correct_specimen_MAE_A=same.lattice_error_A.mean(),mean_score=v.score.mean(),failure_rate_pct=100*v.failed.mean())
    all_stats=[]; all_val=[]
    for n in ns:
        model=fit(n); start=time.perf_counter(); d,i=model.kneighbors(V)
        elapsed=time.perf_counter()-start
        for k in ks:
            a,c=regress(d,i,k); v=records(a,c,d,VA,VC,VS,'validation',n,k)
            all_val.append(v); all_stats.append(dict(N=n,K=k,**stats(v),neighbor_search_seconds=elapsed))
        print(pd.DataFrame(all_stats)[lambda z:z.N==n].to_string(index=False))
    sweep=pd.DataFrame(all_stats); sweep.to_csv(out/'sample_count_sweep.csv',index=False)
    pd.concat(all_val,ignore_index=True).to_csv(out/'validation_all_settings.csv',index=False)
    # Choose only using validation, not test or challenge predictions.
    ranking=sweep.sort_values(['mean_score','lattice_MAE_A','N','K'],ascending=[False,True,True,True]); best=ranking.iloc[0]; n=int(best.N); k=int(best.K)
    model=fit(n); d,i=model.kneighbors(T); a,c=regress(d,i,k); test=records(a,c,d,TA,TC,TS,'test',n,k)
    test.to_csv(out/'test_results.csv',index=False); failed=test[test.failed].sort_values('score'); failed.to_csv(out/'failed_predictions.csv',index=False)
    best_val=pd.DataFrame([dict(N=n,K=k,**stats(pd.concat(all_val,ignore_index=True).query('N == @n and K == @k')))])
    best_test=pd.DataFrame([dict(N=n,K=k,**stats(test))]); best_test.to_csv(out/'test_summary.csv',index=False)
    np.savez(out/'best_global_knn_bank.npz',features=X[:n],lattice_A=A[:n],specimen=np.array(SPECIMENS)[C[:n]],setting_index=S[:n],hashes=H[:n],K=k)
    def prediction(model,n,k):
        dd,ii=model.kneighbors(target_X); aa,cc=regress(dd,ii,k)
        pred=pd.DataFrame(dict(case=meta.case,specimen=np.array(SPECIMENS)[cc],a_A=aa)).reindex(columns=PRED_COLUMNS)
        return pred,dd,ii
    pred,td,ti=prediction(model,n,k); pred.to_csv(out/'predictions.csv',index=False); pred.to_csv(out/'predictions_global_knn_diffraction.csv',index=False)
    # Save predictions for the best K at each sample count too.
    (out/'predictions_by_N').mkdir()
    for m in ns:
        kk=int(ranking[ranking.N==m].iloc[0].K); pp,_,_=prediction(fit(m),m,kk); pp.to_csv(out/'predictions_by_N'/f'N{m}_K{kk}.csv',index=False)
    neighbor_rows=[]
    for name,dd,ii in zip(meta.case,td,ti):
        for rank,(dist,j) in enumerate(zip(dd[:k],ii[:k]),1): neighbor_rows.append(dict(case=name,rank=rank,bank_index=j,distance=dist,reference_specimen=SPECIMENS[C[j]],reference_a_A=A[j],reference_setting=int(S[j])))
    pd.DataFrame(neighbor_rows).to_csv(out/'challenge_neighbors.csv',index=False)
    def group(key):
        return pd.DataFrame([{key:v,**stats(g)} for v,g in test.groupby(key,sort=False)])
    by_dose=group('dose'); by_camera=group('camera_length_mm'); by_spec=group('true_specimen')
    by_setting_group=group('setting_group')
    by_camera_dose=pd.DataFrame([dict(camera_length_mm=cam,dose=dose,setting_group=sg,**stats(g))
        for (cam,dose,sg),g in test.groupby(['camera_length_mm','dose','setting_group'],sort=False)])
    for name,df in [('by_dose',by_dose),('by_camera',by_camera),('by_specimen',by_spec),('by_setting_group',by_setting_group),('by_camera_dose',by_camera_dose)]: df.to_csv(out/f'{name}.csv',index=False)
    cm=pd.crosstab(test.true_specimen,test.pred_specimen).reindex(index=SPECIMENS,columns=SPECIMENS,fill_value=0); cm.to_csv(out/'confusion_matrix.csv')
    figures=[]
    def savefig(fig,name,show=None):
        p=out/name; fig.tight_layout(); fig.savefig(p,dpi=170,bbox_inches='tight'); figures.append(p)
        if cfg['SHOW_FIGURES'] if show is None else show: plt.show()
        plt.close(fig); return p
    for metric,ylabel in [('mean_score','Mean validation score'),('specimen_accuracy_pct','Specimen accuracy (%)'),('lattice_MAE_A','Lattice MAE (Å)')]:
        fig,ax=plt.subplots(figsize=(6.8,4.2))
        for kk,g in sweep.groupby('K'): ax.plot(g.N,g[metric],marker='o',label=f'K={kk}')
        ax.set(xlabel='Total reference samples (N)',ylabel=ylabel,xscale='log'); ax.set_xticks(ns,[str(j) for j in ns]); ax.grid(alpha=.25); ax.legend(); savefig(fig,f'{metric}_vs_N.png')
    fig,ax=plt.subplots(figsize=(5,4)); im=ax.imshow(cm,cmap='Blues'); ax.set_xticks(range(3),SPECIMENS); ax.set_yticks(range(3),SPECIMENS); ax.set(xlabel='Predicted specimen',ylabel='True specimen',title='Independent test')
    for r in range(3):
        for j in range(3): ax.text(j,r,str(cm.iloc[r,j]),ha='center',va='center',color='white' if cm.iloc[r,j]>cm.to_numpy().max()/2 else 'black')
    fig.colorbar(im,ax=ax); savefig(fig,'test_confusion_matrix.png')
    fig,ax=plt.subplots(figsize=(5.5,4.5))
    for c0,g in test.groupby('true_specimen'): ax.scatter(g.true_a_A,g.pred_a_A,s=12,alpha=.6,label=c0)
    lo2=min(test.true_a_A.min(),test.pred_a_A.min()); hi2=max(test.true_a_A.max(),test.pred_a_A.max()); ax.plot([lo2,hi2],[lo2,hi2],'k--'); ax.set(xlabel='True lattice (Å)',ylabel='Predicted lattice (Å)',title='Independent test'); ax.legend(); savefig(fig,'test_lattice_scatter.png')
    main_figures=figures.copy(); (out/'failed_figures').mkdir(); fail_figs=[]
    cap=cfg['MAX_FAILED_FIGURES']; selected=failed if cap is None else failed.head(int(cap))
    for row in selected.itertuples():
        r=int(row.Index); inds=i[r,:min(k,5)]; fig,axes=plt.subplots(2,3,figsize=(9,6)); axes=axes.ravel()
        axes[0].imshow(T[r,:n_pixel].reshape(feature_shape),cmap='gray',vmin=-2.5,vmax=2.5); axes[0].set_title(f'Test target\nTrue {row.true_specimen} {row.true_a_A:.4f} Å\nPred {row.pred_specimen} {row.pred_a_A:.4f} Å',fontsize=10)
        for l,j in enumerate(inds,1):
            axes[l].imshow(X[j,:n_pixel].reshape(feature_shape),cmap='gray',vmin=-2.5,vmax=2.5); axes[l].set_title(f'{SPECIMENS[C[j]]} {A[j]:.4f} Å\nd={d[r,l-1]:.2f}',fontsize=10)
        for ax in axes: ax.axis('off')
        fig.suptitle(f'{row.sample_id} | score {row.score:.2f}'); fail_figs.append(savefig(fig,f'failed_figures/{row.sample_id}.png',False))
    doc=Document(); sec=doc.sections[0]; sec.page_width=Inches(11.7); sec.page_height=Inches(8.3); sec.top_margin=sec.bottom_margin=Inches(.65); sec.left_margin=sec.right_margin=Inches(.7)
    doc.styles['Normal'].font.name='Arial'; doc.styles['Normal'].font.size=Pt(11)
    doc.add_heading('Diffraction | Global KNN regression',0)
    doc.add_paragraph(f'One shared reference bank, no DCGA search. N is the total bank size; K is the neighbor count. Best validation model: N={n}, K={k}.')
    doc.add_paragraph(f'Synthetic train/validation/test seeds: {cfg["SEED"]}, {cfg["VALIDATION_SEED"]}, {cfg["TEST_SEED"]}. Validation: {nv}; held-out test: {nt}. Each split balances {len(strata)} specimen/settings strata. Lattice label = nominal lattice / scale, scale uniformly drawn from [{lo}, {hi}].')
    doc.add_paragraph(f'Full camera-dose grid: {cfg["FULL_CAMERA_DOSE_GRID"]}. {len(settings)} settings, including {len(observed_settings)} challenge settings and {int((~observed_mask).sum())} additional settings. Additional settings are included in training, validation and test; they are not held-out experimental conditions. Camera calibration is kept paired with camera length.')
    doc.add_paragraph('Inverse-distance regression uses all K selected lattice labels, followed by nearest nominal lattice specimen assignment. Image features use the v3 log/smooth/normalize method; differing camera/calibration and dose add soft Euclidean penalties. No challenge labels were used.')
    doc.add_paragraph(f'Camera penalty: {cfg["CAMERA_WEIGHT"]}; dose penalty: {cfg["DOSE_WEIGHT"]}. Failure: wrong specimen or lattice error > {cfg["FAILURE_TOLERANCE"]} Å. Score: 50 × correct specimen + 50 × exp(-(error/0.02)^2). Au and STO lattice ranges overlap, limiting lattice-only classification. Shared synthetic templates do not establish physical or hidden challenge accuracy.')
    doc.add_heading('Selected model: validation',1); _table(doc,best_val)
    doc.add_heading('Selected model: independent test',1); _table(doc,best_test)
    doc.add_page_break(); doc.add_heading('Reference bank size and K sweep (validation)',1); _table(doc,sweep.drop(columns='neighbor_search_seconds'))
    for title,df in [('Test by dose',by_dose),('Test by camera length',by_camera),('Test by specimen',by_spec),('Challenge versus additional settings',by_setting_group),('Test by camera and dose',by_camera_dose),('Test confusion matrix',cm.reset_index())]: doc.add_heading(title,1); _table(doc,df)
    for path in main_figures:
        doc.add_page_break(); doc.add_heading(path.stem.replace('_',' '),1); doc.add_picture(str(path),width=Inches(6.8))
    doc.add_page_break(); doc.add_heading('Challenge predictions (selected global model)',1); _table(doc,pred[['case','specimen','a_A']])
    doc.add_heading(f'Failed test predictions ({len(failed)} of {nt})',1)
    _table(doc,failed[['sample_id','true_specimen','pred_specimen','true_a_A','pred_a_A','lattice_error_A','score','nearest_distance']])
    for path in fail_figs:
        doc.add_page_break(); doc.add_heading(path.stem,1); doc.add_picture(str(path),width=Inches(8.5)); doc.add_paragraph('Processed test target and up to five nearest global-bank reference features. Regression uses all K neighbors.')
    report=out/'Global_Diffraction_KNN_Report.docx'; doc.save(report)
    (out/'selected_model.json').write_text(json.dumps(dict(N=n,K=k,validation_score=float(best.mean_score),test_score=float(test.score.mean())),indent=2))
    archive=shutil.make_archive(str(out),'zip',out)
    print('\nBest validation model:',n,k,'\nIndependent test:\n',best_test.to_string(index=False)); print('Results:',out,'\nReport:',report,'\nZIP:',archive)
    return dict(output_dir=out,report=report,archive=Path(archive),sweep=sweep,test=test,predictions=pred,best_N=n,best_K=k,by_setting_group=by_setting_group,by_camera_dose=by_camera_dose)

if not globals().get('GLOBAL_DIFF_SKIP_RUN',False):
    GLOBAL_DIFF_RESULTS=run_global_diffraction_knn(globals().get('reference_patterns'),globals().get('GLOBAL_DIFF_OVERRIDES',{}))
    GLOBAL_DIFF_OUTPUT_PATH=GLOBAL_DIFF_RESULTS['output_dir']
    GLOBAL_DIFF_REPORT_PATH=GLOBAL_DIFF_RESULTS['report']
