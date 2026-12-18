"""Conventional CTF KNN with tolerance-sized stratified reference banks.
Run after initializing `tem` in Colab; CTF_KNN_OVERRIDES controls settings.
No diffraction predictions or existing submission are overwritten.
"""
from pathlib import Path
import hashlib
import itertools
import json
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.ndimage import gaussian_filter
from sklearn.neighbors import KNeighborsRegressor
from tqdm.auto import tqdm

CTF_KNN_CONFIG = dict(
    DATA_PATH='/content/TEM-view-hackathon-2026/challenges/03-analysis-ground-truth/data',
    OUTPUT_DIR='/content/KNN_CTF_Stratified_Results',
    DEFOCUS_RANGE=(-150., -20.), ASTIGMATISM_RANGE=(0., 42.),
    ORIENTATION_RANGE=(0., 180.),
    DEFOCUS_STEP=5., ASTIGMATISM_STEP=3., ORIENTATION_STEP=10.,
    VALIDATION_ASTIGMATISM_RANGE=(0., 40.),
    DOSES=[50, 200, 1000, None], SAMPLES_PER_BIN_LIST=[1],
    K_LIST=[5], N_VALIDATION=400, N_TEST=400,
    SEED=42, VALIDATION_SEED=12345, TEST_SEED=54321,
    SMOOTH_SIGMA=1.5, DOWNSAMPLE=2,
    CHECKPOINT_EVERY=100, MAX_DUPLICATE_ATTEMPTS=20,
    QUERY_BATCH_SIZE=64, N_JOBS=-1, SHOW_FIGURES=True,
    MAX_FAILED_FIGURES=12, GENERATE_ONLY=False,
)
CTF_KNN_CONFIG.update(globals().get('CTF_KNN_OVERRIDES', {}))


def ctf_edges(bounds, step):
    lo, hi = map(float, bounds)
    if not (hi > lo and step > 0):
        raise ValueError('Ranges and steps must be positive and increasing.')
    n = round((hi-lo)/step)
    if n < 1 or not np.isclose(lo+n*step, hi):
        raise ValueError(f'{bounds} is not evenly divisible by step {step}.')
    return np.linspace(lo, hi, n+1)


def ctf_encode(y):
    f, a, phi = np.asarray(y).T
    p = np.deg2rad(2*phi)
    return np.column_stack((f, a*np.cos(p), a*np.sin(p)))


def ctf_decode(y):
    f, u, v = np.asarray(y).T
    return np.column_stack((f, np.hypot(u,v), (np.rad2deg(np.arctan2(v,u))/2)%180))


def ctf_metrics(y, p, doses, split, n, k):
    ef = np.abs(y[:,0]-p[:,0]); ea = np.abs(y[:,1]-p[:,1])
    ep = np.abs((y[:,2]-p[:,2]+90)%180-90)
    w = np.minimum(1, y[:,1]/3)
    score = 100*np.exp(-(ef/5)**2-(ea/3)**2)*(1-w+w*np.exp(-(ep/10)**2))
    ff=ef>5; fa=ea>3; fp=(ep>10)&(y[:,1]>=3)
    return pd.DataFrame(dict(split=split,N=n,K=k,sample_index=np.arange(len(y)),
        dose=doses,true_defocus_nm=y[:,0],pred_defocus_nm=p[:,0],defocus_error_nm=ef,
        true_astigmatism_nm=y[:,1],pred_astigmatism_nm=p[:,1],astigmatism_error_nm=ea,
        true_astigmatism_deg=y[:,2],pred_astigmatism_deg=p[:,2],orientation_error_deg=ep,
        failed_defocus=ff,failed_astigmatism=fa,failed_orientation=fp,failed=ff|fa|fp,score=score))


def ctf_summary(d):
    return dict(samples=len(d),defocus_MAE_nm=d.defocus_error_nm.mean(),
                astigmatism_MAE_nm=d.astigmatism_error_nm.mean(),orientation_MAE_deg=d.orientation_error_deg.mean(),
                mean_score=d.score.mean(),failure_rate_pct=100*d.failed.mean())


def ctf_digest(x):
    return hashlib.sha256(np.ascontiguousarray(x,dtype=np.float32).tobytes()).digest()


def ctf_atomic_json(path, obj):
    tmp=path.with_suffix('.tmp'); tmp.write_text(json.dumps(obj,indent=2)); tmp.replace(path)


def run_stratified_ctf(cfg, simulator=None):
    data=Path(cfg['DATA_PATH']); out=Path(cfg['OUTPUT_DIR']); out.mkdir(parents=True,exist_ok=True)
    if len({cfg['SEED'],cfg['VALIDATION_SEED'],cfg['TEST_SEED']})!=3:
        raise ValueError('Training, validation and test must use different seeds.')
    doses=[-1 if d is None else float(d) for d in cfg['DOSES']]
    if not doses or len(set(doses))!=len(doses) or any(d<=0 and d!=-1 for d in doses):
        raise ValueError('DOSES must contain distinct positive values or None.')
    layers=sorted(set(cfg['SAMPLES_PER_BIN_LIST'])); ks=sorted(set(cfg['K_LIST']))
    if not layers or not ks or any(not isinstance(x,int) or x<1 for x in layers+ks):
        raise ValueError('Sample multiplicities and K must be positive integers.')
    if cfg['N_VALIDATION']<1 or cfg['N_TEST']<1 or cfg['CHECKPOINT_EVERY']<1 or cfg['QUERY_BATCH_SIZE']<1:
        raise ValueError('Positive evaluation sizes and checkpoint/query intervals required.')
    cases=pd.read_csv(data/'cases.csv',dtype={'counts_per_px':str})
    cases=cases[cases.part=='ctf'].sort_values('case').reset_index(drop=True)
    if cases.empty: raise ValueError('No CTF challenge cases found.')
    row=cases.iloc[0]
    for col in ['kV','Cs_mm','pixel_A']:
        if cases[col].nunique()!=1: raise ValueError(f'CTF cases have differing {col}; this bank requires shared calibration.')
    with np.load(data/row.file) as z: shape=z['image'].shape
    pix=float(row.pixel_A); h,w=shape; ds=int(cfg['DOWNSAMPLE'])
    if ds<1: raise ValueError('DOWNSAMPLE must be positive.')
    fy=np.fft.fftshift(np.fft.fftfreq(h,d=pix)); fx=np.fft.fftshift(np.fft.fftfreq(w,d=pix))
    radius=np.hypot(fy[:,None],fx[None,:]); mask=(radius>=.025)&(radius<=.50)
    feature_shape=((h+ds-1)//ds,(w+ds-1)//ds); dim=int(np.prod(feature_shape))
    def features(raw):
        a=np.asarray(raw,dtype=np.float32)
        if a.shape!=shape: raise ValueError(f'Image shape {a.shape} != {shape}.')
        fft=np.fft.fftshift(np.fft.fft2(a-a.mean()))
        p=gaussian_filter(np.log1p(np.abs(fft)**2),cfg['SMOOTH_SIGMA'])
        p=(p-p[mask].mean())/(p[mask].std()+1e-8); p[~mask]=0
        x=np.ascontiguousarray(p[::ds,::ds],dtype=np.float32).ravel()
        if not np.isfinite(x).all(): raise ValueError('Non-finite feature vector.')
        return x
    edges=[ctf_edges(cfg[r],cfg[s]) for r,s in [('DEFOCUS_RANGE','DEFOCUS_STEP'),('ASTIGMATISM_RANGE','ASTIGMATISM_STEP'),('ORIENTATION_RANGE','ORIENTATION_STEP')]]
    categories=np.array(list(itertools.product(*(range(len(e)-1) for e in edges),range(len(doses)))),dtype=np.int32)
    b=len(categories); nmax=b*max(layers)
    if max(ks)>b*min(layers): raise ValueError('K cannot exceed smallest training bank.')
    print(f'{b:,} joint bins; training sizes {[b*l for l in layers]}; {dim:,} features per sample.')
    print(f'Maximum training feature array: {nmax*dim*4/1024**3:.2f} GiB (disk-backed).')
    if cfg.get('PARALLEL_MODE')!='worker': ctf_atomic_json(out/'config.json',dict(config=cfg,shape=list(shape),pixel_A=pix,bin_count=b,training_sizes=[b*l for l in layers],failure_rule='defocus>5 nm OR astigmatism>3 nm OR orientation>10 deg when true astigmatism>=3 nm'))
    # Metadata included in cache key. Each split has independent deterministic sample draws.
    shared=dict(version='stratified-1',shape=shape,pixel=pix,kV=float(row.kV),Cs_mm=float(row.Cs_mm),
                smooth=cfg['SMOOTH_SIGMA'],downsample=ds,sim_commit=str(globals().get('SIM_COMMIT','unknown')),doses=doses)
    initialized=False
    def simulate(label,dose,rng):
        nonlocal simulator, initialized
        if not initialized:
            if simulator is None:
                raise RuntimeError('Initialize TEM-view first: import temview_kit as tk; tem=tk.connect().')
            simulator.use_preset('generic200'); profile=simulator.profile(); profile['CsUnc']=float(row.Cs_mm)
            simulator.set_profile(profile)
            simulator.set(mode='tem',specimen='au',kV=float(row.kV),corrector=False,fov_nm=w*pix/10,realistic=False)
            initialized=True
        f,a,p=label; simulator.set(defocus_nm=float(f)); simulator.aberrations(A1=(float(a),float(p)))
        raw=np.asarray(simulator.acquire()['image'],dtype=np.float32).copy()
        if raw.shape!=shape: raise ValueError(f'Simulator shape {raw.shape} != {shape}.')
        if dose!=-1:
            raw=np.clip(raw.astype(np.float64),0,None)
            if raw.mean()<=0: raise ValueError('Non-positive simulated intensity.')
            raw=(rng.poisson(raw/raw.mean()*dose)/dose).astype(np.float32)
        return features(raw)
    used=set()
    def bank(split,n,seed):
        train=split=='train'
        ranges=[cfg['DEFOCUS_RANGE'],cfg['VALIDATION_ASTIGMATISM_RANGE'],cfg['ORIENTATION_RANGE']]
        key=dict(shared,split=split,n=n,seed=seed,ranges=[e.tolist() for e in edges] if train else ranges)
        sig=hashlib.sha256(json.dumps(key,sort_keys=True).encode()).hexdigest()[:16]
        folder=out/'banks'/f'{split}_{sig}'; folder.mkdir(parents=True,exist_ok=True)
        mode=cfg.get('PARALLEL_MODE','serial')
        if mode in ('worker','merge'):
            workers=int(cfg['WORKERS']); worker=int(cfg.get('WORKER_ID',0))
            # Independent, fixed-size layer caches survive increases in maximum N.
            blocks=[(l,b) for l in range(n//b)] if train else [(0,n)]
            order=np.concatenate([np.random.default_rng(np.random.SeedSequence([seed,l,991])).permutation(b) for l in range(n//b)]) if train else np.resize(np.arange(len(doses)),n)
            if not train: np.random.default_rng(seed).shuffle(order)
            names=['features.npy','labels.npy','doses.npy','bin_ids.npy']
            def block_path(l,size,wid):
                identity=dict(key); identity['n']=size; identity.update(layer=l,workers=workers,worker=wid)
                hsh=hashlib.sha256(json.dumps(identity,sort_keys=True).encode()).hexdigest()[:20]
                return out/'shards'/f'{split}_{hsh}'
            def arrays(path,size,create=False):
                path.mkdir(parents=True,exist_ok=True)
                specs=[(np.float32,(size,dim)),(np.float64,(size,3)),(np.float64,(size,)),(np.int32,(size,))]
                if create: return [np.lib.format.open_memmap(path/name,mode='w+',dtype=dt,shape=sh) for name,(dt,sh) in zip(names,specs)]
                result=[np.load(path/name,mmap_mode='r+' if mode=='worker' else 'r') for name in names]
                if any(a.shape!=sh or a.dtype!=dt for a,(dt,sh) in zip(result,specs)): raise RuntimeError(f'Invalid array in {path}')
                return result
            def save_progress(path,arrs,count):
                for a in arrs: a.flush()
                ctf_atomic_json(path/'progress.json',dict(completed=count))
            def indices(l,size,wid):
                return l*b+np.arange(wid,size,workers,dtype=np.int64) if train else np.arange(wid,size,workers,dtype=np.int64)
            if mode=='worker':
                for l,size in blocks:
                    ids=indices(l,size,worker); path=block_path(l,size,worker)
                    if not len(ids): continue
                    progress=path/'progress.json'; done=int(json.loads(progress.read_text())['completed']) if progress.exists() else 0
                    if not 0<=done<=len(ids): raise RuntimeError(f'Bad checkpoint: {path}')
                    arrs=arrays(path,len(ids),not progress.exists())
                    for j in range(done):
                        hsh=ctf_digest(arrs[0][j]);
                        if hsh in used: raise RuntimeError(f'Duplicate feature in worker cache {path}')
                        used.add(hsh)
                    for j in tqdm(range(done,len(ids)),initial=done,total=len(ids),desc=f'{split} layer {l+1} worker {worker}'):
                        i=int(ids[j]); bid=int(order[i]) if train else -1
                        if train:
                            fbin,abin,pbin,didx=categories[bid]; bounds=[(e[t],e[t+1]) for e,t in zip(edges,(fbin,abin,pbin))]
                        else: didx=int(order[i]); bounds=ranges
                        dose=doses[didx]
                        for attempt in range(cfg['MAX_DUPLICATE_ATTEMPTS']):
                            rng=np.random.default_rng(np.random.SeedSequence([seed,i,attempt,17])); y=np.array([rng.uniform(*bound) for bound in bounds]); x=simulate(y,dose,rng); hsh=ctf_digest(x)
                            if hsh not in used: break
                        else: raise RuntimeError('Unable to generate unique sample')
                        used.add(hsh)
                        for a,value in zip(arrs,(x,y,dose,bid)): a[j]=value
                        if (j+1)%cfg['CHECKPOINT_EVERY']==0 or j+1==len(ids): save_progress(path,arrs,j+1)
                return None,None,None,None,None
            # Merge is simulator-free. Refuse incomplete shards; validate global duplicates.
            for l,size in blocks:
                for wid in range(workers):
                    ids=indices(l,size,wid)
                    if not len(ids): continue
                    path=block_path(l,size,wid); progress=path/'progress.json'
                    if not progress.exists() or json.loads(progress.read_text())['completed']!=len(ids): raise RuntimeError(f'Incomplete shard {path}')
            progress=folder/'progress.json'
            # Never leave a completed marker on a partially merged bank.
            progress.unlink(missing_ok=True)
            arrs=arrays(folder,n,True)
            for l,size in blocks:
                for wid in range(workers):
                    ids=indices(l,size,wid)
                    if not len(ids): continue
                    src=arrays(block_path(l,size,wid),len(ids))
                    for j,i in enumerate(ids):
                        hsh=ctf_digest(src[0][j])
                        if hsh in used: raise RuntimeError(f'Exact duplicate across shards/splits: {split} row {i}; merge stopped')
                        used.add(hsh)
                    for a,z in zip(arrs,src): a[ids]=z
            for a in arrs: a.flush()
            ctf_atomic_json(progress,dict(completed=n,config=key))
            return *arrs,folder
        progress=folder/'progress.json'; names=['features.npy','labels.npy','doses.npy','bin_ids.npy']
        paths=[folder/p for p in names]
        if progress.exists():
            done=int(json.loads(progress.read_text())['completed'])
            X,Y,D,B=[np.load(p,mmap_mode='r+') for p in paths]
            if not (0<=done<=n and X.shape==(n,dim) and Y.shape==(n,3) and D.shape==B.shape==(n,)):
                raise ValueError(f'Invalid cached bank: {folder}')
        else:
            done=0
            X=np.lib.format.open_memmap(paths[0],mode='w+',dtype=np.float32,shape=(n,dim))
            Y=np.lib.format.open_memmap(paths[1],mode='w+',dtype=np.float64,shape=(n,3))
            D=np.lib.format.open_memmap(paths[2],mode='w+',dtype=np.float64,shape=(n,))
            B=np.lib.format.open_memmap(paths[3],mode='w+',dtype=np.int32,shape=(n,))
        # Check exact feature duplication within and between cached/generated splits.
        for i in range(done):
            hash_=ctf_digest(X[i])
            if hash_ in used: raise ValueError(f'Duplicate cached feature in {folder}, row {i}; remove this cache and rerun.')
            used.add(hash_)
        if train:
            order=np.concatenate([np.random.default_rng(np.random.SeedSequence([seed,layer,991])).permutation(b) for layer in range(n//b)])
        else:
            order=np.resize(np.arange(len(doses)),n); np.random.default_rng(seed).shuffle(order)
        print(f'{split}: {done:,}/{n:,} cached samples; {folder.name}')
        def checkpoint(count):
            for arr in (X,Y,D,B): arr.flush()
            ctf_atomic_json(progress,dict(completed=count,config=key))
        for i in tqdm(range(done,n),total=n,initial=done,desc=f'Generate {split}'):
            if train:
                bid=int(order[i]); fbin,abin,pbin,didx=categories[bid]
                bounds=[(e[j],e[j+1]) for e,j in zip(edges,(fbin,abin,pbin))]
            else:
                bid=-1; didx=int(order[i]); bounds=ranges
            dose=doses[didx]
            for attempt in range(cfg['MAX_DUPLICATE_ATTEMPTS']):
                rng=np.random.default_rng(np.random.SeedSequence([seed,i,attempt,17]))
                y=np.array([rng.uniform(*bound) for bound in bounds])
                x=simulate(y,dose,rng); hash_=ctf_digest(x)
                if hash_ not in used: break
            else: raise RuntimeError(f'Unable to obtain unique feature for {split} sample {i}.')
            used.add(hash_); X[i]=x; Y[i]=y; D[i]=dose; B[i]=bid
            if (i+1)%cfg['CHECKPOINT_EVERY']==0 or i+1==n: checkpoint(i+1)
        return X,Y,D,B,folder
    X,Y,D,B,train_dir=bank('train',nmax,cfg['SEED'])
    V,VY,VD,_,val_dir=bank('validation',cfg['N_VALIDATION'],cfg['VALIDATION_SEED'])
    T,TY,TD,_,test_dir=bank('test',cfg['N_TEST'],cfg['TEST_SEED'])
    if cfg.get('PARALLEL_MODE')=='worker': return dict(output=out)
    # Verify and export exact coverage for every nested reference bank.
    coverage=[]
    for l in layers:
        counts=np.bincount(B[:b*l],minlength=b)
        if not np.all(counts==l): raise AssertionError('Unexpected stratified coverage.')
        for bid,(i,j,p,d) in enumerate(categories):
            coverage.append((b*l,l,bid,edges[0][i],edges[0][i+1],edges[1][j],edges[1][j+1],edges[2][p],edges[2][p+1],doses[d],int(counts[bid])))
    pd.DataFrame(coverage,columns=['N','samples_per_bin','bin_id','defocus_lo','defocus_hi','astigmatism_lo','astigmatism_hi','orientation_lo','orientation_hi','dose','count']).to_csv(out/'training_coverage.csv',index=False)
    pd.DataFrame(Y,columns=['defocus_nm','astigmatism_nm','astigmatism_deg']).assign(dose=D,bin_id=B).to_csv(out/'training_labels.csv',index=False)
    if cfg.get('PARALLEL_MODE')=='merge':
        datasets=out/'datasets'; datasets.mkdir(exist_ok=True)
        inventory=[]
        for l in layers:
            n=b*l; dest=datasets/f'N_{n}'; dest.mkdir(exist_ok=True)
            marker=dest/'dataset.json'; marker.unlink(missing_ok=True)
            for name,src in zip(('features.npy','labels.npy','doses.npy','bin_ids.npy'),(X,Y,D,B)):
                path=dest/name
                if n==nmax:
                    path.unlink(missing_ok=True); path.symlink_to(Path('../../')/train_dir.relative_to(out)/name)
                else:
                    path.unlink(missing_ok=True)
                    a=np.lib.format.open_memmap(path,mode='w+',dtype=src.dtype,shape=(n,*src.shape[1:]))
                    for i in range(0,n,256): a[i:i+256]=src[i:min(i+256,n)]
                    a.flush(); del a
            info=dict(N=n,samples_per_bin=l,training_path=str(dest.relative_to(out)),validation_bank=str(val_dir.relative_to(out)),test_bank=str(test_dir.relative_to(out)))
            ctf_atomic_json(marker,info); inventory.append(info)
        ctf_atomic_json(out/'dataset_inventory.json',inventory)
    if cfg.get('GENERATE_ONLY', False):
        ctf_atomic_json(out/'generated_banks.json', dict(
            train_bank=str(train_dir.relative_to(out)),
            validation_bank=str(val_dir.relative_to(out)),
            test_bank=str(test_dir.relative_to(out)),
            training_sizes=[b*l for l in layers], feature_shape=feature_shape,
            samples=dict(train=nmax,validation=len(V),test=len(T))))
        print('Generation complete. No KNN fitted or evaluated.')
        return dict(output=out,training_bank=train_dir,validation_bank=val_dir,test_bank=test_dir)
    encoded=ctf_encode(Y)
    def make_model(n,k):
        return KNeighborsRegressor(n_neighbors=k,weights='distance',metric='euclidean',algorithm='brute',n_jobs=cfg['N_JOBS']).fit(X[:n],encoded[:n])
    def neighbors(model,q,k):
        chunks=[model.kneighbors(q[i:i+cfg['QUERY_BATCH_SIZE']],n_neighbors=k) for i in range(0,len(q),cfg['QUERY_BATCH_SIZE'])]
        return np.concatenate([a for a,b in chunks]),np.concatenate([b for a,b in chunks])
    def predict(dist,idx,k):
        d=dist[:,:k].astype(np.float64); ii=idx[:,:k]; zero=d==0
        weights=np.divide(1.,d,out=np.zeros_like(d),where=~zero)
        weights=np.where(zero.any(axis=1,keepdims=True),zero,weights)
        weights/=weights.sum(axis=1,keepdims=True)
        return ctf_decode(np.einsum('ij,ijk->ik',weights,encoded[ii]))
    records=[]; vals=[]
    for l in layers:
        n=b*l; model=make_model(n,max(ks)); start=time.monotonic(); dist,idx=neighbors(model,V,max(ks)); elapsed=time.monotonic()-start
        for k in ks:
            frame=ctf_metrics(VY,predict(dist,idx,k),VD,'validation',n,k)
            vals.append(frame); records.append(dict(split='validation',N=n,K=k,samples_per_bin=l,**ctf_summary(frame),neighbor_search_seconds=elapsed))
        print(pd.DataFrame(records).query('N == @n').to_string(index=False))
        del model
    sweep=pd.DataFrame(records); sweep.to_csv(out/'sample_count_sweep.csv',index=False)
    all_val=pd.concat(vals,ignore_index=True); all_val.to_csv(out/'validation_all_settings.csv',index=False)
    best=sweep.sort_values(['mean_score','N','K'],ascending=[False,True,True]).iloc[0]; n,k=int(best.N),int(best.K)
    best_val=all_val[(all_val.N==n)&(all_val.K==k)].copy(); best_val.to_csv(out/'validation_results.csv',index=False)
    model=make_model(n,k); td,ti=neighbors(model,T,k); test=ctf_metrics(TY,predict(td,ti,k),TD,'test',n,k)
    test.to_csv(out/'test_results.csv',index=False)
    pd.DataFrame([dict(split='test',N=n,K=k,**ctf_summary(test))]).to_csv(out/'test_summary.csv',index=False)
    # Report selected-model failures, not duplicate predictions from each sweep setting.
    evaluation=pd.concat([best_val,test],ignore_index=True)
    evaluation[evaluation.failed].to_csv(out/'failed_predictions.csv',index=False)
    for col,bins in [('true_defocus_nm',np.linspace(*cfg['DEFOCUS_RANGE'],6)),('true_astigmatism_nm',[0,3,10,20,30,40]),('true_astigmatism_deg',np.linspace(0,180,7))]:
        evaluation[col+'_bin']=pd.cut(evaluation[col],bins,include_lowest=True)
    for col in ['dose','true_defocus_nm_bin','true_astigmatism_nm_bin','true_astigmatism_deg_bin']:
        pd.DataFrame([dict(split=s,N=n,K=k,**{col:str(g)},**ctf_summary(d)) for (s,g),d in evaluation.groupby(['split',col],observed=True)]).to_csv(out/f'by_{col}.csv',index=False)
    Q=[]
    for _,r in cases.iterrows():
        with np.load(data/r.file) as z: Q.append(features(z['image']))
    Q=np.asarray(Q,dtype=np.float32); qd,qi=neighbors(model,Q,k); p=predict(qd,qi,k)
    predictions=pd.DataFrame(dict(case=cases.case,defocus_nm=p[:,0],astigmatism_nm=p[:,1],astigmatism_deg=p[:,2]))
    predictions.to_csv(out/'predictions_knn_ctf.csv',index=False)
    predictions.assign(specimen='',a_A=np.nan).to_csv(out/'predictions.csv',index=False)
    neighbor_rows=[]
    for i,name in enumerate(cases.case):
        for rank,(dist,j) in enumerate(zip(qd[i],qi[i]),1):
            neighbor_rows.append(dict(case=name,N=n,K=k,rank=rank,bank_index=int(j),distance=dist,defocus_nm=Y[j,0],astigmatism_nm=Y[j,1],astigmatism_deg=Y[j,2],dose=D[j]))
    pd.DataFrame(neighbor_rows).to_csv(out/'nearest_neighbors.csv',index=False)
    ctf_atomic_json(out/'selected_model.json',dict(N=n,K=k,samples_per_bin=n//b,validation_mean_score=float(best.mean_score),test_mean_score=float(test.score.mean()),train_bank=str(train_dir.relative_to(out)),validation_bank=str(val_dir.relative_to(out)),test_bank=str(test_dir.relative_to(out)),feature_shape=feature_shape))
    def save_fig(fig,name):
        fig.tight_layout(); fig.savefig(out/name,dpi=160,bbox_inches='tight')
        if cfg['SHOW_FIGURES']: plt.show()
        plt.close(fig)
    fig,ax=plt.subplots(figsize=(6,3.5))
    for kk,g in sweep.groupby('K'): ax.plot(g.N,g.mean_score,'o-',label=f'Validation K={kk}')
    ax.scatter([n],[test.score.mean()],marker='x',s=80,label=f'Test K={k}'); ax.set(xlabel='Reference samples N',ylabel='Mean CTF score',title='Stratified KNN evaluation'); ax.legend(); save_fig(fig,'score_vs_N.png')
    fig,axes=plt.subplots(1,3,figsize=(10,3.3))
    for ax,c,label in zip(axes,['defocus_nm','astigmatism_nm','astigmatism_deg'],['Defocus (nm)','Astigmatism (nm)','Orientation (deg)']):
        x=test['true_'+c]; y=test['pred_'+c]; ax.scatter(x,y,s=8,alpha=.6); lo=min(x.min(),y.min()); hi=max(x.max(),y.max()); ax.plot([lo,hi],[lo,hi],'k--'); ax.set(xlabel='True '+label,ylabel='Predicted '+label)
    fig.suptitle(f'Independent test | N={n}, K={k}'); save_fig(fig,'test_scatter.png')
    for _,r in test[test.failed].sort_values('score').head(cfg['MAX_FAILED_FIGURES']).iterrows():
        i=int(r.sample_index); shown=min(k,5); fig,axes=plt.subplots(1,shown+1,figsize=(3*(shown+1),3.6),squeeze=False); axes=axes[0]
        axes[0].imshow(T[i].reshape(feature_shape),cmap='gray',vmin=-2,vmax=3); axes[0].set_title(f'Test {i} | dose={TD[i]:g}\nTrue {TY[i,0]:.1f}, {TY[i,1]:.1f}, {TY[i,2]:.1f}')
        for ax,j,d in zip(axes[1:],ti[i,:shown],td[i,:shown]):
            ax.imshow(X[j].reshape(feature_shape),cmap='gray',vmin=-2,vmax=3); ax.set_title(f'd={d:.2f}\n{Y[j,0]:.1f}, {Y[j,1]:.1f}, {Y[j,2]:.1f}')
        for ax in axes: ax.axis('off')
        fig.suptitle(f'FAILED | N={n}, K={k} | score={r.score:.2f} | predicted {r.pred_defocus_nm:.1f}, {r.pred_astigmatism_nm:.1f}, {r.pred_astigmatism_deg:.1f}'); save_fig(fig,f'failed_test_{i:04d}.png')
    print(f'Selected N={n}, K={k} (validation only). Independent test: {ctf_summary(test)}')
    print(f'Results: {out}')
    return dict(output=out,model=model,N=n,K=k,training_bank=train_dir,X=X,Y=Y,sample_doses=D,train_idx=np.arange(n),validation_results=best_val,test_results=test,predictions=predictions,sweep=sweep)


if not globals().get('CTF_KNN_SKIP_RUN',False):
    CTF_KNN_RESULTS=run_stratified_ctf(CTF_KNN_CONFIG,globals().get('tem'))
    CTF_KNN_OUTPUT_PATH=CTF_KNN_RESULTS['output']
