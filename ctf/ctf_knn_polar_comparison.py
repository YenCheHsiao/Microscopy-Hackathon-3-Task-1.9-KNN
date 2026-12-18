#!/usr/bin/env python3
"""Read-only postprocessing of the existing HPC CTF banks: M1 vs hybrid M4."""
import argparse, json, time, runpy, os
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.ndimage import map_coordinates, gaussian_filter
from scipy.fft import rfft, irfft
from sklearn.neighbors import KNeighborsRegressor
from tqdm import tqdm
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from docx import Document
from docx.shared import Inches, Pt

PRED=['pred_defocus_nm','pred_astigmatism_nm','pred_astigmatism_deg']
TRUE=['true_defocus_nm','true_astigmatism_nm','true_astigmatism_deg']

def weights(d):
    z=d==0
    w=np.divide(1.,d,out=np.zeros_like(d,dtype=np.float64),where=~z)
    w=np.where(z.any(axis=1,keepdims=True),z,w)
    return w/w.sum(axis=1,keepdims=True)

def polar_coordinates(shape,raw_shape,ds,pixel,nr,nt):
    # Original FFT shift center, not geometric image center.
    cy,cx=np.array(raw_shape)//2/ds
    r=np.linspace(.025,.50,nr)/(ds/(raw_shape[0]*pixel))
    rx=np.linspace(.025,.50,nr)/(ds/(raw_shape[1]*pixel))
    t=np.arange(nt)*np.pi/nt
    dy=r[:,None]*np.sin(t); dx=rx[:,None]*np.cos(t)
    return np.array([cy+dy,cx+dx]),np.array([cy-dy,cx-dx])

def polar(x,shape,coords):
    out=np.empty((len(x),*coords[0].shape[1:]),np.float32)
    for i,row in enumerate(x):
        a=row.reshape(shape)
        out[i]=(map_coordinates(a,coords[0],order=1,mode='constant',cval=0,prefilter=False)+map_coordinates(a,coords[1],order=1,mode='constant',cval=0,prefilter=False))/2
    return out

def fft_polar(p):
    return rfft(p,axis=-1).transpose(2,0,1).copy(), np.einsum('ijk,ijk->i',p,p)

def align_block(qf,qn,bf,bn,nt):
    # corr[s] = dot(query, roll(reference,s)); s in [0,nt).
    cross=qf @ bf.conj().transpose(0,2,1)
    corr=irfft(cross,n=nt,axis=0)
    shift=corr.argmax(axis=0)
    peak=np.take_along_axis(corr,shift[None],axis=0)[0]
    d2=np.maximum(qn[:,None]+bn[None,:]-2*peak,0.)
    return d2,shift

def keep_top(d,i,s,k):
    ix=np.argpartition(d,k-1,axis=1)[:,:k]
    dd=np.take_along_axis(d,ix,axis=1)
    ix=np.take_along_axis(ix,np.argsort(dd,axis=1,kind='stable'),axis=1)
    return tuple(np.take_along_axis(x,ix,axis=1) for x in (d,i,s))

def search(X,Q,sizes,k,shape,coords,nt,block,qbatch,cache,split):
    """Exact all-bank/all-shift search. Prefixes reuse search results."""
    cache.mkdir(exist_ok=True,parents=True)
    qf,qn=fft_polar(polar(Q,shape,coords))
    nq=len(Q); d=np.full((nq,k),np.inf,np.float32); idx=np.full((nq,k),-1,np.int64); shifts=np.zeros((nq,k),np.int32)
    start=0; elapsed=0.; results={}
    for n in sorted(sizes):
        f=cache/f'{split}_N{n}.npz'
        if f.exists():
            with np.load(f) as z:
                d,idx,shifts=z['d2'],z['idx'],z['shift']; elapsed=float(z['seconds'])
            if d.shape!=(nq,k) or (idx<0).any() or (idx>=n).any(): raise ValueError(f'Invalid cache {f}')
            start=n; results[n]=(np.sqrt(d),idx.copy(),shifts.copy(),elapsed); continue
        partial=cache/f'{split}_N{n}_partial.npz'
        if partial.exists():
            with np.load(partial) as z:
                d,idx,shifts=z['d2'],z['idx'],z['shift']; elapsed=float(z['seconds']); start=int(z['next_index'])
            if d.shape!=(nq,k) or not 0<=start<=n: raise ValueError(f'Invalid partial cache {partial}')
        t=time.monotonic()
        for j in tqdm(range(start,n,block),desc=f'{split}: exact polar search to N={n}',mininterval=15):
            end=min(j+block,n); bf,bn=fft_polar(polar(X[j:end],shape,coords))
            for qi in range(0,nq,qbatch):
                sl=slice(qi,min(qi+qbatch,nq)); dd,ss=align_block(qf[:,sl],qn[sl],bf,bn,nt)
                ii=np.broadcast_to(np.arange(j,end),(len(dd),end-j))
                d[sl],idx[sl],shifts[sl]=keep_top(np.concatenate([d[sl],dd],1),np.concatenate([idx[sl],ii],1),np.concatenate([shifts[sl],ss],1),k)
            if (j//block)%10==0 or end==n:
                tmp=partial.with_suffix('.tmp.npz'); np.savez(tmp,d2=d,idx=idx,shift=shifts,seconds=elapsed+time.monotonic()-t,next_index=end); tmp.replace(partial)
        elapsed+=time.monotonic()-t; start=n
        if (idx<0).any(): raise ValueError('Too few references')
        tmp=f.with_suffix('.tmp.npz'); np.savez(tmp,d2=d,idx=idx,shift=shifts,seconds=elapsed); tmp.replace(f); partial.unlink(missing_ok=True)
        results[n]=(np.sqrt(d),idx.copy(),shifts.copy(),elapsed)
    return results

def angles(neighbors,Y,k,nt,sign):
    d,ix,s,_=neighbors; ix=ix[:,:k]; w=weights(d[:,:k])
    phi=(Y[ix,2]+sign*s[:,:k]*180/nt)%180
    # Same amplitude-weighted doubled-angle representation as original M1.
    v=np.sum(w*Y[ix,1]*np.exp(2j*np.deg2rad(phi)),axis=1)
    return np.rad2deg(np.angle(v))/2%180

def main():
    p=argparse.ArgumentParser(); p.add_argument('--run-dir',type=Path,required=True); p.add_argument('--angular-step',type=float,default=1); p.add_argument('--radial-bins',type=int,default=56); p.add_argument('--block',type=int,default=512); p.add_argument('--query-batch',type=int,default=8); p.add_argument('--n-jobs',type=int,default=int(os.environ.get('SLURM_CPUS_PER_TASK','1'))); p.add_argument('--original-script',type=Path,default=Path(__file__).with_name('ctf_knn_stratified_hpc.py')); a=p.parse_args()
    nt=round(180/a.angular_step)
    if nt<2 or not np.isclose(nt*a.angular_step,180) or min(a.radial_bins,a.block,a.query_batch)<1: p.error('Invalid angular/radial/block settings')
    root=a.run_dir.resolve(); config=json.loads((root/'config.json').read_text()); inv=json.loads((root/'generated_banks.json').read_text()); cfg=config['config']; base=runpy.run_path(str(a.original_script),init_globals={'CTF_KNN_SKIP_RUN':True}); metrics=base['ctf_metrics']; encode=base['ctf_encode']; decode=base['ctf_decode']; summary=base['ctf_summary']
    def bank(key):
        folder=root/inv[key]; return tuple(np.load(folder/f'{name}.npy',mmap_mode='r') for name in ('features','labels','doses'))
    X,Y,D=bank('train_bank'); V,VY,VD=bank('validation_bank'); T,TY,TD=bank('test_bank')
    m1v=pd.read_csv(root/'validation_all_settings.csv'); m1t=pd.read_csv(root/'test_results.csv'); old=json.loads((root/'selected_model.json').read_text()); sweep=pd.read_csv(root/'sample_count_sweep.csv')
    sizes=sorted(map(int,m1v.N.unique())); ks=sorted(map(int,m1v.K.unique())); kmax=max(ks)
    if max(sizes)>len(X) or min(sizes)<kmax: raise ValueError('Incompatible reference sizes')
    shape=tuple(inv['feature_shape']); coords=polar_coordinates(shape,config['shape'],cfg['DOWNSAMPLE'],config['pixel_A'],a.radial_bins,nt)
    out=root/f'M1_M4_comparison_angle{a.angular_step:g}_radial{a.radial_bins}'; out.mkdir(exist_ok=True)
    # Bind caches to immutable source bank identities and file metadata.
    identity=dict(angular_bins=nt,radial_bins=a.radial_bins,sizes=sizes,kmax=kmax,config=config,banks=inv,files={})
    for key in ('train_bank','validation_bank','test_bank'):
        for name in ('features','labels','doses'):
            f=root/inv[key]/f'{name}.npy'; st=f.stat(); identity['files'][str(f)]=[st.st_size,st.st_mtime_ns]
    identity=json.loads(json.dumps(identity)); marker=out/'alignment_config.json'
    if marker.exists() and json.loads(marker.read_text())!=identity: raise RuntimeError('Source or settings changed; move old comparison directory before rerun.')
    marker.write_text(json.dumps(identity,indent=2))
    def check(frame,truth,dose):
        frame=frame.sort_values('sample_index').reset_index(drop=True)
        if not np.array_equal(frame.sample_index,np.arange(len(truth))) or not np.allclose(frame[TRUE],truth) or not np.allclose(frame.dose,dose): raise ValueError('M1 predictions do not match saved split')
        return frame
    def cart(Q,truth,dose,n,k,split):
        t=time.monotonic(); encoded=encode(Y[:n]); model=KNeighborsRegressor(n_neighbors=k,weights='distance',metric='euclidean',algorithm='brute',n_jobs=a.n_jobs).fit(X[:n],encoded)
        pp=[]
        for j in range(0,len(Q),64):
            d,i=model.kneighbors(Q[j:j+64]); pp.append(decode(np.einsum('ij,ijk->ik',weights(d),encoded[i])))
        return (np.concatenate(pp) if truth is None else metrics(truth,np.concatenate(pp),dose,split,n,k)),time.monotonic()-t
    def hybrid(frame,truth,dose,neighbors,n,k,sign,split):
        pred=frame[PRED].to_numpy(copy=True); pred[:,2]=angles(neighbors,Y,k,nt,sign)
        return metrics(truth,pred,dose,split,n,k)
    def stat(frame,method,seconds,role,sign=None):
        return dict(method=method,role=role,split=frame.split.iloc[0],N=int(frame.N.iloc[0]),K=int(frame.K.iloc[0]),**summary(frame),orientation_MAE_A_ge_3_deg=frame.loc[frame.true_astigmatism_nm>=3,'orientation_error_deg'].mean(),neighbor_search_seconds=seconds,angle_sign=sign)
    val_search=search(X,V,sizes,kmax,shape,coords,nt,a.block,a.query_batch,out/'cache','validation')
    # Determine image-coordinate/physical-angle sign using validation only, never test.
    trials=[]; frames={}; m1frames={}; rows=[]
    for (n,k),f in m1v.groupby(['N','K']):
        n,k=int(n),int(k); f=check(f,VY,VD); m1frames[n,k]=f
        sec=float(sweep.loc[(sweep.N==n)&(sweep.K==k),'neighbor_search_seconds'].iloc[0]); rows.append(stat(f,'M1',sec,'validation sweep'))
        for sign in (1,-1):
            h=hybrid(f,VY,VD,val_search[n],n,k,sign,'validation'); frames[n,k,sign]=h
            trials.append(stat(h,'M4',val_search[n][3],'validation sweep',sign))
    trials=pd.DataFrame(trials); trials.to_csv(out/'orientation_sign_validation.csv',index=False)
    chosen=trials.sort_values(['mean_score','N','K','angle_sign'],ascending=[False,True,True,False]).iloc[0]; n,k,sign=int(chosen.N),int(chosen.K),int(chosen.angle_sign)
    rows+=trials[trials.angle_sign==sign].to_dict('records'); table=pd.DataFrame(rows); table.to_csv(out/'validation_comparison.csv',index=False)
    detail=pd.concat([f.assign(method='M1') for f in m1frames.values()]+[f.assign(method='M4',angle_sign=sign) for (nn,kk,sg),f in frames.items() if sg==sign],ignore_index=True); detail.to_csv(out/'validation_per_sample.csv',index=False)
    n1,k1=int(old['N']),int(old['K']); m1t=check(m1t,TY,TD)
    if not ((m1t.N==n1)&(m1t.K==k1)).all(): raise ValueError('M1 selected test mismatch')
    if (n,k)==(n1,k1): matched=m1t; cartsec=np.nan
    else: matched,cartsec=cart(T,TY,TD,n,k,'test')
    ts=search(X,T,[n],kmax,shape,coords,nt,a.block,a.query_batch,out/'cache','test')[n]
    ht=hybrid(matched,TY,TD,ts,n,k,sign,'test')
    testrows=[stat(m1t,'M1',np.nan,'selected model'),stat(ht,'M4',ts[3],'selected model',sign),stat(matched,'M1',cartsec,'matched M4 N,K')]
    testtable=pd.DataFrame(testrows); testtable.to_csv(out/'test_comparison.csv',index=False)
    per=pd.concat([m1t.assign(method='M1',role='selected model'),matched.assign(method='M1',role='matched M4 N,K'),ht.assign(method='M4',role='selected model',angle_sign=sign)],ignore_index=True); per.to_csv(out/'test_per_sample.csv',index=False); per[per.failed].to_csv(out/'failed_test_predictions.csv',index=False)
    for col,edges in [('true_defocus_nm',np.linspace(*cfg['DEFOCUS_RANGE'],6)),('true_astigmatism_nm',[0,3,10,20,30,40]),('true_astigmatism_deg',np.linspace(0,180,7))]: per[col+'_bin']=pd.cut(per[col],edges,include_lowest=True)
    for col in ['dose','true_defocus_nm_bin','true_astigmatism_nm_bin','true_astigmatism_deg_bin']:
        pd.DataFrame([dict(group=str(g),**stat(f,m,np.nan,r)) for (m,r,g),f in per.groupby(['method','role',col],observed=True)]).to_csv(out/f'test_by_{col}.csv',index=False)
    # Generate M4 challenge predictions with selected N,K, without touching M1 or submission.
    data=Path(cfg['DATA_PATH']); cases=pd.read_csv(data/'cases.csv'); cases=cases[cases.part=='ctf'].sort_values('case'); Q=[]; rawshape=tuple(config['shape']); pix=config['pixel_A']; ds=cfg['DOWNSAMPLE']; fy=np.fft.fftshift(np.fft.fftfreq(rawshape[0],d=pix)); fx=np.fft.fftshift(np.fft.fftfreq(rawshape[1],d=pix)); rad=np.hypot(fy[:,None],fx[None,:]); mask=(rad>=.025)&(rad<=.50)
    for r in cases.itertuples():
        with np.load(data/r.file) as z: im=np.asarray(z['image'],np.float32)
        sp=gaussian_filter(np.log1p(np.abs(np.fft.fftshift(np.fft.fft2(im-im.mean())))**2),cfg['SMOOTH_SIGMA']); sp=(sp-sp[mask].mean())/(sp[mask].std()+1e-8); sp[~mask]=0; Q.append(sp[::ds,::ds].ravel())
    Q=np.asarray(Q,np.float32)
    if (n,k)==(n1,k1):
        pred=pd.read_csv(root/'predictions_knn_ctf.csv').set_index('case').loc[cases.case].reset_index()
    else:
        cp,_=cart(Q,None,None,n,k,'challenge'); pred=pd.DataFrame(dict(case=cases.case.to_numpy(),defocus_nm=cp[:,0],astigmatism_nm=cp[:,1],astigmatism_deg=cp[:,2]))
    qs=search(X,Q,[n],kmax,shape,coords,nt,a.block,a.query_batch,out/'cache','challenge')[n]; pred['astigmatism_deg']=angles(qs,Y,k,nt,sign); pred.to_csv(out/'predictions_knn_ctf_M4.csv',index=False); pred.assign(specimen='',a_A=np.nan).to_csv(out/'predictions_M4.csv',index=False)
    selection=dict(M1=dict(N=n1,K=k1),M4=dict(N=n,K=k,angle_sign=sign),selection_metric='mean official CTF score on validation only',angular_step=a.angular_step,radial_bins=a.radial_bins); (out/'selected_models.json').write_text(json.dumps(selection,indent=2))
    for metric,label in [('mean_score','Official CTF score'),('orientation_MAE_deg','Orientation MAE (degrees)')]:
        fig,ax=plt.subplots(figsize=(7,4));
        for (m,kk),g in table.groupby(['method','K']): ax.plot(g.N,g[metric],marker='o',label=f'{m} K={kk}',linestyle='-' if m=='M1' else '--')
        ax.set(xlabel='Training reference samples N',ylabel=label,title='Independent validation: M1 vs M4'); ax.legend(ncol=2,fontsize=7); fig.tight_layout(); fig.savefig(out/f'{metric}_validation.png',dpi=160); plt.close(fig)
    doc=Document(); doc.add_heading('CTF comparison: Cartesian vs hybrid polar KNN',0); doc.add_paragraph(f'Original run: {root}. Same saved training, validation and test samples; no simulations. M4 retains Cartesian defocus and magnitude at matched N,K. All angular shifts searched at {a.angular_step:g} degrees; {a.radial_bins} radial bins. Angle sign {sign:+d} selected on validation to resolve simulator/image coordinate convention.'); doc.add_paragraph('Official score: 100 exp(−(ef/5)²−(eA/3)²) × [1−γ+γ exp(−(eφ/10)²)], γ=min(1,Atrue/3). Failure is the original analysis tolerance rule, not an official binary score.');
    def addtable(df):
        cols=['method','role','N','K','mean_score','orientation_MAE_deg','defocus_MAE_nm','astigmatism_MAE_nm','failure_rate_pct']; t=doc.add_table(rows=1,cols=len(cols)); t.style='Light Shading Accent 1'; headers=['Method','Role','N','K','Score','Angle MAE','Defocus MAE','Magnitude MAE','Fail %'];
        for c,h in zip(t.rows[0].cells,headers): c.text=h
        for rr in df[cols].itertuples(index=False,name=None):
            for c,v in zip(t.add_row().cells,rr): c.text=f'{v:.3f}' if isinstance(v,float) else str(v)
        for row in t.rows:
            for c in row.cells:
                for para in c.paragraphs:
                    for run in para.runs: run.font.size=Pt(8)
    doc.add_heading('Independent test (selected and matched settings)',1); addtable(testtable); doc.add_paragraph('Matched M1 versus M4 uses identical defocus and magnitude predictions. Selected-model rows may use different N,K. M4 search time is the extra polar processing cost; original M1 test time was not saved.'); doc.add_heading('Validation sweep',1); doc.add_picture(str(out/'mean_score_validation.png'),width=Inches(6)); doc.add_picture(str(out/'orientation_MAE_deg_validation.png'),width=Inches(6)); doc.add_paragraph('Full validation sweep, paired predictions, timing and grouped failure analysis are in the accompanying CSV files.'); doc.save(out/'CTF_M1_M4_Comparison.docx')
    print(testtable.to_string(index=False)); print('Results:',out)

if __name__=='__main__': main()
