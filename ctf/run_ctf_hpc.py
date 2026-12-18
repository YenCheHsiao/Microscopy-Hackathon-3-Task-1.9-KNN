"""Headless launcher for the original stratified CTF pipeline."""
import argparse
import fcntl
import os
from pathlib import Path
import runpy
import subprocess
import sys

p=argparse.ArgumentParser()
p.add_argument('--kit-dir',type=Path,required=True)
p.add_argument('--sim-dir',type=Path,required=True)
p.add_argument('--output-dir',type=Path,required=True)
p.add_argument('--samples-per-bin',type=int,nargs='+',default=[1])
p.add_argument('--n-validation',type=int,default=600)
p.add_argument('--n-test',type=int,default=600)
p.add_argument('--checkpoint-every',type=int,default=100)
p.add_argument('--evaluate',action='store_true',help='Run original KNN evaluation after generation (completed caches reused).')
p.add_argument('--smoke-test',action='store_true',help='Tiny test in a separate output folder; not scientific data.')
p.add_argument('--mode',choices=['worker','merge','serial'],default='serial')
p.add_argument('--workers',type=int,default=8)
p.add_argument('--worker-id',type=int,default=0)
a=p.parse_args()
if not 0<=a.worker_id<a.workers: p.error('Invalid worker index')
if a.evaluate and a.mode!='serial': p.error('Evaluate in serial mode after merge')
kit=a.kit_dir.resolve(); sim=a.sim_dir.resolve(); out=a.output_dir.resolve()
commit=(kit/'TEMVIEW_COMMIT').read_text().strip()
actual=subprocess.check_output(['git','-C',str(sim),'rev-parse','HEAD'],text=True).strip()
expected=subprocess.check_output(['git','-C',str(sim),'rev-parse',commit],text=True).strip()
if actual!=expected: raise RuntimeError(f'TEM-view checkout {actual} differs from pinned {expected}')
os.environ['TEMVIEW_ROOT']=str(sim); os.environ['MPLBACKEND']='Agg'
sys.path.insert(0,str(kit/'kit'))
import temview_kit as tk
cfg=dict(DATA_PATH=str(kit/'challenges'/'03-analysis-ground-truth'/'data'),OUTPUT_DIR=str(out),
    DEFOCUS_RANGE=(-150,-20),ASTIGMATISM_RANGE=(0,42),ORIENTATION_RANGE=(0,180),
    DEFOCUS_STEP=5,ASTIGMATISM_STEP=3,ORIENTATION_STEP=10,VALIDATION_ASTIGMATISM_RANGE=(0,40),
    DOSES=[50,200,1000,None], SAMPLES_PER_BIN_LIST=a.samples_per_bin,K_LIST=[1,3,5,10,20],
    N_VALIDATION=a.n_validation,N_TEST=a.n_test,SEED=42,VALIDATION_SEED=12345,TEST_SEED=54321,
    SMOOTH_SIGMA=1.5,DOWNSAMPLE=2,CHECKPOINT_EVERY=a.checkpoint_every,QUERY_BATCH_SIZE=64,
    N_JOBS=int(os.environ.get('SLURM_CPUS_PER_TASK','1')),SHOW_FIGURES=False,GENERATE_ONLY=not a.evaluate)
cfg.update(PARALLEL_MODE=a.mode,WORKERS=a.workers,WORKER_ID=a.worker_id)
if a.smoke_test:
    out=out/'smoke_test'; cfg.update(OUTPUT_DIR=str(out),DEFOCUS_RANGE=(-60,-55),ASTIGMATISM_RANGE=(0,3),ORIENTATION_RANGE=(0,20),VALIDATION_ASTIGMATISM_RANGE=(0,3),SAMPLES_PER_BIN_LIST=[1],K_LIST=[1],N_VALIDATION=4,N_TEST=4,CHECKPOINT_EVERY=1,GENERATE_ONLY=True)
out.mkdir(parents=True,exist_ok=True)
# Prevent multiple jobs from writing the same memmaps/checkpoints.
with (out/(f'.worker_{a.worker_id}.lock' if a.mode=='worker' else '.generation.lock')).open('a') as lock:
    try: fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    except BlockingIOError: raise RuntimeError(f'Another job is writing {out}')
    # For evaluation from complete caches, no live simulator is needed;
    # lazy connect also avoids an unnecessary process during cache checks.
    class LazyTEM:
        client=None
        def __getattr__(self,name):
            if self.client is None: self.client=tk.connect()
            return getattr(self.client,name)
    tem=LazyTEM()
    print('Simulator commit:',commit,flush=True)
    runpy.run_path(str(Path(__file__).with_name('ctf_knn_stratified_hpc.py')),init_globals={'CTF_KNN_OVERRIDES':cfg,'SIM_COMMIT':commit,'tem':tem})
