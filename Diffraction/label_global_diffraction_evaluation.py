"""Annotate an existing global_diffraction_knn_v2 run. No fitting or simulation."""
from pathlib import Path
import json
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from docx import Document
from docx.shared import Inches, Pt
from docx.oxml import OxmlElement


def label_diffraction_evaluation(run_dir, show=True):
    run = Path(run_dir).resolve()
    cfg = json.loads((run/'config.json').read_text())['config']
    best = json.loads((run/'selected_model.json').read_text())
    n, k = int(best['N']), int(best['K'])
    v = pd.read_csv(run/'validation_all_settings.csv', keep_default_na=False)
    t = pd.read_csv(run/'test_results.csv', keep_default_na=False)
    assert set(v['split']) == {'validation'} and set(t['split']) == {'test'}
    assert set(zip(t.N,t.K)) == {(n,k)}, 'Test records do not match selected model'
    for df in (v,t):
        if df.duplicated(['split','N','K','sample_id']).any(): raise ValueError('Duplicate evaluation records')
        for col in ('correct_specimen','failed'):
            if df[col].dtype != bool:
                vals=df[col].astype(str).str.lower().map({'true':True,'false':False,'1':True,'0':False})
                if vals.isna().any(): raise ValueError(f'Invalid boolean column {col}')
                df[col]=vals.astype(bool)
    rows = pd.concat([v,t],ignore_index=True)
    rows['selected_model'] = (rows.N==n)&(rows.K==k)
    rows['evaluation_seed'] = rows['split'].map({'validation':cfg['VALIDATION_SEED'],'test':cfg['TEST_SEED']})
    rows['training_seed'] = cfg['SEED']
    rows['scale_min'], rows['scale_max'] = cfg['LATTICE_SCALE_RANGE']
    for field in ('CAMERA_WEIGHT','DOSE_WEIGHT','SMOOTH_SIGMA','DOWNSAMPLE','FAILURE_TOLERANCE','FULL_CAMERA_DOSE_GRID'):
        rows[field.lower()] = cfg[field]
    rows['source_run'] = run.name
    # Each model setting is evaluated separately; never pool repeated validation targets over N/K.
    context=['source_run','split','N','K','selected_model','evaluation_seed','training_seed','scale_min','scale_max','camera_weight','dose_weight','smooth_sigma','downsample','failure_tolerance','full_camera_dose_grid']
    def summarize(extra=()):
        result=[]
        for key,g in rows.groupby(context+list(extra),sort=False,dropna=False):
            result.append(dict(zip(context+list(extra),key),samples=len(g), specimen_accuracy_pct=100*g.correct_specimen.mean(), lattice_MAE_A=g.lattice_error_A.mean(),correct_specimen_MAE_A=g.loc[g.correct_specimen,'lattice_error_A'].mean(),mean_score=g.score.mean(),failure_rate_pct=100*g.failed.mean()))
        return pd.DataFrame(result)
    out=run/'labeled_evaluation'; out.mkdir(exist_ok=True)
    summary=summarize(); summary.to_csv(out/'evaluation_by_model_and_split.csv',index=False)
    rows.to_csv(out/'evaluation_per_sample.csv',index=False)
    rows[rows.failed].to_csv(out/'failed_predictions_all_evaluated_settings.csv',index=False)
    groups={ 'specimen':['true_specimen'], 'dose':['dose'], 'camera':['camera_length_mm'], 'setting_group':['setting_group'], 'camera_dose':['camera_length_mm','dose'], 'specimen_camera_dose':['true_specimen','camera_length_mm','dose'] }
    tables={name:summarize(cols) for name,cols in groups.items()}
    for name,df in tables.items(): df.to_csv(out/f'evaluation_by_{name}.csv',index=False)
    metrics=['samples','specimen_accuracy_pct','lattice_MAE_A','mean_score','failure_rate_pct']
    compact=['split','N','K']+metrics
    print('Source run:',run,'\nLattice scale:',cfg['LATTICE_SCALE_RANGE'],'\nSelected N,K:',n,k)
    print(summary[compact].to_string(index=False))
    print('\nOnly validation was used for selection. Test results are available only for the selected model.')
    tag=f"Scale {cfg['LATTICE_SCALE_RANGE']} | camera penalty {cfg['CAMERA_WEIGHT']} | dose penalty {cfg['DOSE_WEIGHT']}"
    figures=[]
    def save(fig,name):
        p=out/name; fig.tight_layout(); fig.savefig(p,dpi=180,bbox_inches='tight'); figures.append(p)
        if show: plt.show()
        plt.close(fig)
    for metric,ylabel in [('mean_score','Mean score / 100'),('lattice_MAE_A','Lattice MAE (Å)'),('specimen_accuracy_pct','Specimen accuracy (%)')]:
        fig,ax=plt.subplots(figsize=(8,4.6))
        for kk,g in summary[summary.split=='validation'].groupby('K'):
            g=g.sort_values('N'); ax.plot(g.N,g[metric],marker='o',label=f'Validation, K={kk}')
        g=summary[summary.split=='test']; ax.scatter(g.N,g[metric],marker='*',s=150,zorder=5,label=f'Independent test, N={n}, K={k}')
        ns=sorted(v.N.unique()); ax.set_xscale('log'); ax.set_xticks(ns,[str(x) for x in ns]); ax.set(xlabel='Training reference bank size N',ylabel=ylabel,title=f'Validation ({v.sample_id.nunique()} samples/model) and test ({len(t)} samples)')
        ax.grid(alpha=.2); ax.legend(fontsize=8); fig.suptitle(tag,fontsize=10); save(fig,f'{metric}_by_model_split.png')
    doc=Document(); sec=doc.sections[0]; sec.page_width=Inches(11.7); sec.page_height=Inches(8.3); sec.top_margin=sec.bottom_margin=Inches(.6); sec.left_margin=sec.right_margin=Inches(.65)
    doc.styles['Normal'].font.name='Arial'; doc.styles['Normal'].font.size=Pt(10)
    def table(df):
        tab=doc.add_table(rows=1,cols=len(df.columns)); tab.style='Light Shading Accent 1'
        for cell,col in zip(tab.rows[0].cells,df.columns): cell.text=str(col).replace('_',' ')
        tab.rows[0]._tr.get_or_add_trPr().append(OxmlElement('w:tblHeader'))
        for vals in df.itertuples(index=False,name=None):
            row=tab.add_row(); row._tr.get_or_add_trPr().append(OxmlElement('w:cantSplit'))
            for cell,value in zip(row.cells,vals):
                cell.text='' if pd.isna(value) else f'{value:.6f}' if isinstance(value,(float,np.floating)) else str(value)
                for p in cell.paragraphs:
                    p.paragraph_format.space_after=Pt(2)
                    for r in p.runs: r.font.size=Pt(9)
        doc.add_paragraph()
    doc.add_heading('Global diffraction KNN | Labeled evaluation',0)
    doc.add_paragraph(f'Source: {run}. Results reconstructed from saved predictions and the saved run configuration, without fitting or simulation.')
    doc.add_paragraph(f'Validation: {v.sample_id.nunique()} independent synthetic targets shared by all candidate N/K settings. Independent test: {len(t)} targets, evaluated only at validation-selected N={n}, K={k}. N counts training reference samples; K counts neighbors. No scores are available for hidden challenge labels. Shared simulator templates imply in-distribution evaluation.')
    table(pd.DataFrame([(key,str(cfg[key])) for key in ('N_SAMPLES_LIST','K_LIST','N_VALIDATION','N_TEST','SEED','VALIDATION_SEED','TEST_SEED','LATTICE_SCALE_RANGE','CAMERA_WEIGHT','DOSE_WEIGHT','SMOOTH_SIGMA','DOWNSAMPLE','FULL_CAMERA_DOSE_GRID','FAILURE_TOLERANCE')],columns=['Run parameter','Saved value']))
    doc.add_page_break(); doc.add_heading(f'Selected global model | N={n}, K={k}',1); table(summary[summary.selected_model][compact])
    doc.add_heading('All evaluated model settings and data splits',1); table(summary[compact])
    for name,df in tables.items():
        # Full all-model subgroup results are CSVs; report uses selected model only to remain readable.
        doc.add_page_break(); doc.add_heading(f'Selected model by {name.replace("_"," ")} | N={n}, K={k}',1)
        table(df[df.selected_model][['split']+groups[name]+metrics])
    for p in figures:
        doc.add_page_break(); doc.add_heading(p.stem.replace('_',' '),1); doc.add_picture(str(p),width=Inches(8.1))
    doc.add_paragraph('All detailed subgroup CSVs contain explicit split, N, K, generation settings and seeds. The original submission predictions and report are unchanged.')
    report=out/'Global_Diffraction_KNN_Labeled_Report.docx'; doc.save(report)
    print('\nLabeled output:',out,'\nReport:',report)
    return report

if not globals().get('LABEL_DIFF_SKIP_RUN',False):
    if 'DIFF_RUN_DIR' in globals():
        _run_dir=DIFF_RUN_DIR
    elif 'GLOBAL_DIFF_OUTPUT_PATH' in globals():
        _run_dir=GLOBAL_DIFF_OUTPUT_PATH
    else:
        _run_dir='/content/Global_Diffraction_KNN_Results_v2'
    LABELED_DIFF_REPORT_PATH=label_diffraction_evaluation(_run_dir,show=globals().get('LABEL_DIFF_SHOW_FIGURES',True))
