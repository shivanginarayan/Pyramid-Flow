"""Matched pipelines, severity curves and denoiser-seed sensitivity."""
import argparse
import json
import subprocess
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from shared import HERE, EXP, classifier_model
sys.path.insert(0,str(EXP/'2d_cnn_classifier'))
from data import CLASSES, metrics


def frozen_classifiers(matched=False):
    classifiers=[]
    for training in ('clean','noisy'):
        for seed in (7,42,123):
            classifiers.append((training,seed,EXP/'cnn_tcn_classifier/runs'/f'{training}_seed{seed}'/'best.pt'))
    if matched:
        for kind in ('pf','flowse','cnn'):
            for seed in (7,42,123):
                classifiers.append((kind,seed,HERE/'classifiers'/f'{kind}_seed{seed}'/'best.pt'))
    return classifiers


def evaluate(dataset,variants,matched=False):
    manifest=pd.read_csv(HERE/f'{dataset}_manifest.csv')
    test=manifest.loc[manifest.split=='test']
    if len(test)!=(159 if dataset=='existing' else 275): raise ValueError('Incomplete test set')
    scores=[]; by_snr=[]; predictions=[]
    for kind,tag,denoiser_seed in variants:
        features=[]
        for row in test.itertuples():
            if kind=='noisy': mel=torch.load(row.tensor_path,map_location='cpu',weights_only=True)['noisy'].float()
            else: mel=torch.from_numpy(np.load(HERE/'outputs'/dataset/tag/f'{row.sample_id:05d}.npy',allow_pickle=False)).float()
            if mel.shape!=(128,259) or not torch.isfinite(mel).all(): raise ValueError('Invalid evaluation feature')
            features.append(mel)
        x=torch.stack(features)[:,None]
        for training,seed,path in frozen_classifiers(matched):
            checkpoint=torch.load(path,map_location='cpu',weights_only=True)
            config=checkpoint['config']
            if config['seed']!=seed or config['classes']!=list(CLASSES): raise ValueError('Classifier provenance mismatch')
            model=classifier_model().cuda().eval(); model.load_state_dict(checkpoint['model'],strict=True)
            predicted=[]
            with torch.inference_mode():
                for offset in range(0,len(x),32):
                    logits=model(x[offset:offset+32].cuda())
                    predicted.extend(CLASSES[i] for i in logits.argmax(1).cpu().tolist())
            record=test[['sample_id','state','snr_db']].copy()
            record['prediction']=predicted
            record['training']=training; record['classifier_seed']=seed
            record['method']=kind; record['denoiser_seed']=denoiser_seed
            predictions.append(record)
            score,_=metrics(record.state.tolist(),predicted)
            meta=dict(training=training,classifier_seed=seed,method=kind,denoiser_seed=denoiser_seed)
            scores.append(dict(**meta,**score))
            for snr,group in record.groupby('snr_db'):
                group_score,_=metrics(group.state.tolist(),group.prediction.tolist())
                by_snr.append(dict(**meta,snr_db=snr,**group_score))
            print(f'{dataset}: {training} classifier seed {seed}, {tag}: {score["accuracy"]:.4f}',flush=True)
            del model
    return pd.DataFrame(scores),pd.DataFrame(by_snr),pd.concat(predictions,ignore_index=True)


def summarize(frame,keys):
    frame=frame.copy(); frame['accuracy_pct']=100*frame.accuracy
    return frame.groupby(keys,dropna=False).agg(runs=('accuracy_pct','size'),accuracy_mean_pct=('accuracy_pct','mean'),
        accuracy_sd_points=('accuracy_pct','std'),macro_f1_mean=('macro_f1','mean'),macro_f1_sd=('macro_f1','std')).reset_index()


def main():
    p=argparse.ArgumentParser(); p.add_argument('--stage',choices=['baseline','main','seeds'],required=True); args=p.parse_args()
    torch.set_num_threads(4)
    out=HERE/'results'; out.mkdir(exist_ok=True)
    variants=[('noisy','noisy',-1)]+[(kind,kind,42) for kind in ('pf','flowse','cnn')]
    if args.stage=='baseline':
        detail,snr,pred=evaluate('existing',[('cnn','cnn',42)])
        detail.to_csv(out/'cnn_baseline_per_seed.csv',index=False)
        summarize(detail,['training','method']).to_csv(out/'cnn_baseline_summary.csv',index=False)
        # Separate processes prevent one model's resident memory from entering
        # another model's GPU memory measurement.
        for kind in ('pf','flowse','cnn'):
            subprocess.run([sys.executable,str(HERE/'benchmark.py'),'--kind',kind],check=True)
        pd.DataFrame([json.loads((out/f'benchmark_{kind}.json').read_text()) for kind in ('pf','flowse','cnn')]).to_csv(out/'resources.csv',index=False)
    elif args.stage=='main':
        detail,snr,pred=evaluate('existing',variants,matched=True)
        detail.to_csv(out/'matched_cross_evaluation.csv',index=False)
        pred.to_csv(out/'matched_predictions.csv',index=False)
        pipeline=detail.loc[detail.training==detail.method]
        pipeline.to_csv(out/'matched_pipeline_per_seed.csv',index=False)
        summarize(pipeline,['training','method']).to_csv(out/'matched_pipeline_summary.csv',index=False)
        summarize(detail,['training','method']).to_csv(out/'matched_cross_summary.csv',index=False)
        detail,snr,pred=evaluate('severity',variants)
        detail.to_csv(out/'severity_per_seed.csv',index=False); pred.to_csv(out/'severity_predictions.csv',index=False)
        snr.to_csv(out/'severity_by_snr_per_seed.csv',index=False)
        curve=summarize(snr,['training','method','snr_db']); curve.to_csv(out/'severity_curve.csv',index=False)
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        fig,axes=plt.subplots(1,2,figsize=(10,4),sharey=True)
        for ax,training in zip(axes,('clean','noisy')):
            for method in ('noisy','cnn','pf','flowse'):
                rows=curve.loc[(curve.training==training)&(curve.method==method)].sort_values('snr_db')
                ax.errorbar(rows.snr_db,rows.accuracy_mean_pct,yerr=rows.accuracy_sd_points,label=method,marker='o',capsize=3)
            ax.set_title(f'{training.capitalize()}-trained CNN–TCN'); ax.set_xlabel('Input SNR (dB)')
            ax.set_ylim(0,102); ax.grid(alpha=.25); ax.legend()
        axes[0].set_ylabel('Classification accuracy (%)')
        fig.suptitle('Mean ± sample SD across classifier seeds; 55 held-out source clips')
        fig.tight_layout(); fig.savefig(out/'severity_curve.png',dpi=200); plt.close(fig)
    else:
        variants=[]
        reconstruction=[]
        for kind in ('pf','flowse'):
            for seed in (7,42,123):
                tag=kind if seed==42 else f'{kind}_seed{seed}'
                variants.append((kind,tag,seed))
                frame=pd.read_csv(HERE/'outputs/existing'/tag/'reconstruction.csv')
                frame=frame.loc[frame.split=='test']
                if len(frame)!=159: raise ValueError('Incomplete denoiser-seed evaluation')
                reconstruction.append(dict(method=kind,seed=seed,n=len(frame),noisy_mse=frame.noisy_mse.mean(),
                    denoised_mse=frame.output_mse.mean(),samples_improved=int((frame.output_mse<frame.noisy_mse).sum())))
        reconstruction=pd.DataFrame(reconstruction)
        reconstruction.to_csv(out/'denoiser_seed_reconstruction.csv',index=False)
        reconstruction.groupby('method').agg(denoiser_seeds=('seed','size'),
            mse_mean=('denoised_mse','mean'),mse_sd=('denoised_mse','std'),
            improved_count_mean=('samples_improved','mean')).reset_index().to_csv(out/'denoiser_seed_reconstruction_summary.csv',index=False)
        detail,snr,pred=evaluate('existing',variants)
        detail.to_csv(out/'denoiser_seed_classification_matrix.csv',index=False)
        pred.to_csv(out/'denoiser_seed_predictions.csv',index=False)
        summarize(detail,['training','method','denoiser_seed']).to_csv(out/'denoiser_seed_classifier_summary.csv',index=False)
        print('Denoiser-seed and classifier-seed axes are separate; do not treat nine scores as independent test sets.',flush=True)


if __name__=='__main__': main()
