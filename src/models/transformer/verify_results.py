"""Verify four finished artifacts against Dev predictions; never evaluate Test."""
import json
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
import numpy as np
import pandas as pd
from src.models.transformer.common import ROOT, OUT, FIG, IDS, L2I, hashes, metrics, save


def main():
    current = hashes()
    results = []
    for alias in IDS:
        for task in ['overall', 'aspect']:
            r = json.loads((OUT / f'{alias}_{task}_metrics.json').read_text())
            assert current == r['preserved_hashes'], 'Protected inputs changed'
            assert r['test_evaluated'] is False and r['reload_identical'] is True
            assert len(r['history']) == 3
            best = max(r['history'], key=lambda x: x['metrics']['macro_f1'])
            assert r['best_epoch'] == best['epoch']
            checkpoint = ROOT / r['checkpoint']
            config = json.loads((checkpoint / 'config.json').read_text())
            assert config['label2id'] == L2I
            assert (checkpoint / 'model.safetensors').stat().st_size > 0
            dev = pd.read_csv(ROOT / f'data/model/{task}_sentiment_dev.csv')
            pred = np.load(checkpoint.parent / 'dev_predictions.npy', allow_pickle=False)
            target = 'sentiment' if task == 'overall' else 'aspect_sentiment'
            assert metrics(dev[target], pred) == r['metrics']
            assert (FIG / f'{alias}_{task}_confusion_matrix.png').stat().st_size > 0
            if task == 'aspect':
                assert sum(a['support'] for a in r['aspect_metrics']) == len(dev)
                assert len(r['aspect_metrics']) == dev.aspect.nunique()
            results.append({'model': alias, 'task': task, 'verified_dev_rows': len(dev)})
    for task in ['overall', 'aspect']:
        assert (FIG / f'{task}_model_comparison.png').stat().st_size > 0
    save(OUT / 'artifact_verification.json', {'passed': True, 'experiments': results,
         'protected_file_count': len(current), 'test_evaluated': False})
    print('PASS: four checkpoints, six figures, Dev metrics, preserved inputs, Test unevaluated')


if __name__ == '__main__':
    main()
