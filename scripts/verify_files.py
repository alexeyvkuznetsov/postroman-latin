"""Verify shipped files and optionally locally supplied corpus and model files."""
import argparse
import csv
import json
from pathlib import Path
from prepare_corpus import sha256, require, read_csv

ROOT = Path(__file__).resolve().parents[1]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--corpus', action='store_true', help='Check combined and individual corpus files.')
    p.add_argument('--models', action='store_true', help='Check all eight representative model files.')
    p.add_argument('--runs', action='store_true', help='Check all forty local training runs.')
    p.add_argument('--xml', action='store_true', help='Check all original local XML snapshots.')
    a = p.parse_args()
    manifest = json.loads((ROOT / 'file_manifest.json').read_text(encoding='utf-8'))
    for r in manifest['files']:
        path = ROOT / r['path']
        require(path.is_file() and path.stat().st_size == r['bytes'] and sha256(path) == r['sha256'], f'Package file mismatch: {r["path"]}')
    print(f'{len(manifest["files"])} package files verified')
    if a.corpus:
        s = json.loads((ROOT / 'data/summary.json').read_text(encoding='utf-8'))
        for f in ('plain','pos'):
            require(sha256(ROOT / 'data' / f'corpus_{f}.txt') == s[f'corpus_{f}_sha256'], f'{f} corpus mismatch')
        rows = read_csv(ROOT / 'data/metadata.csv')
        for r in rows:
            for f in ('plain','pos'):
                require(sha256(ROOT / 'data' / r[f'{f}_file']) == r[f'{f}_sha256'], f'{f} document mismatch: {r["id"]}')
        print(f'2 combined and {2*len(rows)} individual corpus files verified')
    if a.xml:
        rows = read_csv(ROOT / 'data/metadata.csv')
        for r in rows:
            require(sha256(ROOT / 'raw_xml' / (r['id'] + '.xml')) == r['xml_sha256'], f'XML mismatch: {r["id"]}')
        print(f'{len(rows)} XML snapshots verified')
    if a.models:
        for r in read_csv(ROOT / 'results/model_selection.csv'):
            for ext in ('model','vec'):
                require(sha256(ROOT/'models'/r[ext]) == r[f'{ext}_sha256'], f'Model mismatch: {r[ext]}')
        print('8 model files verified')
    if a.runs:
        expected = json.loads((ROOT / 'results/training_manifest.json').read_text(encoding='utf-8'))
        require(json.loads((ROOT / 'runs/manifest.json').read_text(encoding='utf-8')) == expected, 'Run cache manifest mismatch')
        for r in read_csv(ROOT / 'results/training_log.csv'):
            n = f"postroman_{r['format']}_mc{r['min_count']}_seed{r['seed']}.model"
            require(sha256(ROOT/'runs'/n) == r['sha256'], f'Run mismatch: {n}')
            stamp = json.loads((ROOT/'runs'/n).with_suffix('.json').read_text(encoding='utf-8'))
            require(stamp['sha256'] == r['sha256'] and stamp['format'] == r['format'] and stamp['min_count'] == int(r['min_count']) and stamp['seed'] == int(r['seed']), f'Cache metadata mismatch: {n}')
        print('40 training runs and cache metadata verified')


if __name__ == '__main__':
    main()
