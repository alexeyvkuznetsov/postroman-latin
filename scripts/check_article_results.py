"""Check the ciuitas, pontifex and potestas comparisons from archived neighbor lists.
Optionally verify those lists against the trusted original Gensim models.
No training, no writes to the archived reports.
"""
import argparse
import csv
import itertools
import math
import statistics
from collections import defaultdict, Counter
from pathlib import Path
from prepare_corpus import sha256, require, read_csv, norm

ROOT = Path(__file__).resolve().parents[1]
TARGETS = ('ciuitas', 'pontifex', 'potestas')
MODELS = tuple(f'postroman_{f}_mc{m}' for f in ('plain', 'pos') for m in (5, 50))
PERIODS = ('450 BCE–1 BCE', '1–450 CE', '450–900 CE')


def lemma(w):
    return norm(w.rsplit('@', 1)[0])


def jaccard(a, b):
    return len(a & b) / len(a | b)


def close(a, b):
    return math.isclose(float(a), float(b), rel_tol=0, abs_tol=1e-10)


def check(root, verify_models=False, verify_runs=False):
    out = root / 'results' / 'supplementary_article'
    sel = {r['model'].removesuffix('.model'): r for r in read_csv(root / 'results' / 'model_selection.csv')}
    require(set(sel) == set(MODELS), 'Wrong configurations')
    reference = defaultdict(set)
    for r in read_csv(out / 'latinise_table5.csv'):
        require(norm(r['original_word']) == r['normalized_word'], 'Reference normalization mismatch')
        reference[r['lemma'], r['period']].add(r['normalized_word'])
    require(set(reference) == set(itertools.product(TARGETS, PERIODS)) and all(len(x) == 10 for x in reference.values()), 'Invalid reference lists')
    nn = defaultdict(list)
    for r in read_csv(out / 'neighbors.csv'):
        nn[r['model'], r['kind'], int(r['seed']), r['lemma']].append(r)
    keys = {(m, k, s, w) for m in MODELS for w in TARGETS for k, s in [('representative', int(sel[m]['selected_seed']))] + [('run', s) for s in range(1, 11)]}
    require(set(nn) == keys, 'Missing or unexpected neighbor lists')
    lists = {}
    for k, rows in nn.items():
        rows.sort(key=lambda r: int(r['rank']))
        token = k[3] + ('@NN' if '_pos_' in k[0] else '')
        require([int(r['rank']) for r in rows] == list(range(1, 16)), 'Wrong ranks')
        require(all(r['token'] == token and lemma(r['neighbor']) == r['neighbor_lemma'] for r in rows), 'Wrong token mapping')
        lists[k] = [r['neighbor'] for r in rows]
        require(len(set(lists[k])) == 15 and token not in lists[k], 'Invalid neighbors')
    overlaps = {(r['model'], r['kind'], int(r['seed']), r['lemma'], r['period']): r for r in read_csv(out / 'latinise_overlap.csv')}
    require(set(overlaps) == {(*k, p) for k in keys for p in PERIODS}, 'Missing overlaps')
    for k, li in lists.items():
        for p in PERIODS:
            a = {lemma(w) for w in li[:10]}
            b = reference[k[3], p]
            r = overlaps[*k, p]
            require(int(r['common_count']) == len(a & b) and close(r['jaccard'], jaccard(a, b)), f'Overlap mismatch: {k}, {p}')
    summary = {(r['model'], r['lemma'], r['period']): r for r in read_csv(out / 'latinise_overlap_by_seed_summary.csv')}
    stability = {(r['model'], r['lemma'], int(r['topn'])): r for r in read_csv(out / 'target_stability.csv')}
    for m, w in itertools.product(MODELS, TARGETS):
        s = int(sel[m]['selected_seed'])
        require(lists[m, 'representative', s, w] == lists[m, 'run', s, w], 'Representative differs from selected run')
        for p in PERIODS:
            v = [int(overlaps[m, 'run', s, w, p]['common_count']) for s in range(1, 11)]
            r = summary[m, w, p]
            require(int(r['n']) == 10 and close(r['mean'], statistics.mean(v)) and close(r['sd'], statistics.pstdev(v)) and close(r['minimum'], min(v)) and close(r['maximum'], max(v)), 'Overlap summary mismatch')
        for n in (10, 15):
            sets = [set(lists[m, 'run', s, w][:n]) for s in range(1, 11)]
            v = [jaccard(a, b) for a, b in itertools.combinations(sets, 2)]
            r = stability[m, w, n]
            require(int(r['n']) == 45 and int(r['runs']) == 10 and close(r['mean'], statistics.mean(v)) and close(r['sd'], statistics.pstdev(v)), 'Stability summary mismatch')
        print(m, w, 'late overlap mean:', summary[m, w, PERIODS[-1]]['mean'], 'Top-10/15 Jaccard:', *(round(float(stability[m,w,n]['mean']), 4) for n in (10,15)))
    print('All 132 neighbor lists and 396 cross-corpus comparisons checked.')
    if verify_models or verify_runs:
        # Native model files use pickle; load only trusted local files.
        from gensim.models import FastText
        log = {(f"postroman_{r['format']}_mc{r['min_count']}", int(r['seed'])): r for r in read_csv(root / 'results' / 'training_log.csv')}
        for m in MODELS:
            s = int(sel[m]['selected_seed'])
            tasks = []
            if verify_models:
                tasks.append(('representative', s, root / 'models' / sel[m]['model'], sel[m]['model_sha256']))
            if verify_runs:
                tasks.extend(('run', s, root / 'runs' / f'{m}_seed{s}.model', log[m,s]['sha256']) for s in range(1,11))
            for k, s, path, digest in tasks:
                require(sha256(path) == digest, f'Wrong model checksum: {path}')
                model = FastText.load(str(path))
                for w in TARGETS:
                    token = w + ('@NN' if '_pos_' in m else '')
                    actual = model.wv.most_similar(token, topn=15)
                    rows = nn[m,k,s,w]
                    require([x for x,_ in actual] == lists[m,k,s,w] and all(math.isclose(float(v), float(r['cosine']), rel_tol=0, abs_tol=2e-6) for (_,v),r in zip(actual,rows)), f'Neighbor or cosine mismatch: {m}, {s}, {w}')
                del model
                print(path.name, 'verified')
    print('OK')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--verify-models', action='store_true', help='Verify representative .model files and their neighbors.')
    p.add_argument('--verify-runs', action='store_true', help='Verify all 40 local original runs.')
    a = p.parse_args()
    check(ROOT, a.verify_models, a.verify_runs)
