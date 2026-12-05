"""Reconstruct the documented 450–800 CE corpus from exact LTA XML snapshots.
Standard library only. Never changes metadata, rules, XML or existing corpus files.
"""
import argparse
import ast
import csv
import hashlib
import json
import tempfile
from collections import Counter, defaultdict
from pathlib import Path
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parents[1]
EXCLUDED = {"note", "head", "foreign", "app", "rdg", "figure", "titlePage"}
WORDS = {"w", "word", "token", "tok"}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sha256(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def read_csv(path):
    with path.open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def norm(w):
    return w.casefold().replace('v', 'u').replace('j', 'i')


def xml_token(value):
    if not value:
        return None
    try:
        a = ast.literal_eval(value)
    except (ValueError, SyntaxError, TypeError, RecursionError):
        return None
    if not isinstance(a, list) or any(not isinstance(x, dict) or not isinstance(x.get('name'), str) or not x['name'] for x in a):
        return None
    names = {x['name'] for x in a}
    if len(names) != 1:
        return None
    w, sep, pos = next(iter(names)).rpartition('@')
    if not sep or not w.isalpha() or not pos.isalpha():
        return None
    token = norm(w) + '@' + pos.upper()
    if token in {'numeral@NUM', 'propername@NE'} or token.rsplit('@', 1)[0] == 'personalname':
        return None
    return token


def extract(path, rules, corrections):
    """Preserve sequence boundaries and apply corrections by XML path and position."""
    stack, sent, lines = [], [], []
    seen_rules, seen_corrections = set(), set()

    def flush():
        if sent:
            lines.append(' '.join(sent) + '\n')
            sent.clear()

    for ev, e in ET.iterparse(path, events=('start', 'end')):
        t = e.tag.rsplit('}', 1)[-1]
        if ev == 'start':
            par = stack[-1] if stack else None
            if par:
                par['children'][t] += 1
                ix = par['children'][t]
            else:
                ix = 1
            loc = (par['loc'] + '/' if par else '') + f'{t}[{ix}]'
            flags = (par['flags'] if par else frozenset()) | ({t} if t in EXCLUDED | {'teiHeader', 'body', 's'} else set())
            if loc in rules:
                seen_rules.add(loc)
            rule = par['rule'] if par and par['rule'] else loc if loc in rules else ''
            stack.append(dict(e=e, t=t, children=Counter(), loc=loc, flags=flags, rule=rule))
            if t == 's' and 'body' in flags and not rule and not flags.intersection(EXCLUDED | {'teiHeader'}):
                flush()
            if loc in rules:
                flush()
            continue
        frame = stack[-1]
        flags, rule, loc = frame['flags'], frame['rule'], frame['loc']
        if t in WORDS and 'body' in flags and not flags.intersection(EXCLUDED | {'teiHeader'}) and not rule:
            token = xml_token(e.get('lemma', ''))
            if token:
                if 's' not in flags:
                    flush()
                if loc in corrections:
                    r = corrections[loc]
                    form = ' '.join(''.join(e.itertext()).split())
                    require(token == r['old_token'] and form == r['surface_form'], f'{path.name}: correction source mismatch at {loc}')
                    require(int(r['document_line']) == len(lines) + 1 and int(r['token_position']) == len(sent) + 1,
                            f'{path.name}: correction position mismatch at {loc}')
                    token = r['new_token']
                    seen_corrections.add(loc)
                sent.append(token)
                if 's' not in flags:
                    flush()
        if t == 's' and 'body' in flags and not rule and not flags.intersection(EXCLUDED | {'teiHeader'}):
            flush()
        stack.pop()
        if stack:
            if not any(x['t'] in WORDS for x in stack):
                stack[-1]['e'].remove(e)
                e.clear()
        else:
            e.clear()
    flush()
    require(seen_rules == set(rules), f'{path.name}: unmatched section rules: {set(rules) - seen_rules}')
    require(seen_corrections == set(corrections), f'{path.name}: unmatched correction paths')
    return lines


def stats(counts, n):
    return dict(tokens=sum(counts.values()), sequences=n, vocabulary=len(counts),
                **{f'vocab_min{k}': sum(v >= k for v in counts.values()) for k in (5, 10, 50)})


def build(root, xml_roots, out, check_only=False):
    data = root / 'data'
    expected = json.loads((data / 'summary.json').read_text(encoding='utf-8'))
    require(expected['period'] == '450–800 CE', 'Wrong corpus period')
    rows = read_csv(data / 'metadata.csv')
    ids = {r['id'] for r in rows}
    require(len(ids) == len(rows) == expected['documents'], 'Duplicate or missing document IDs')
    rule_rows = read_csv(root / 'docs' / 'section_rules.csv')
    rules = defaultdict(set)
    for r in rule_rows:
        require(r['decision'] in {'include', 'exclude'}, 'Unknown section rule')
        if r['decision'] == 'exclude' and r['id'] in ids:
            rules[r['id']].add(r['section'])
    cp = root / 'docs' / 'lemma_corrections.csv'
    require(sha256(cp) == expected['lemma_corrections']['sha256'], 'Wrong correction table checksum')
    corrections = defaultdict(dict)
    cr = read_csv(cp)
    by_id = {r['id']: r for r in rows}
    for r in cr:
        require(r['id'] in ids and r['xml_sha256'] == by_id[r['id']]['xml_sha256'], 'Invalid correction provenance')
        require(r['xml_path'] not in corrections[r['id']], 'Duplicate correction path')
        corrections[r['id']][r['xml_path']] = r
    require(len(cr) == expected['lemma_corrections']['count'] and len(corrections) == expected['lemma_corrections']['documents'], 'Wrong correction counts')
    paths = defaultdict(list)
    for directory in xml_roots:
        require(directory.is_dir(), f'XML directory not found: {directory}')
        for p in directory.rglob('*.xml'):
            if p.stem in ids:
                paths[p.stem].append(p)
    # Check every source before attempting reconstruction. No substitute editions.
    selected, missing = {}, []
    for r in rows:
        matches = [p for p in sorted(set(paths[r['id']])) if sha256(p) == r['xml_sha256']]
        if matches:
            selected[r['id']] = matches[0]
        else:
            missing.append(r['id'])
    if missing:
        raise ValueError(f'{len(missing)} missing or changed XML snapshots. First IDs: {missing[:20]}. See data/metadata.csv for source URLs and required SHA-256.')
    out = out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    names = ['texts', 'corpus_pos.txt', 'corpus_plain.txt']
    if not check_only:
        require(not any((out / n).exists() for n in names), 'Output corpus already exists. Use --check-only or a new --output directory.')
    with tempfile.TemporaryDirectory(prefix='.corpus-check-', dir=out) as tmp:
        stage = Path(tmp)
        forms = ('pos', 'plain')
        counts = {f: Counter() for f in forms}
        hashes = {f: set() for f in forms}
        for f in forms:
            (stage / 'texts' / f).mkdir(parents=True)
        n = 0
        with (stage / 'corpus_pos.txt').open('wb') as pos, (stage / 'corpus_plain.txt').open('wb') as plain:
            streams = {'pos': pos, 'plain': plain}
            # Metadata row order is the corpus order; first/last_line verify it.
            for i, r in enumerate(rows, 1):
                ident = r['id']
                require(Path(ident).name == ident and '/' not in ident and '\\' not in ident, 'Unsafe document ID')
                lines = extract(selected[ident], rules[ident], corrections.get(ident, {}))
                tokens = [line.split() for line in lines]
                require(len(lines) == int(r['sequences']) and sum(map(len, tokens)) == int(r['tokens']), f'{ident}: counts differ')
                require(int(r['first_line']) == n + 1 and int(r['last_line']) == n + len(lines), f'{ident}: line range differs')
                n += len(lines)
                for f in forms:
                    t = tokens if f == 'pos' else [[w.rsplit('@', 1)[0] for w in seq] for seq in tokens]
                    b = ''.join(' '.join(seq) + '\n' for seq in t).encode('utf-8')
                    digest = hashlib.sha256(b).hexdigest()
                    require(digest == r[f'{f}_sha256'], f'{ident}: {f} document checksum differs')
                    require(r[f'{f}_file'] == f'texts/{f}/{ident}.txt', 'Unexpected output path')
                    require(digest not in hashes[f], f'{ident}: duplicate {f} text')
                    hashes[f].add(digest)
                    (stage / r[f'{f}_file']).write_bytes(b)
                    streams[f].write(b)
                    for seq in t:
                        counts[f].update(seq)
                if i % 100 == 0 or i == len(rows):
                    print(f'{i}/{len(rows)} documents verified', flush=True)
        for f in forms:
            require(stats(counts[f], n) == expected['formats'][f], f'{f}: final statistics differ')
            require(sha256(stage / f'corpus_{f}.txt') == expected[f'corpus_{f}_sha256'], f'{f}: final checksum differs')
            v = read_csv(data / f'vocabulary_{f}.csv')
            require(len(v) == len(counts[f]) and {r['token']: int(r['count']) for r in v} == counts[f], f'{f}: vocabulary differs')
        if not check_only:
            moved = []
            try:
                for name in names:
                    require(not (out / name).exists(), f'Output appeared during build: {name}')
                    (stage / name).rename(out / name)
                    moved.append(name)
            except Exception:
                for name in reversed(moved):
                    (out / name).rename(stage / name)
                raise
    print('All document and corpus hashes, line ranges and vocabularies match.')
    print('Check only; corpus not installed.' if check_only else f'Corpus written to {out}')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--xml-root', type=Path, action='append', required=True, help='Directory with original XML files; repeat as needed.')
    p.add_argument('--output', type=Path, default=ROOT / 'data', help='New output directory, default data/.')
    p.add_argument('--check-only', action='store_true', help='Verify reconstruction without installing corpus files.')
    a = p.parse_args()
    build(ROOT, a.xml_root, a.output, a.check_only)


if __name__ == '__main__':
    main()
