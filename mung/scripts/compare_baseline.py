"""Compare RK1828 demo output (export/baseline/rk1828_run.log) with PyTorch baseline."""
import json, re, difflib
base = {j['wav']: j for j in map(json.loads, open('export/baseline/torch_baseline.jsonl'))}
log = open('export/baseline/rk1828_run.log', encoding='utf-8', errors='replace').read()
rows = []
for b in log.split('==================== ')[1:]:
    name = b.split('\n', 1)[0].replace('wav/', '')
    m = re.search(r'language res: (.*?)\n\n-+(Finished|Max new token reached|Stop)', b, re.S)
    g = lambda p: (lambda x: float(x.group(1)) if x else None)(re.search(p, b))
    text = m.group(1).strip() if m else 'ERROR'
    t = base[name]['text']
    rows.append(dict(wav=name, dur=g(r'Audio Duration = ([\d.]+)'), rtf=g(r'RTF = ([\d.]+)'),
                     ttft_ms=g(r'TTFT \(include encoder\) = ([\d.]+)'), end=m.group(2) if m else None,
                     sim=round(difflib.SequenceMatcher(None, t, text).ratio(), 3),
                     torch=t, rk1828=text))
json.dump(rows, open('export/baseline/rk1828_results.json', 'w'), ensure_ascii=False, indent=1)
for r in rows:
    print(f"## {r['wav'][:44]}  dur={r['dur']}s rtf={r['rtf']} ttft={r['ttft_ms']}ms sim={r['sim']} end={r['end']}")
    print('  torch :', r['torch'][:150]); print('  rk1828:', r['rk1828'][:150])
print('mean sim', round(sum(r['sim'] for r in rows) / len(rows), 3))
