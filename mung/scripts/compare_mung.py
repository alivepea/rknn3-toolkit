"""Compare RK1828 multi-turn results (RESULT lines from run_asr.sh) against the PyTorch reference.

Usage: python scripts/compare_mung.py export/baseline/mung_torch.jsonl w4a16=log1 w8a16=log2 [...]
Per clip and task: LID exact match, ASR/AST character similarity (difflib ratio, punctuation and
case ignored) plus CER for ASR. Also prints timing per variant.
"""
import difflib, json, re, sys, unicodedata

def norm(s):
    s = unicodedata.normalize("NFKC", s).lower()
    return "".join(c for c in s if not unicodedata.category(c).startswith(("P", "Z", "S")))

def sim(a, b):
    return difflib.SequenceMatcher(None, norm(a), norm(b)).ratio()

def cer(ref, hyp):
    r, h = norm(ref), norm(hyp)
    # word-level for spaced languages would be WER; char-level is fine for a relative check
    d = list(range(len(h) + 1))
    for i, rc in enumerate(r, 1):
        prev, d[0] = d[0], i
        for j, hc in enumerate(h, 1):
            prev, d[j] = d[j], min(d[j] + 1, d[j - 1] + 1, prev + (rc != hc))
    return d[len(h)] / max(1, len(r))

def load_results(path):
    out = {}
    for line in open(path, encoding="utf-8", errors="replace"):
        if line.startswith("RESULT\t"):
            d = json.loads(line.split("\t", 1)[1])
            out[d["wav"]] = d
    return out

ref = {json.loads(l)["wav"]: json.loads(l) for l in open(sys.argv[1]) if l.startswith("{")}
variants = [(a.split("=", 1)[0], load_results(a.split("=", 1)[1])) for a in sys.argv[2:]]

summary = {}
for name, res in variants:
    rows = []
    print(f"\n=== {name} vs PyTorch fp32 ===")
    print(f"{'clip':14} {'sec':>5} {'LID':>4} {'ASRsim':>7} {'CER':>6} {'ASTsim':>7} {'RTF':>6}")
    for wav, r in ref.items():
        d = res.get(wav)
        if not d:
            print(f"{wav[:14]:14} missing"); continue
        lid = d["lid"].strip().lower() == r["lid"].strip().lower()
        s_asr, c_asr = sim(r["asr"], d["asr"]), cer(r["asr"], d["asr"])
        s_ast = sim(r["ast"], d["ast"]) if d["target"] == r["target"] else float("nan")
        rows.append((lid, s_asr, c_asr, s_ast, d["rtf"], d["ttft_ms"],
                     sum(d["decode_tok"]) / max(1e-6, sum(d["decode_ms"]) / 1000)))
        print(f"{wav[:14]:14} {d['sec']:5.1f} {'ok' if lid else 'X':>4} {s_asr:7.3f} {c_asr:6.3f} {s_ast:7.3f} {d['rtf']:6.3f}")
        if s_asr < 0.9:
            print(f"    ref: {r['asr']}\n    rk : {d['asr']}")
    n = len(rows)
    if n:
        m = lambda i: sum(x[i] for x in rows) / n
        summary[name] = dict(n=n, lid_acc=m(0), asr_sim=m(1), asr_cer=m(2), ast_sim=m(3), rtf=m(4), ttft_ms=m(5), decode_tps=m(6))

print("\n=== summary (mean over clips) ===")
print(f"{'variant':8} {'n':>2} {'LIDacc':>6} {'ASRsim':>7} {'CER':>6} {'ASTsim':>7} {'RTF':>6} {'TTFTms':>7} {'dec t/s':>7}")
for k, v in summary.items():
    print(f"{k:8} {v['n']:2d} {v['lid_acc']:6.2f} {v['asr_sim']:7.3f} {v['asr_cer']:6.3f} {v['ast_sim']:7.3f} "
          f"{v['rtf']:6.3f} {v['ttft_ms']:7.0f} {v['decode_tps']:7.1f}")
