"""PyTorch reference for mung's multi-turn LID -> ASR -> AST protocol (same as utlive gateway.ts).

One conversation per clip; the audio is only in turn 1:
  system  You are a helpful assistant.                  (chat template default)
  user    <audio> + LID_PROMPT          -> assistant <lang>..</lang>
  user    ASR_PROMPT                    -> assistant <text>..</text>
  user    Translate the speech to {T}.. -> assistant <translation>..</translation>
Greedy, repetition_penalty 1.05, max_new_tokens = min(512, 128 + ceil(32 * seconds)).
AST target: English if LID says Chinese, else Chinese.

Options (same as the board demo, applying to the clips after them):
  --src=<code|Name|auto>  known language: the LID turn is written in as <lang>Name</lang>
  --tgt=<code|Name|auto>  AST target (--target=X is kept as an alias)
  --glossary=a,b          "Names and terms: a, b." first in the context (<= 200 chars)
  --history=<sentence>    append to the context history (--history= clears)
  --session/--no-session  append each clip's ASR to the history, remember the first detected language
Turn 1 text: "<context>{glossary line} {newest history}</context>\n" + LID_PROMPT (<= 1024 chars).

Usage: python scripts/baseline_mung.py [options] wav [options] wav... > export/baseline/mung_torch.jsonl
"""
import json, math, os, re, sys, time, warnings
warnings.filterwarnings("ignore")
import torch
from qwen_asr import Qwen3ASRModel
from qwen_asr.inference.utils import normalize_audios

LID_PROMPT = "Detect the language of the speech in the audio, only respond in the following format: <lang>language</lang>."
ASR_PROMPT = "Transcribe the speech to text, only respond in the following format: <text>text</text>."
def ast_prompt(t): return f"Translate the speech to {t}, only respond in the following format: <translation>text</translation>."

MUNG_LANGUAGES = {"en": "English", "zh": "Chinese", "es": "Spanish", "fr": "French", "pt": "Portuguese",
    "ru": "Russian", "id": "Indonesian", "de": "German", "ja": "Japanese", "vi": "Vietnamese", "ko": "Korean",
    "it": "Italian", "yue": "Cantonese", "ms": "Malay", "ar": "Arabic", "hi": "Hindi", "th": "Thai",
    "tr": "Turkish", "pl": "Polish", "nl": "Dutch", "uk": "Ukrainian", "cs": "Czech", "sv": "Swedish",
    "el": "Greek", "ro": "Romanian", "hu": "Hungarian", "da": "Danish", "fi": "Finnish", "he": "Hebrew",
    "fa": "Persian"}

def lang_name(tag):
    t = tag.lower()
    return MUNG_LANGUAGES.get(re.split(r"[-_]", t)[0]) or next((n for n in MUNG_LANGUAGES.values() if n.lower() == t), None)

def build_context(glossary, history, total=1024, gloss_max=200):
    out, left, terms = [], total, ""
    for t in glossary:
        nxt = f"{terms}, {t}" if terms else t
        if len(nxt) > gloss_max: break
        terms = nxt
    if terms:
        out.append(f"Names and terms: {terms}.")
        left -= len(out[0]) + 1
    recent = []
    for h in reversed(history):
        if len(h) + 1 > left: break
        recent.insert(0, h)
        left -= len(h) + 1
    out += recent
    return f"<context>{' '.join(out)}</context>\n" if out else ""

def tag(raw, name):
    m = re.search(rf"<{name}>([\s\S]*?)</{name}>", raw)
    return (m.group(1) if m else re.sub(r"</?\w+>", "", raw)).strip()

show_prompt = "--show_prompt" in sys.argv

model_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "model")
m = Qwen3ASRModel.from_pretrained(model_dir, dtype=getattr(torch, os.environ.get("DTYPE", "float32")),
                                  device_map="cpu", max_inference_batch_size=1)
proc, model = m.processor, m.model

def gen(msgs, wav, max_new):
    prompt = proc.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False)
    if show_prompt:
        print(repr(prompt), file=sys.stderr)
    inp = proc(text=[prompt], audio=[wav], return_tensors="pt", padding=True).to(model.dtype)
    out = model.generate(**inp, max_new_tokens=max_new, do_sample=False, repetition_penalty=1.05)
    ids = out.sequences[0, inp["input_ids"].shape[1]:]
    return proc.decode(ids, skip_special_tokens=True, clean_up_tokenization_spaces=False), len(ids)

def known(v):
    if v.lower() in ("", "auto"): return None
    n = lang_name(v)
    if not n: sys.exit(f"unsupported language: {v}")
    return n

src = tgt = None
glossary, history, session = [], [], False
for arg in sys.argv[1:]:
    if arg.startswith("--"):
        key, _, val = arg[2:].partition("=")
        if key == "src": src = known(val)
        elif key in ("tgt", "target"): tgt = known(val)
        elif key == "glossary": glossary = [t.strip() for t in val.split(",") if t.strip()]
        elif key == "history": history = history + [val] if val else []
        elif key == "session": session = True
        elif key == "no-session": session = False
        elif key == "show_prompt": pass
        else: sys.exit(f"unknown option: {arg}")
        continue
    w, target = arg, tgt
    if ":" in arg and not arg.rsplit(":", 1)[1].endswith(".wav"):
        w, t = arg.rsplit(":", 1)
        target = known(t)
    wav = normalize_audios(w)[0]
    max_new = min(512, 128 + math.ceil(32 * len(wav) / 16000))
    t0 = time.time()
    context = build_context(glossary, history)
    msgs = [{"role": "user", "content": [{"type": "audio", "audio": ""}, {"type": "text", "text": context + LID_PROMPT}]}]
    lid_known = src is not None
    lid_raw = f"<lang>{src}</lang>" if lid_known else gen(msgs, wav, max_new)[0]
    msgs += [{"role": "assistant", "content": lid_raw}, {"role": "user", "content": ASR_PROMPT}]
    asr_raw, _ = gen(msgs, wav, max_new)
    lang = tag(lid_raw, "lang")
    if session and src is None and lang_name(lang): src = lang_name(lang)
    target = target or ("English" if lang.lower().startswith("chinese") else "Chinese")
    msgs += [{"role": "assistant", "content": asr_raw}, {"role": "user", "content": ast_prompt(target)}]
    ast_raw, _ = gen(msgs, wav, max_new)
    asr = tag(asr_raw, "text")
    if session and asr: history.append(asr)
    print(json.dumps({"wav": os.path.basename(w), "lid": lang, "lid_known": lid_known, "context": context,
                      "asr": asr, "target": target, "ast": tag(ast_raw, "translation"),
                      "raw": [lid_raw, asr_raw, ast_raw], "sec": round(time.time() - t0, 2)},
                     ensure_ascii=False), flush=True)
