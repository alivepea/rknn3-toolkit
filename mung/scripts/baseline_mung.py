"""PyTorch reference for mung's multi-turn LID -> ASR -> AST protocol (same as utlive gateway.ts).

One conversation per clip; the audio is only in turn 1:
  system  You are a helpful assistant.                  (chat template default)
  user    <audio> + LID_PROMPT          -> assistant <lang>..</lang>
  user    ASR_PROMPT                    -> assistant <text>..</text>
  user    Translate the speech to {T}.. -> assistant <translation>..</translation>
Greedy, repetition_penalty 1.05, max_new_tokens = min(512, 128 + ceil(32 * seconds)).
AST target: English if LID says Chinese, else Chinese (override with --target).

Usage: python scripts/baseline_mung.py [--target X] wav... > export/baseline/mung_torch.jsonl
"""
import argparse, json, math, os, re, sys, time, warnings
warnings.filterwarnings("ignore")
import torch
from qwen_asr import Qwen3ASRModel
from qwen_asr.inference.utils import normalize_audios

LID_PROMPT = "Detect the language of the speech in the audio, only respond in the following format: <lang>language</lang>."
ASR_PROMPT = "Transcribe the speech to text, only respond in the following format: <text>text</text>."
def ast_prompt(t): return f"Translate the speech to {t}, only respond in the following format: <translation>text</translation>."

def tag(raw, name):
    m = re.search(rf"<{name}>([\s\S]*?)</{name}>", raw)
    return (m.group(1) if m else re.sub(r"</?\w+>", "", raw)).strip()

ap = argparse.ArgumentParser()
ap.add_argument("--target", default=None)
ap.add_argument("--show_prompt", action="store_true")
ap.add_argument("wavs", nargs="+")
a = ap.parse_args()

model_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "model")
m = Qwen3ASRModel.from_pretrained(model_dir, dtype=getattr(torch, os.environ.get("DTYPE", "float32")),
                                  device_map="cpu", max_inference_batch_size=1)
proc, model = m.processor, m.model

def gen(msgs, wav, max_new):
    prompt = proc.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False)
    if a.show_prompt:
        print(repr(prompt), file=sys.stderr)
    inp = proc(text=[prompt], audio=[wav], return_tensors="pt", padding=True).to(model.dtype)
    out = model.generate(**inp, max_new_tokens=max_new, do_sample=False, repetition_penalty=1.05)
    ids = out.sequences[0, inp["input_ids"].shape[1]:]
    return proc.decode(ids, skip_special_tokens=True, clean_up_tokenization_spaces=False), len(ids)

for w in a.wavs:
    wav = normalize_audios(w)[0]
    max_new = min(512, 128 + math.ceil(32 * len(wav) / 16000))
    t0 = time.time()
    msgs = [{"role": "user", "content": [{"type": "audio", "audio": ""}, {"type": "text", "text": LID_PROMPT}]}]
    lid_raw, _ = gen(msgs, wav, max_new)
    msgs += [{"role": "assistant", "content": lid_raw}, {"role": "user", "content": ASR_PROMPT}]
    asr_raw, _ = gen(msgs, wav, max_new)
    lang = tag(lid_raw, "lang")
    target = a.target or ("English" if lang.lower().startswith("chinese") else "Chinese")
    msgs += [{"role": "assistant", "content": asr_raw}, {"role": "user", "content": ast_prompt(target)}]
    ast_raw, _ = gen(msgs, wav, max_new)
    print(json.dumps({"wav": os.path.basename(w), "lid": lang, "asr": tag(asr_raw, "text"),
                      "target": target, "ast": tag(ast_raw, "translation"),
                      "raw": [lid_raw, asr_raw, ast_raw], "sec": round(time.time() - t0, 2)},
                     ensure_ascii=False), flush=True)
