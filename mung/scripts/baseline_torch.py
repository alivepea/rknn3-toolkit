"""PyTorch baseline transcription of mung on host (for comparison with RK1828 output)."""
import sys, os, json, time, warnings
warnings.filterwarnings("ignore")
import torch
from qwen_asr import Qwen3ASRModel

model_dir = os.path.join(os.path.dirname(__file__), "..", "model")
wavs = sys.argv[1:]
m = Qwen3ASRModel.from_pretrained(model_dir, dtype=getattr(torch, os.environ.get("DTYPE","float32")), device_map="cpu",
                                  max_inference_batch_size=1, max_new_tokens=512)
for w in wavs:
    t = time.time()
    r = m.transcribe(audio=[w], language=[None], return_time_stamps=False)[0]
    print(json.dumps({"wav": os.path.basename(w), "language": r.language, "text": r.text,
                      "sec": round(time.time() - t, 2)}, ensure_ascii=False), flush=True)
