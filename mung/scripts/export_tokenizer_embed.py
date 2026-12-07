"""Export llm.tokenizer.gguf and llm.embed.bin for the board demo.

The zoo's export_llm.py fetches the tokenizer from the hub ("Qwen/Qwen3-0.6B"); mung's own tokenizer
(with its audio special tokens) is used instead: copy it next to a minimal Qwen3 config so
convert_hf_to_gguf.py --vocab-only accepts it. The fp16 embedding table is read straight from the
safetensors shards.

Usage: python scripts/export_tokenizer_embed.py   (writes export/llm.tokenizer.gguf, export/llm.embed.bin)
"""
import json, os, shutil, sys
from safetensors import safe_open

MUNG = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL, EXPORT = os.path.join(MUNG, "model"), os.path.join(MUNG, "export")
sys.path.insert(0, os.path.join(MUNG, "rknn3-model-zoo"))
from py_utils.export_llm_helper import export_tokenizer, export_embed_weight

tok = os.path.join(EXPORT, "tok_mung")
os.makedirs(tok, exist_ok=True)
for f in ("tokenizer.json", "tokenizer_config.json"):
    shutil.copy(os.path.join(MODEL, f), tok)
c = json.load(open(os.path.join(MODEL, "config.json")))["thinker_config"]["text_config"]
keys = ["vocab_size", "hidden_size", "intermediate_size", "num_hidden_layers", "num_attention_heads",
        "num_key_value_heads", "head_dim", "max_position_embeddings", "rms_norm_eps", "rope_theta",
        "tie_word_embeddings", "hidden_act", "attention_bias"]
cfg = {k: c[k] for k in keys}
cfg.update(architectures=["Qwen3ForCausalLM"], model_type="qwen3", bos_token_id=151643,
           eos_token_id=151645, torch_dtype="bfloat16")
json.dump(cfg, open(os.path.join(tok, "config.json"), "w"), indent=2)
export_tokenizer(tok, os.path.join(EXPORT, "llm.tokenizer.gguf"))

key = "thinker.model.embed_tokens.weight"
shard = json.load(open(os.path.join(MODEL, "model.safetensors.index.json")))["weight_map"][key]
with safe_open(os.path.join(MODEL, shard), "pt") as f:
    w = f.get_tensor(key)
print(key, tuple(w.shape), w.dtype)
export_embed_weight(w, os.path.join(EXPORT, "llm.embed.bin"))
