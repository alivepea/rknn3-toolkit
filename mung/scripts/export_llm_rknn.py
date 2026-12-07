"""mung LLM ONNX -> RKNN (based on rknn3-model-zoo examples/Qwen3_ASR/python/llm/export_rknn.py).

Adds CLI knobs for weight quantization and KV-cache settings so variants can be compared.
Run with the Linux x86_64 rknn3-toolkit (the macOS arm64 1.2.0 wheel corrupts PagedAttention
constants), e.g. via scripts/convert_linux_x86.sh.
"""
import pickle
from argparse import ArgumentParser

from rknn.api import RKNN, DEFAULT_RKNN_LLM_CONFIG

p = ArgumentParser()
p.add_argument("--onnx_path", default="llm.onnx")
p.add_argument("--config", default="llm.config.pkl")
p.add_argument("--rknn_path", default="llm.rknn")
p.add_argument("--platform", default="rk1820")
p.add_argument("--dtype", default="w4a16", help="w4a16 | w6a16 | w8a16 | w16a16")
p.add_argument("--method", default="group32", help="layer | channel | group{32..256}")
p.add_argument("--ctx", type=int, default=1024 * 8, help="kvcache_buffer_len / max_position_embeddings")
p.add_argument("--kv_dtype", default="Int4_to_F16", help="'Int4_to_F16' (GroupQuant) or 'F16'")
args = p.parse_args()

cfg = DEFAULT_RKNN_LLM_CONFIG.copy()
cfg['keep_one_logit'][0]['output_name'] = "output"
cfg['keep_one_logit'][0]['axis'] = 1
cfg["vocab"] = []
att = cfg['attention_config'][0]
att['kvcache_buffer_len'] = args.ctx
att['max_position_embeddings'] = args.ctx
if args.kv_dtype != 'F16':
    att['kvcache_store_method'] = 'GroupQuant'
    att['kvcache_dtype'] = args.kv_dtype
    att['kvcache_group_size'] = 16
    att['kvcache_residual_depth'] = 64
print(cfg)

hidden = pickle.load(open(args.config, "rb"))['hidden_size']
dynamic_input = [[[1, 1, hidden], [1, 1], [1, 1, 1]], [[1, 128, hidden], [1, 128], [1, 1, 128]]]

rknn = RKNN(verbose=True)
rknn.config(target_platform=args.platform, dynamic_input=dynamic_input,
            quantized_dtype=args.dtype, quantized_algorithm='normal', quantized_method=args.method,
            llm_config=cfg)
assert rknn.load_llm(model=args.onnx_path, config=args.config) == 0, "load_llm failed"
assert rknn.build(do_quantization=args.dtype != 'w16a16') == 0, "build failed"
assert rknn.export_rknn(args.rknn_path) == 0, "export failed"
rknn.release()
print("done", args.rknn_path)
