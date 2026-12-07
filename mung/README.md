# mung on RK3588 + RK1828

把 mung 语音模型部署到 RK1828 协处理器（经 PCIe 挂在 RK3588 上），在 RK3588 上用 C++ 程序完成 **语种识别（LID）→ 语音识别（ASR）→ 语音翻译（AST）**。

- 模型结构与 Qwen3-ASR-1.7B 相同：24 层音频编码器（d_model 1024）+ 28 层 Qwen3 LLM（hidden 2048，vocab 151936）。
- **调用方式与官方 qwen-asr 不同**：mung 采用多轮对话，每轮一个任务，音频只在第一轮出现（协议见下文，参考 `utlive/services/live/src/mung/gateway.ts`）。
- SDK：RKNN3 **V1.2.0**（PC 端 rknn3-toolkit、板端固件与 librknn3_api 均为 1.2.0）。

---

## 1. 目录结构

```
mung/
├── model/                  # HF 权重 + tokenizer/processor 配置（见 §3.1 的兼容性补丁；权重和 tokenizer.json 不入库）
├── cpp/                    # 板端 C++ 程序（由 zoo Qwen3_ASR/cpp 改出，新增 mung_main.cc → rknn_mung_demo_mt）
├── scripts/                # 本项目脚本（见 §7）
├── export/                 # 导出产物（git 忽略）
│   ├── encoder.onnx(.data), llm.onnx(.data), llm.config.pkl
│   ├── llm.tokenizer.gguf, llm.embed.bin
│   ├── linux/              # Linux x86_64 toolkit 转出的 encoder.rknn/.weight、llm.rknn/.weight（w4a16）
│   ├── linux_w8a16/        # llm.rknn/.weight（w8a16）
│   └── baseline/           # PyTorch 参考输出、板端日志、对比结果
├── rknn3-model-zoo/        # model zoo V1.2.0 稀疏检出（git 忽略）
│   └── examples/mung/      # data/ 复制自 examples/Qwen3_ASR；cpp -> ../../../cpp（符号链接）
├── Qwen3-ASR/              # QwenLM/Qwen3-ASR 源码（pip -e 安装，提供 qwen_asr）
├── firmware/               # rknn3_rk182x_m2_v1.2.0_installer_arm64.tgz
└── .venv/                  # uv 创建的 Python 3.12 环境
```

板端目录（下文 `$BOARD` 为板子的 SSH 地址 `user@host`，`$SSH_PORT` 为端口；脚本从同名环境变量读取）：

```
/userdata/mung/zoo/                                   # zoo 构建目录（build-linux.sh、3rdparty、utils、examples/mung）
/userdata/mung/zoo/install/rk3588_linux_aarch64/rknn_mung_demo/
    rknn_mung_demo_mt                                 # 多轮 LID/ASR/AST 程序（本项目新增）
    rknn_mung_demo, rknn_mung_demo_online             # zoo 原版单轮 / 流式程序（不带 mung 任务提示）
    lib/  mel_128_filters.txt
/userdata/mung/models/common/   encoder.rknn encoder.weight llm.tokenizer.gguf llm.embed.bin
/userdata/mung/models/w4a16/    llm.rknn llm.weight
/userdata/mung/models/w8a16/    llm.rknn llm.weight
/userdata/mung/wav/             测试音频
```

> ⚠️ zoo 的 `build-linux.sh` 每次编译前会 `rm -rf install/<platform>`。**不要把模型、音频放在 install 目录下**，因此模型放在 `/userdata/mung/models`。

---

## 2. 环境准备（Mac）

```bash
cd mung
git clone --depth 1 https://github.com/QwenLM/Qwen3-ASR.git Qwen3-ASR
uv venv .venv -p 3.12 && source .venv/bin/activate
uv pip install ../rknn3-toolkit/packages/rknn3_toolkit-1.2.0-cp312-cp312-macosx_13_0_arm64.whl \
               -r ../rknn3-toolkit/packages/requirements_cp312-1.2.0.txt
uv pip install -e ./Qwen3-ASR "torch==2.10.0" onnxscript modelscope   # qwen-asr 锁定 transformers==4.57.6
```

model zoo 只需稀疏检出 V1.2.0（commit `7f8c7d8`）的 `examples/Qwen3_ASR`、`py_utils`、`3rdparty`、`utils`、`datasets/ASR`、`build-linux.sh`。然后建立 `examples/mung`（CMake 依赖 `../../../3rdparty` 的相对路径，所以程序必须位于 zoo 目录树内）：

```bash
mkdir -p rknn3-model-zoo/examples/mung
cp -r rknn3-model-zoo/examples/Qwen3_ASR/data rknn3-model-zoo/examples/mung/
ln -s ../../../cpp rknn3-model-zoo/examples/mung/cpp
```

Git 中不包含的文件：`model/*.safetensors`、`model/tokenizer.json`（随权重一起下载）、`export/`、`firmware/`、`.venv/`、`rknn3-model-zoo/`、`Qwen3-ASR/`。

LLM 的 RKNN 转换需要 **Linux x86_64** toolkit（见 §3.3），Mac 上用 OrbStack/Docker（`linux/amd64`，Rosetta）运行；OrbStack 内存需调到 ≥ 48 GB。

---

## 3. 模型转换

### 3.1 权重兼容性补丁（已应用）

`model/` 下的配置由 transformers 5.x 保存，而 qwen-asr 依赖 4.57.6，需要：

| 文件 | 修改 |
|---|---|
| `config.json` | `thinker_config.text_config` 增加 `rope_scaling = {interleaved, mrope_interleaved, mrope_section:[24,20,20], rope_type:"default", type:"default"}`（原文件保留为 `.orig`） |
| `tokenizer_config.json` | 增加 `extra_special_tokens`（复制自 `model_specific_special_tokens`，原文件保留为 `.orig`） |
| `preprocessor_config.json` | 新建：`processor_config.json` 的 `feature_extractor` + `processor_class` |

### 3.2 导出 ONNX、tokenizer、embedding（Mac）

```bash
source .venv/bin/activate
M=$PWD; Z=rknn3-model-zoo/examples/Qwen3_ASR/python

# 音频编码器：输入固定 (8,1,128,100)，n_window=50 自动从 config 读取
(cd $Z/audio/offline && python export_audio_onnx.py --model_path $M/model --export_encoder_path $M/export/encoder.onnx)

# LLM → llm.onnx(.data) + llm.config.pkl（最后一步会从 hub 拉 Qwen3-0.6B tokenizer，失败可忽略）
(cd $Z/llm && python export_llm.py --model_path $M/model --export_llm_path $M/export/llm.onnx)

# 用 mung 自带 tokenizer 导出 gguf，并导出 fp16 embedding 表
python scripts/export_tokenizer_embed.py
```

### 3.3 ONNX → RKNN（Linux x86_64 容器）

> macOS arm64 的 rknn3-toolkit 1.2.0 会把 LLM PagedAttention 的 softmax reduce 轴常量写坏（日志出现 `int64 value … overflows int32, truncated`），板上 LLM 只会输出 `!`。**LLM 必须用 Linux x86_64 toolkit 转换。**

```bash
# 构建 mung-rknn3-x86:1.2.0 镜像（首次），转出 w4a16 LLM + fp16 encoder 到 export/linux/
scripts/convert_linux_x86.sh
```

w8a16（或其他量化）用参数化脚本 `scripts/export_llm_rknn.py`：

```bash
mkdir -p export/linux_w8a16
docker run --rm --platform linux/amd64 -v $PWD/scripts:/scripts:ro -v $PWD/export:/export -w /tmp \
  mung-rknn3-x86:1.2.0 python /scripts/export_llm_rknn.py \
  --onnx_path /export/llm.onnx --config /export/llm.config.pkl \
  --rknn_path /export/linux_w8a16/llm.rknn --dtype w8a16 --method group32
```

| 参数 | 默认 | 说明 |
|---|---|---|
| `--dtype` | `w4a16` | `w4a16 / w4abf16 / w6a16 / w8a16 / w16a16 / w8a8` |
| `--method` | `group32` | `layer / channel / group{32..256}` |
| `--ctx` | `8192` | KV cache 长度（约 6–7 分钟音频；zoo 默认 24k） |
| `--kv_dtype` | `Int4_to_F16` | KV cache GroupQuant；`F16` 为不量化 |

转换完成后检查日志中 `overflows int32` 次数应为 0。

---

## 4. 板端准备

### 4.1 升级到 RKNN3 V1.2.0（已完成）

1. 备份 1.1.0 文件到 `~/rknn3_backup_v1.1.0/`。
2. 用 `firmware/rknn3_rk182x_m2_v1.2.0_installer_arm64.tgz` 替换 `/usr/share/rknn3/rknn3_rk182x_m2_installer_arm64.tgz`，删除 `/var/lib/rknn3-m2-installed`，执行 `/usr/bin/rknn3-m2-install.sh`。
3. 1.2.0 的 systemd unit 与板上 ZTL 定制不兼容（设备停在 MaskROM / 服务卡在 activating），用 `sudo sh scripts/board_fix_rknn3_service_v1.2.0.sh` 修复。
4. 重启后验收：`rknn-smi info` 显示 firmware / API 为 1.2.0，设备 Online。

回滚：把备份文件拷回原位并重启（固件每次开机从 `/lib/firmware/rknn3_rk1820.img` 加载）。

### 4.2 编译板端程序

```bash
cd rknn3-model-zoo
rsync -az -e "ssh -p $SSH_PORT" --exclude Android --exclude Windows --exclude macOS --exclude x86_64 \
  --exclude armhf --exclude armeabi-v7a --exclude arm64-v8a \
  build-linux.sh 3rdparty utils $BOARD:/userdata/mung/zoo/
rsync -azL -e "ssh -p $SSH_PORT" examples/mung $BOARD:/userdata/mung/zoo/examples/   # -L 展开 cpp 符号链接
ssh -p $SSH_PORT $BOARD \
  "cd /userdata/mung/zoo && ./build-linux.sh -t rk3588 -a aarch64 -d mung -b Release"
```

产出 `rknn_mung_demo`、`rknn_mung_demo_online`、`rknn_mung_demo_mt` 三个程序。

### 4.3 部署模型与测试音频

```bash
scripts/deploy_board.sh     # 上传到 /userdata/mung/models/{common,w4a16,w8a16} 和 /userdata/mung/wav
```

---

## 5. 使用

### 5.1 从 Mac 远程运行

```bash
scripts/run_asr.sh asr_en.wav                          # 板上 /userdata/mung/wav/ 下的文件
scripts/run_asr.sh ~/Downloads/clip.wav                # 本地文件会先上传
VARIANT=w8a16 scripts/run_asr.sh a.wav b.wav:Japanese  # 选模型；:Japanese 指定翻译目标语言
TASKS=lid,asr scripts/run_asr.sh a.wav                 # 只做 LID + ASR
scripts/run_asr.sh --src=zh a.wav b.wav                # 已知语种：不生成 LID，直接写入 <lang>Chinese</lang>
scripts/run_asr.sh --glossary=格律诗公司,张飞 a.wav      # 术语表放入 <context>
scripts/run_asr.sh --session a.wav b.wav c.wav         # 会话模式：前面片段的转写作为后面片段的上下文
```

输入须为 16 kHz 单声道 WAV：`ffmpeg -i in.xxx -ar 16000 -ac 1 out.wav`。

| 环境变量 | 默认 | 说明 |
|---|---|---|
| `VARIANT` | `w4a16` | `/userdata/mung/models/<VARIANT>/llm.*` |
| `TASKS` | `lid,asr,ast` | 执行哪些轮次（LID 总会执行） |
| `KEEP_HISTORY` | `1` | 1：每轮只喂新 token、复用 KV cache；0：每轮清空并重新预填充整段对话 |
| `REPEAT_PENALTY` | `1.05` | 与 mung 服务端一致 |
| `AUDIO_MASK` / `LLM_MASK` | `0xff` | NPU 核掩码 |

命令行选项（对其后的所有音频生效，可在音频之间穿插切换；语义与 utlive `gateway.ts` / `engine.ts` 一致）：

| 选项 | 说明 |
|---|---|
| `--src=<代码\|名称\|auto>` | 已知源语种（如 `zh`、`zh-CN`、`Chinese`）。第一轮的 assistant 回复直接写入 `<lang>Chinese</lang>`，不再生成；`auto`（默认）为模型识别 |
| `--tgt=<代码\|名称\|auto>` | 翻译目标语言；`wav:Target` 只对该音频生效 |
| `--glossary=a,b,...` | 会话术语表，以 `Names and terms: a, b.` 放在上下文最前（≤ 200 字符）；`--glossary=` 清空 |
| `--history=<句子>` | 手动追加一句历史文本到上下文；`--history=` 清空 |
| `--session` / `--no-session` | 会话模式：每段音频的 ASR 结果追加到历史；首次识别出的语种被记住，后续音频按已知语种处理 |

支持的语种为 utlive `MUNG_LANGUAGES` 中的 30 种（English、Chinese、Japanese、Cantonese 等）。

### 5.2 在板上直接运行

```bash
cd /userdata/mung/zoo/install/rk3588_linux_aarch64/rknn_mung_demo
M=/userdata/mung/models
LD_LIBRARY_PATH=./lib ./rknn_mung_demo_mt \
  $M/common/encoder.rknn $M/common/encoder.weight $M/w4a16/llm.rknn $M/w4a16/llm.weight \
  $M/common/llm.tokenizer.gguf $M/common/llm.embed.bin 0xff 0xff \
  /userdata/mung/wav/asr_en.wav /userdata/mung/wav/other.wav:English
```

模型只加载一次，可连续处理多个音频；选项写法与 5.1 相同。

### 5.3 输出

每轮打印一行进度，每个音频最后打印一行 `RESULT\t{json}`：

```
  turn: fed 241 tok (kv 0->248) prefill 130.5 ms, 7 tok in 60.6 ms | <lang>English</lang>
  turn: fed 31 tok (kv 248->328) prefill 59.0 ms, 49 tok in 419.7 ms | <text>Mm-hmm. Oh yeah, ...</text>
  turn: fed 30 tok (kv 328->410) prefill 62.5 ms, 52 tok in 445.2 ms | <translation>嗯，是的。...</translation>
RESULT	{"wav":"asr_en.wav","sec":15.05,"lid":"English","lid_known":false,"context":"","asr":"...","target":"Chinese","ast":"...",
        "raw":[...],"enc_ms":..,"total_ms":..,"rtf":..,"ttft_ms":..,"decode_tok":[..],"prefill_tok":[..],...}
```

翻译目标默认：LID 为 Chinese 时译成 English，否则译成 Chinese。已知语种时，LID 一行显示为 `turn: LID written in`，`ttft_ms` 改为第一个实际生成轮次（ASR）的首字延迟。

---

## 6. mung 多轮协议

一段音频对应一个对话，音频只出现在第一轮，每轮一个任务（与 utlive `gateway.ts` 一致）：

```
<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n
<|im_start|>user\n<|audio_start|>[音频 embedding]<|audio_end|>Detect the language of the speech in the audio, only respond in the following format: <lang>language</lang>.<|im_end|>\n
<|im_start|>assistant\n<lang>English</lang><|im_end|>\n
<|im_start|>user\nTranscribe the speech to text, only respond in the following format: <text>text</text>.<|im_end|>\n
<|im_start|>assistant\n<text>…</text><|im_end|>\n
<|im_start|>user\nTranslate the speech to {Target}, only respond in the following format: <translation>text</translation>.<|im_end|>\n
<|im_start|>assistant\n<translation>…</translation><|im_end|>
```

- 解码：greedy，`repetition_penalty 1.05`，`max_new_tokens = min(512, 128 + ceil(32 × 秒数))`。
- 结果从 `<lang>` / `<text>` / `<translation>` 标签中提取。
- **上下文**：第一轮用户文本为 `<context>{术语行} {历史句子…}</context>\n` + LID 提示；无内容时省略整个标签。术语行最多 200 字符，总长最多 1024 字符，从最新的历史句子往前取，再按说话顺序拼接（同 `engine.ts` 的 `context()`）。
- **已知语种**：第一轮仍包含音频、上下文和 LID 提示，但 assistant 回复直接写入 `<lang>{Name}</lang>`，与模型自己生成的完全相同，只是少一次生成。
- 板端与 PyTorch 参考（`scripts/baseline_mung.py`，支持相同选项）构造的上下文逐字节一致。
- 官方 qwen-asr 的单轮用法（空 system、无任务提示、`language X<asr_text>` 输出）**不适用于 mung**；zoo 原版 `rknn_mung_demo` 即是这种用法，仅作参考。

---

## 7. 精度验证

```bash
# PyTorch fp32 参考（同样的多轮协议）
sed 's#^wav/#rknn3-model-zoo/datasets/ASR/#; s#datasets/ASR/asr_en.wav#examples/mung/data/audio/asr_en.wav#' \
  export/baseline/wavs.txt | xargs .venv/bin/python scripts/baseline_mung.py 2>/dev/null \
  | grep '^{' > export/baseline/mung_torch.jsonl

# 板端两种量化
W=$(sed 's#^wav/##' export/baseline/wavs.txt | tr '\n' ' ')
eval VARIANT=w4a16 scripts/run_asr.sh $W > export/baseline/mung_rk_w4a16.log 2>&1
eval VARIANT=w8a16 scripts/run_asr.sh $W > export/baseline/mung_rk_w8a16.log 2>&1

# 分任务对比
.venv/bin/python scripts/compare_mung.py export/baseline/mung_torch.jsonl \
  w4a16=export/baseline/mung_rk_w4a16.log w8a16=export/baseline/mung_rk_w8a16.log
```

9 段测试音频（中/英，5–15 s）结果，对照 PyTorch fp32：

| 版本 | LID 准确率 | ASR 相似度 | ASR CER | AST 相似度 | RTF | 首字延迟（含编码器） | 解码速度 |
|---|---|---|---|---|---|---|---|
| w4a16 | 9/9 | 0.996 | 0.5% | 0.80 | 0.108 | 291 ms | 117 tok/s |
| w8a16 | 9/9 | 1.000 | 0% | 0.89 | 0.131 | 333 ms | 98 tok/s |

- w8a16 的 ASR 与 PyTorch 逐字一致；w4a16 偶有同音字差异（如"格律诗"→"格律师"），并会随对话传导到翻译。
- AST 是自由翻译，相似度偏低多为同义改写。
- 编码器约 130 ms / 15 s 音频；后续轮次只预填充约 30 token（约 60 ms）。

需要精度选 **w8a16**，需要速度选 **w4a16**；两者都远快于实时。

上下文验证（`export/baseline/ctx_*.{jsonl,log}`）：17 号音频 w4a16 原本把"格律诗公司"识别为"格律师公司"，加 `--glossary=格律诗公司` 后正确。`--session` 连续处理 01→14→17 时，板端上下文与 PyTorch 逐字节一致，第 2、3 段按已知语种处理，三者 ASR 完全一致。

---

## 8. 脚本一览

| 脚本 | 运行位置 | 作用 |
|---|---|---|
| `scripts/export_tokenizer_embed.py` | Mac | 导出 `llm.tokenizer.gguf`（mung 自带 tokenizer）和 `llm.embed.bin` |
| `scripts/convert_linux_x86.sh` | Mac（Docker） | 构建 x86 toolkit 镜像，转出 w4a16 LLM + encoder 到 `export/linux/` |
| `scripts/export_llm_rknn.py` | 容器内 | 可配置量化 / ctx / KV 类型的 LLM 转换 |
| `scripts/deploy_board.sh` | Mac | 上传模型和测试音频到板端 |
| `scripts/run_asr.sh` | Mac | 远程运行多轮 LID/ASR/AST |
| `scripts/baseline_mung.py` | Mac | PyTorch 多轮参考输出 |
| `scripts/compare_mung.py` | Mac | 板端结果与参考的分任务对比 |
| `scripts/board_fix_rknn3_service_v1.2.0.sh` | 板端（sudo） | 修复 1.2.0 systemd unit 与 ZTL 定制的冲突 |
| `scripts/baseline_torch.py`, `scripts/compare_baseline.py` | Mac | 早期官方单轮用法的对比（不适用于 mung，仅留档） |

---

## 9. 已知问题

- macOS arm64 rknn3-toolkit 1.2.0 转换 LLM 结果错误（见 §3.3），encoder 不受影响但也统一用 Linux 转换产物。
- `build-linux.sh` 会删除整个 install 目录（见 §1）。
- 已知语种与自动识别在 token 层面相同，但 KV cache 的分块不同（一次预填充 279 token，而不是 241 + 7 个解码），fp16 累加顺序随之变化。实测 ASR 9/9 一致，自由翻译偶有个别词不同。
- 未实现服务端的 `collapseLoops`（复读截断）和繁体中文 OpenCC 转换。
- `MAX_CONTEXT_LEN`（C++，24k）大于模型 KV 长度（8k），单段音频超过约 6 分钟需重新以更大 `--ctx` 转换。
