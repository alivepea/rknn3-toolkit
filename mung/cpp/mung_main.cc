// mung multi-turn demo: one conversation per clip, LID -> ASR -> AST (same protocol as utlive gateway.ts).
//
//   system  You are a helpful assistant.
//   user    <|audio_start|>[audio]<|audio_end|>LID_PROMPT   -> assistant <lang>..</lang>
//   user    ASR_PROMPT                                      -> assistant <text>..</text>
//   user    Translate the speech to {T}, ...                -> assistant <translation>..</translation>
//
// The audio is encoded once and only appears in turn 1. By default each turn only feeds the new
// tokens and reuses the KV cache (keep_history=1); KEEP_HISTORY=0 re-prefills the whole conversation
// every turn instead (slower, for checking the KV path).
//
// Usage: rknn_mung_demo_mt <audio_model> <audio_weight> <llm_model> <llm_weight> <tokenizer> <embedding>
//                          <audio_core_mask> <llm_core_mask> [options] <wav[:Target]> [options] <wav>...
//   Target = AST target language (code or name, e.g. zh / Chinese). Default: English if the speech is
//   Chinese, else Chinese. TASKS=lid,asr,ast picks turns (default all). REPEAT_PENALTY overrides 1.05.
//
// Options apply to every clip after them (same behaviour as utlive gateway.ts / engine.ts):
//   --src=<code|Name|auto>  known source language: the LID turn is written in as <lang>Name</lang>
//                           instead of generated (one generation less). auto = detect (default).
//   --tgt=<code|Name|auto>  AST target language for the following clips.
//   --glossary=a,b,...      session glossary, sent first as "Names and terms: a, b." (<= 200 chars).
//   --history=<sentence>    append a finalized sentence to the context history; --history= clears it.
//   --session / --no-session  session mode: each clip's ASR text is appended to the history, and the
//                           first detected language is remembered as --src for later clips.
// Turn 1 text is "<context>{glossary line} {newest history sentences}</context>\n" + LID_PROMPT, the
// context kept within 1024 characters (newest sentences first, then put back in speaking order).
// Each clip prints one line "RESULT\t{json}".
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <ctype.h>
#include <algorithm>
#include <string>
#include <vector>

#include "qwen3_asr.h"
#include "audio_utils.h"
#include "time_utils.h"

#define TOKEN_ENDOFTEXT 151643
#define TOKEN_IM_END    151645

const rknn3_sampling_params SAMPLE_PARAMS = {
    .top_k = 1, .top_p = 0.9, .temperature = 1.0f, .repeat_penalty = 1.05f,
    .frequency_penalty = 0.0f, .presence_penalty = 0.0f};

static const char* SYSTEM_PREFIX = "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n<|im_start|>user\n";
static const char* LID_PROMPT = "Detect the language of the speech in the audio, only respond in the following format: <lang>language</lang>.";
static const char* ASR_PROMPT = "Transcribe the speech to text, only respond in the following format: <text>text</text>.";
static std::string ast_prompt(const std::string& t)
{
    return "Translate the speech to " + t + ", only respond in the following format: <translation>text</translation>.";
}

// Languages MUNG handles, with the English names its prompts and replies use (utlive protocol).
static const char* MUNG_LANGUAGES[][2] = {
    {"en", "English"}, {"zh", "Chinese"}, {"es", "Spanish"}, {"fr", "French"}, {"pt", "Portuguese"},
    {"ru", "Russian"}, {"id", "Indonesian"}, {"de", "German"}, {"ja", "Japanese"}, {"vi", "Vietnamese"},
    {"ko", "Korean"}, {"it", "Italian"}, {"yue", "Cantonese"}, {"ms", "Malay"}, {"ar", "Arabic"},
    {"hi", "Hindi"}, {"th", "Thai"}, {"tr", "Turkish"}, {"pl", "Polish"}, {"nl", "Dutch"},
    {"uk", "Ukrainian"}, {"cs", "Czech"}, {"sv", "Swedish"}, {"el", "Greek"}, {"ro", "Romanian"},
    {"hu", "Hungarian"}, {"da", "Danish"}, {"fi", "Finnish"}, {"he", "Hebrew"}, {"fa", "Persian"}};

static std::string lower(std::string s)
{
    for (auto& c : s) c = (char)tolower((unsigned char)c);
    return s;
}

// "zh-CN" / "zh" / "chinese" -> "Chinese"; "" when MUNG does not know the language.
static std::string mung_language_name(const std::string& tag)
{
    std::string t = lower(tag), primary = t.substr(0, t.find_first_of("-_"));
    for (auto& l : MUNG_LANGUAGES)
        if (primary == l[0] || t == lower(l[1])) return l[1];
    return "";
}

// Unicode code points (the JS side counts UTF-16 units; equal for CJK and Latin text).
static size_t n_chars(const std::string& s)
{
    size_t n = 0;
    for (unsigned char c : s) n += (c & 0xC0) != 0x80;
    return n;
}

static const size_t CONTEXT_CHARS = 1024, GLOSSARY_CHARS = 200;

// engine.ts context(): glossary line first, then the newest history sentences that fit, in speaking order.
static std::string build_context(const std::vector<std::string>& glossary, const std::vector<std::string>& history)
{
    std::vector<std::string> out;
    size_t left = CONTEXT_CHARS;
    std::string terms;
    for (auto& t : glossary) {
        std::string next = terms.empty() ? t : terms + ", " + t;
        if (n_chars(next) > GLOSSARY_CHARS) break;
        terms = next;
    }
    if (!terms.empty()) {
        std::string line = "Names and terms: " + terms + ".";
        out.push_back(line);
        left -= std::min(left, n_chars(line) + 1);
    }
    std::vector<std::string> recent;
    for (size_t i = history.size(); i-- > 0;) {
        size_t n = n_chars(history[i]);
        if (n + 1 > left) break;
        recent.insert(recent.begin(), history[i]);
        left -= n + 1;
    }
    out.insert(out.end(), recent.begin(), recent.end());
    if (out.empty()) return "";
    std::string joined;
    for (size_t i = 0; i < out.size(); i++) joined += (i ? " " : "") + out[i];
    return "<context>" + joined + "</context>\n";
}

// ---------------------------------------------------------------- generation capture
static std::vector<int32_t> g_gen;
static std::string g_text;
static int64_t g_first_token_us = 0;
static int g_state = 0;

static int result_callback(void* userdata, RKLLMResult* result, LLMCallState state)
{
    Tokenizer* tokenizer = (Tokenizer*)userdata;
    if (state == RKLLM_RUN_NORMAL) {
        int32_t id = result->token_ids[0];
        if (g_gen.empty()) g_first_token_us = getCurrentTimeUs();
        g_gen.push_back(id);
        if (id < TOKEN_ENDOFTEXT) g_text += tokenizer->TokenToPiece(id);
    } else {
        g_state = state;
    }
    return 0;
}

static int tokenizer_callback(void* userdata, const char* text, int32_t text_len, int32_t* tokens, int32_t n_max)
{
    return ((Tokenizer*)userdata)->Tokenize(text, text_len, tokens, n_max);
}

static int embed_callback(void* userdata, int32_t* tokens, uint64_t n, void* embed, uint64_t len)
{
    struct embedding_info* e = (struct embedding_info*)userdata;
    if (len != n * e->embedding_dim * sizeof(float16)) return -1;
    for (uint64_t i = 0; i < n; i++)
        memcpy((float16*)embed + i * e->embedding_dim, e->embedding_data + (size_t)tokens[i] * e->embedding_dim,
               e->embedding_dim * sizeof(float16));
    return 0;
}

// ---------------------------------------------------------------- helpers
static Tokenizer* g_tok;
static struct embedding_info g_emb;

static void append_tokens(std::vector<float16>& conv, const std::vector<int32_t>& ids)
{
    size_t off = conv.size();
    conv.resize(off + ids.size() * g_emb.embedding_dim);
    for (size_t i = 0; i < ids.size(); i++)
        memcpy(&conv[off + i * g_emb.embedding_dim], g_emb.embedding_data + (size_t)ids[i] * g_emb.embedding_dim, g_emb.embedding_dim * sizeof(float16));
}

static void append_text(std::vector<float16>& conv, const std::string& s)
{
    std::vector<int32_t> ids(s.size() + 16);
    int n = g_tok->Tokenize(s.c_str(), (int32_t)s.size(), ids.data(), (int32_t)ids.size());
    if (n < 0) { printf("tokenize failed: %s\n", s.c_str()); n = 0; }
    ids.resize(n);
    append_tokens(conv, ids);
}

static std::string extract_tag(const std::string& raw, const std::string& tag)
{
    std::string open = "<" + tag + ">", close = "</" + tag + ">";
    size_t a = raw.find(open);
    if (a != std::string::npos) {
        a += open.size();
        size_t b = raw.find(close, a);
        return raw.substr(a, b == std::string::npos ? std::string::npos : b - a);
    }
    std::string out;  // fallback: strip any <...> tags
    bool in = false;
    for (char c : raw) {
        if (c == '<') in = true;
        else if (c == '>' && in) in = false;
        else if (!in) out += c;
    }
    return out;
}

static std::string trim(const std::string& s)
{
    size_t a = s.find_first_not_of(" \t\r\n"), b = s.find_last_not_of(" \t\r\n");
    return a == std::string::npos ? "" : s.substr(a, b - a + 1);
}

static std::string json_str(const std::string& s)
{
    std::string o = "\"";
    for (unsigned char c : s) {
        if (c == '"' || c == '\\') { o += '\\'; o += (char)c; }
        else if (c == '\n') o += "\\n";
        else if (c < 0x20) { char b[8]; snprintf(b, sizeof(b), "\\u%04x", c); o += b; }
        else o += (char)c;
    }
    return o + "\"";
}

struct turn_result {
    std::string raw;
    int n_prefill, n_decode;
    float prefill_ms, decode_ms;
};

// Feed conv[from:] (or all of it), generate, then append the reply + "<|im_end|>\n" to conv.
static int run_turn(rknn_app_context_t* app, std::vector<float16>& conv, size_t& n_in_kv, bool keep_kv,
                    int max_new, turn_result* r)
{
    size_t dim = g_emb.embedding_dim, total = conv.size() / dim;
    size_t from = keep_kv ? n_in_kv : 0;
    if (!keep_kv) rknn3_session_clear_kvcache(app->llm.rknn_sess, RKNN3_KVCACHE_CLEAR_ALL, NULL);

    rknn3_llm_tensor t;
    memset(&t, 0, sizeof(t));
    t.embed = conv.data() + from * dim;
    t.n_tokens = total - from;

    g_gen.clear();
    g_text.clear();
    g_state = 0;
    rknn_perf_metrics_t perf;
    memset(&perf, 0, sizeof(perf));
    int ret = inference_qwen3_asr_llm_ex(&app->llm, t, 1, 1, max_new, &perf);
    if (ret != 0) return ret;

    RKLLMRunState st;
    memset(&st, 0, sizeof(st));
    rknn3_session_query_state(app->llm.rknn_sess, &st);

    std::vector<int32_t> reply = g_gen;
    while (!reply.empty() && (reply.back() == TOKEN_IM_END || reply.back() == TOKEN_ENDOFTEXT)) reply.pop_back();
    append_tokens(conv, reply);
    append_text(conv, "<|im_end|>\n");
    n_in_kv = st.n_total_tokens;
    if (n_in_kv > conv.size() / dim) printf("warning: kv %zu > conversation %zu tokens\n", n_in_kv, conv.size() / dim);

    r->raw = g_text;
    r->n_prefill = (int)st.n_prefill_tokens;
    r->n_decode = (int)st.n_decode_tokens;
    int64_t first = g_first_token_us ? g_first_token_us : perf.llm_end_time;
    r->prefill_ms = (first - perf.llm_start_time) / 1000.f;
    r->decode_ms = (perf.llm_end_time - first) / 1000.f;
    printf("  turn: fed %zu tok (kv %zu->%zu) prefill %.1f ms, %d tok in %.1f ms | %s\n", total - from, from,
           n_in_kv, r->prefill_ms, r->n_decode, r->decode_ms, g_text.c_str());
    return 0;
}

int main(int argc, char** argv)
{
    if (argc < 10) {
        printf("%s <audio_model> <audio_weight> <llm_model> <llm_weight> <tokenizer> <embedding> "
               "<audio_core_mask> <llm_core_mask> <wav[:Target]>...\n", argv[0]);
        return -1;
    }
    uint32_t audio_mask = strtoul(argv[7], nullptr, 16), llm_mask = strtoul(argv[8], nullptr, 16);
    bool keep_kv = !getenv("KEEP_HISTORY") || atoi(getenv("KEEP_HISTORY")) != 0;
    std::string tasks = getenv("TASKS") ? getenv("TASKS") : "lid,asr,ast";
    bool do_asr = tasks.find("asr") != std::string::npos, do_ast = tasks.find("ast") != std::string::npos;

    g_tok = new Tokenizer(TOKENIZER_BACKEND_LLAMA, argv[5]);
    VocabInfo vi;
    g_tok->GetVocabInfo(&vi);

    int fd = open(argv[6], O_RDONLY);
    struct stat st;
    if (fd < 0 || fstat(fd, &st) != 0) { printf("open embedding failed\n"); return -1; }
    g_emb.fd = fd;
    g_emb.vocab_size = vi.vocab_size;
    g_emb.embedding_data = (float16*)mmap(NULL, st.st_size, PROT_READ, MAP_PRIVATE, fd, 0);
    g_emb.embedding_dim = (int)(st.st_size / vi.vocab_size / sizeof(float16));

    rknn3_llm_param params;
    memset(&params, 0, sizeof(params));
    params.logits_name = (char*)"logits";
    params.max_context_len = MAX_CONTEXT_LEN;
    params.sampling_param = SAMPLE_PARAMS;
    if (getenv("REPEAT_PENALTY")) params.sampling_param.repeat_penalty = atof(getenv("REPEAT_PENALTY"));
    params.vocab_info.vocab_size = vi.vocab_size;
    params.vocab_info.n_special_eos_id = vi.n_special_eos_id;
    params.vocab_info.n_special_bos_id = vi.n_special_bos_id;
    memcpy(params.vocab_info.special_eos_id, vi.special_eos_id, sizeof(vi.special_eos_id));
    memcpy(params.vocab_info.special_bos_id, vi.special_bos_id, sizeof(vi.special_bos_id));
    params.vocab_info.linefeed_id = vi.linefeed_id;
    printf("keep_kv=%d repeat_penalty=%.2f tasks=%s\n", keep_kv, params.sampling_param.repeat_penalty, tasks.c_str());

    RKLLMCallback cb;
    memset(&cb, 0, sizeof(cb));
    cb.result_callback = result_callback;
    cb.result_userdata = g_tok;
    cb.tokenizer_callback = tokenizer_callback;
    cb.tokenizer_userdata = g_tok;
    cb.embed_callback = embed_callback;
    cb.embed_userdata = &g_emb;

    rknn_app_context_t app;
    memset(&app, 0, sizeof(app));
    if (init_qwen3_asr_model(&app, argv[3], argv[4], argv[1], argv[2], &params, 1, cb, audio_mask, llm_mask) != 0) {
        printf("init failed\n");
        return -1;
    }

    std::string opt_src, opt_tgt;  // canonical names, "" = auto
    std::vector<std::string> glossary, history;
    bool session = false;

    for (int i = 9; i < argc; i++) {
        std::string arg = argv[i];
        if (arg.rfind("--", 0) == 0) {
            size_t eq = arg.find('=');
            std::string key = arg.substr(2, eq == std::string::npos ? std::string::npos : eq - 2);
            std::string val = eq == std::string::npos ? "" : arg.substr(eq + 1);
            if (key == "src" || key == "tgt") {
                std::string name = lower(val) == "auto" || val.empty() ? "" : mung_language_name(val);
                if (!val.empty() && lower(val) != "auto" && name.empty()) { printf("unsupported language: %s\n", val.c_str()); return -1; }
                (key == "src" ? opt_src : opt_tgt) = name;
            } else if (key == "glossary") {
                glossary.clear();
                for (size_t a = 0; a <= val.size();) {
                    size_t b = val.find(',', a);
                    if (b == std::string::npos) b = val.size();
                    std::string t = trim(val.substr(a, b - a));
                    if (!t.empty()) glossary.push_back(t);
                    a = b + 1;
                }
            } else if (key == "history") {
                if (val.empty()) history.clear(); else history.push_back(val);
            } else if (key == "session") {
                session = true;
            } else if (key == "no-session") {
                session = false;
            } else {
                printf("unknown option: %s\n", arg.c_str());
                return -1;
            }
            continue;
        }
        std::string wav = arg, target = opt_tgt;
        size_t colon = arg.rfind(':');
        if (colon != std::string::npos && arg.find(".wav", colon) == std::string::npos) {
            wav = arg.substr(0, colon);
            target = mung_language_name(arg.substr(colon + 1));
            if (target.empty()) { printf("unsupported language: %s\n", arg.substr(colon + 1).c_str()); return -1; }
        }
        audio_buffer_t audio;
        memset(&audio, 0, sizeof(audio));
        if (read_audio(wav.c_str(), &audio) != 0) { printf("read audio failed: %s\n", wav.c_str()); continue; }
        float sec = audio.sample_rate > 0 ? (float)audio.num_frames / audio.sample_rate : 0.f;
        int max_new = std::min(512, 128 + (int)ceil(32.0 * sec));
        printf("==================== %s (%.2f s, max_new %d)\n", wav.c_str(), sec, max_new);

        int64_t t0 = getCurrentTimeUs();
        size_t n_audio = get_n_audio(&app.audio, audio.num_frames);
        std::vector<float16> audio_embeds(n_audio * app.audio.embeds_shape[1]);
        if (inference_qwen3_asr_audio(&app.audio, &audio, audio_embeds.data()) != 0) { printf("encoder failed\n"); continue; }
        float enc_ms = (getCurrentTimeUs() - t0) / 1000.f;

        // Turn 1: system + audio + context + LID; answered from the known language when there is one.
        std::string context = build_context(glossary, history);
        std::vector<float16> conv;
        append_text(conv, std::string(SYSTEM_PREFIX) + "<|audio_start|>");
        conv.insert(conv.end(), audio_embeds.begin(), audio_embeds.end());
        append_text(conv, "<|audio_end|>" + context + LID_PROMPT + "<|im_end|>\n<|im_start|>assistant\n");
        rknn3_session_clear_kvcache(app.llm.rknn_sess, RKNN3_KVCACHE_CLEAR_ALL, NULL);
        size_t n_in_kv = 0;
        turn_result lid{}, asr{}, ast{};
        bool lid_known = !opt_src.empty();
        if (lid_known) {
            lid.raw = "<lang>" + opt_src + "</lang>";
            append_text(conv, lid.raw + "<|im_end|>\n");
            printf("  turn: LID written in | %s\n", lid.raw.c_str());
        } else {
            run_turn(&app, conv, n_in_kv, keep_kv, max_new, &lid);
        }
        std::string lang = trim(extract_tag(lid.raw, "lang"));
        if (session && opt_src.empty() && !mung_language_name(lang).empty()) opt_src = mung_language_name(lang);
        if (target.empty()) target = lower(lang).rfind("chinese", 0) == 0 ? "English" : "Chinese";

        if (do_asr) {
            append_text(conv, std::string("<|im_start|>user\n") + ASR_PROMPT + "<|im_end|>\n<|im_start|>assistant\n");
            run_turn(&app, conv, n_in_kv, keep_kv, max_new, &asr);
        }
        if (do_ast) {
            append_text(conv, "<|im_start|>user\n" + ast_prompt(target) + "<|im_end|>\n<|im_start|>assistant\n");
            run_turn(&app, conv, n_in_kv, keep_kv, max_new, &ast);
        }
        float total_ms = (getCurrentTimeUs() - t0) / 1000.f;
        std::string asr_text = trim(extract_tag(asr.raw, "text"));
        if (session && !asr_text.empty()) history.push_back(asr_text);
        // first generated token: LID's when it ran, else the next turn's
        const turn_result& first = !lid_known ? lid : (do_asr ? asr : ast);

        printf("RESULT\t{\"wav\":%s,\"sec\":%.2f,\"lid\":%s,\"lid_known\":%s,\"context\":%s,"
               "\"asr\":%s,\"target\":%s,\"ast\":%s,"
               "\"raw\":[%s,%s,%s],\"enc_ms\":%.1f,\"total_ms\":%.1f,\"rtf\":%.4f,"
               "\"ttft_ms\":%.1f,\"decode_tok\":[%d,%d,%d],\"decode_ms\":[%.1f,%.1f,%.1f],"
               "\"prefill_tok\":[%d,%d,%d],\"prefill_ms\":[%.1f,%.1f,%.1f]}\n",
               json_str(wav.substr(wav.rfind('/') + 1)).c_str(), sec, json_str(lang).c_str(),
               lid_known ? "true" : "false", json_str(context).c_str(), json_str(asr_text).c_str(),
               json_str(target).c_str(),
               json_str(trim(extract_tag(ast.raw, "translation"))).c_str(), json_str(lid.raw).c_str(),
               json_str(asr.raw).c_str(), json_str(ast.raw).c_str(), enc_ms, total_ms,
               sec > 0 ? total_ms / 1000.f / sec : 0.f, enc_ms + first.prefill_ms, lid.n_decode, asr.n_decode,
               ast.n_decode, lid.decode_ms, asr.decode_ms, ast.decode_ms, lid.n_prefill, asr.n_prefill,
               ast.n_prefill, lid.prefill_ms, asr.prefill_ms, ast.prefill_ms);
        fflush(stdout);
        free(audio.data);
    }

    release_qwen3_asr_model(&app);
    munmap(g_emb.embedding_data, st.st_size);
    close(fd);
    delete g_tok;
    return 0;
}
