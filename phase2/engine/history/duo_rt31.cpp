// In the original runs these model-facing strings were Chinese; they are translated here, so this file documents the architecture and is not byte-compatible with the trained adapters.
// English punctuation, stop words and prompt markers approximate the original language-specific rules.
// duo_rt: real-time parallel thinking and speaking in ONE frozen Glimmer (llama.cpp, INT4 GGUF), text only.

// (<|start|>role to=X<|message|>...<|eot|>): what it heard, finished thoughts, speech that was actually played.
// Two branches = trunk + own unfinished tail: think (to=self) and speak (to=user). Every step both active
// branches advance one token in the same batch. A finished thought / played speech is committed to the trunk;
// the other branch's tail is then re-decoded after the new trunk end. Speech is paced at ~5 chars/s and runs at
// most 1.5 s ahead of playback; when the other person speaks, only the played part is committed (barge-in).
// Memory: a continuous KV state. When the trunk exceeds BUDGET tokens, the oldest events lose their body tokens
// (llama_memory_seq_rm); the system prompt, every message header and the first KEEP body tokens of every event stay
// (attention sinks / "something happened here"). Glimmer's global layers use no position encoding, so the position
// gaps left behind do not blur order; sliding layers never see that far back anyway.
// I/O: reads new lines of <dir>/inbox.txt (what it hears); writes <dir>/events.jsonl and prints a transcript.

// k-means-clustered into C centroids (K and V averaged with the same assignment) written into C carrier cells; the
// other body cells are then removed. Sliding-window layers are left alone (they never see that far back). Done by a
// round trip through llama_state_seq_get_data / set_data on the trunk. No mass compensation (llama.cpp has no
// per-cell attention bias), so merged events weigh less in attention.
// Usage: duo_rt_merge <model.gguf> <dir> [budget] [recent] [keep] [centroids]
// MEM: duo_rt31 = duo_rt30 + env MEM=<dir>: the compressed memory of the external side process (as in mem_chat.cpp)
// replaces prune() and the page library. Oldest whole events (about SEG tokens) go to MEM/seg_<n>.ids, their cells are
// deleted at once, and the answer MEM/state_<n>.kv/.json is polled once per loop iteration and injected into the hole
// the segment left. Env: MEM, SEG=2048, LOGC (patched library), NCTX. With MEM unset everything runs as duo_rt30.
#include "llama.h"
#include "ggml.h"
#include "ggml-backend.h"
#include <cmath>
#include <cstdint>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cctype>   // g32
#include <ctime>    // g32
#include <fstream>
#include <iterator>
#include <string>
#include <vector>
#include <map>
#include <random>
#include <set>
#include <thread>
#include <algorithm>

static double now_s() {
    static auto t0 = std::chrono::steady_clock::now();
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
}
static std::string jesc(const std::string &s) {
    std::string o; for (unsigned char c : s) { if (c == '"' || c == '\\') { o += '\\'; o += c; } else if (c == '\n') o += "\\n"; else if (c < 0x20) {} else o += c; } return o;
}


// When a heard / said message body leaves the trunk it is not deleted: its cells move to a library sequence (LIBSEQ),
// zero copy (llama_memory_seq_cp only adds a sequence id to the same cells). A new heard line is scored against the
// library with the model's own attention: queries of the line's body tokens in the 13 global (NoPE) layers against the
// stored keys of every library token; pages that take far more than their share of attention mass are made visible to
// the trunk again (seq_cp back to seq 0) until the next heard line. Old positions keep their order (NoPE), and the
// sliding layers never reach that far back, so a restored page reads exactly as it did before it was evicted.
// Keys / queries come from cb_eval: the tensors that enter attention, "Kcur_rope-il" / "Qcur_rope-il" (on NoPE layers
// build_rope hands back the normed tensor, which cb then renames; the q norm already holds qk_scale_factor).
struct Capture { bool on = false, want_q = false, bad = false; std::string why; std::vector<std::vector<float>> K, Q; } g_cap;
static int global_idx(const char *name, const char *prefix) {
    size_t n = strlen(prefix); if (strncmp(name, prefix, n) != 0 || name[n] != '-') return -1;
    char *end = nullptr; long il = strtol(name + n + 1, &end, 10);
    if (end == name + n + 1 || *end != '\0') return -1;               // exact name only, not "... (view) (permuted)"
    return il % 4 == 3 ? (int)il / 4 : -1;                             // global layers 3, 7, ..., 51
}
static bool cap_cb(struct ggml_tensor *t, bool ask, void *) {
    if (ask) return g_cap.on && (global_idx(t->name, "Kcur_rope") >= 0 || (g_cap.want_q && global_idx(t->name, "Qcur_rope") >= 0));
    if (!g_cap.on) return true;
    bool isq = false; int g = global_idx(t->name, "Kcur_rope"); if (g < 0) { g = global_idx(t->name, "Qcur_rope"); isq = true; }
    if (g < 0 || (isq && !g_cap.want_q)) return true;
    if (t->type != GGML_TYPE_F32 || !ggml_is_contiguous(t)) { g_cap.bad = true; g_cap.why = std::string(t->name) + " type " + std::to_string(t->type) + " contiguous " + std::to_string(ggml_is_contiguous(t)); return true; }
    auto &dst = isq ? g_cap.Q[g] : g_cap.K[g]; size_t n = ggml_nelements(t), o = dst.size();
    dst.resize(o + n); ggml_backend_tensor_get(t, dst.data() + o, 0, n * sizeof(float)); return true;   // returning false would abort the decode
}
static const int NG = 13, KV_H = 2, Q_H = 32, HD = 128;
// word characters (CJK, letters, digits) of a UTF-8 string, for the rt28 copy checks
static std::u32string word_chars(const std::string &s) {
    std::u32string o; size_t i = 0;
    while (i < s.size()) {
        unsigned char c = s[i]; int n = c < 0x80 ? 1 : (c >> 5) == 6 ? 2 : (c >> 4) == 14 ? 3 : (c >> 3) == 30 ? 4 : 1;
        uint32_t cp = n == 1 ? c : c & (0xFF >> (n + 1)); for (int k = 1; k < n && i + k < s.size(); k++) cp = (cp << 6) | (s[i + k] & 0x3F);
        if ((cp < 0x80 && isalnum((int)cp)) || (cp >= 0x3400 && cp <= 0x9FFF)) o += (char32_t)cp; i += n;
    }
    return o;
}
// share of a's character bigrams that also occur in b
static double bigram_containment(const std::string &a, const std::string &b) {
    auto la = word_chars(a), lb = word_chars(b); std::set<std::u32string> B; for (size_t i = 0; i + 1 < lb.size(); i++) B.insert(lb.substr(i, 2));
    size_t n = 0, in = 0; for (size_t i = 0; i + 1 < la.size(); i++) { n++; in += B.count(la.substr(i, 2)); } return n ? double(in) / n : 0.0;
}

// ---------- KV merge through the sequence state buffer ----------
// base (global-layer) cache layout for one sequence, host format:
// u32 n_stream; per stream: u32 cell_count; meta[cell_count] {i32 pos; u32 n_seq; [ext]; i32 seq[n_seq]};
// u32 v_trans; u32 n_layer; u32 n_rot_k; u32 n_rot_v; per layer {i32 k_type; u64 k_row; rows}; per layer {i32 v_type; u64 v_row; rows}
struct BaseView { uint32_t cells = 0, n_layer = 0; uint64_t k_row = 0, v_row = 0; std::vector<size_t> koff, voff; std::vector<int32_t> pos; bool ok = false; };
static BaseView parse_base_at(const std::vector<uint8_t> &b, size_t o0, int ext, int seq);
// the buffer starts with an 8-byte word before n_stream in this llama.cpp build (seen in a dump, 2026-12-25).
// review rev1225f #1/#4: strict single-sequence metadata, every layer checked, full bounds; exactly one layout must pass
static BaseView parse_base(const std::vector<uint8_t> &b, int seq = 0) {
    BaseView best; int n_ok = 0;
    for (size_t o0 : {0, 8, 16}) for (int ext : {0, 8}) { BaseView v = parse_base_at(b, o0, ext, seq); if (v.ok) { n_ok++; best = v; } }
    return n_ok == 1 ? best : BaseView{};
}
static BaseView parse_base_at(const std::vector<uint8_t> &b, size_t o0, int ext, int seq) {
    BaseView v; size_t o = o0, N = b.size();
    auto has = [&](size_t at, size_t n) { return at <= N && n <= N - at; };
    auto u32 = [&](size_t at) { uint32_t x; memcpy(&x, &b[at], 4); return x; };
    if (!has(o, 8)) return v;
    if (u32(o) != 1) return v; o += 4;                                   // n_stream
    v.cells = u32(o); o += 4; if (v.cells == 0 || v.cells > 1000000) return v;
    for (uint32_t i = 0; i < v.cells; i++) {
        if (!has(o, 8 + ext + 4)) return v;
        int32_t p; memcpy(&p, &b[o], 4); uint32_t ns = u32(o + 4); o += 8 + ext;
        if (ns != 1) return v; int32_t sq; memcpy(&sq, &b[o], 4); o += 4; if (sq != seq) return v;
        v.pos.push_back(p);
    }
    if (!has(o, 16)) return v;
    uint32_t vt = u32(o), nl = u32(o + 4); o += 16; if (vt != 0 || nl != 13) return v;
    for (uint32_t l = 0; l < nl; l++) {
        if (!has(o, 12)) return v; int32_t t; memcpy(&t, &b[o], 4); uint64_t r; memcpy(&r, &b[o + 4], 8); o += 12;
        if (t != GGML_TYPE_F16 || r != 512 || !has(o, (size_t)v.cells * r)) return v;
        v.koff.push_back(o); o += (size_t)v.cells * r;
    }
    for (uint32_t l = 0; l < nl; l++) {
        if (!has(o, 12)) return v; int32_t t; memcpy(&t, &b[o], 4); uint64_t r; memcpy(&r, &b[o + 4], 8); o += 12;
        if (t != GGML_TYPE_F16 || r != 512 || !has(o, (size_t)v.cells * r)) return v;
        v.voff.push_back(o); o += (size_t)v.cells * r;
    }
    std::vector<int32_t> sp = v.pos; std::sort(sp.begin(), sp.end());
    if (std::adjacent_find(sp.begin(), sp.end()) != sp.end()) return v;   // positions must be unique
    v.n_layer = nl; v.k_row = 512; v.v_row = 512; v.ok = true; return v;
}
// MEM: helpers copied from mem_chat.cpp
extern "C" void llama_mem_set_pos_bias(const float *bias, int n);   // patched library only (tools/llama_mem); called only with MEM and LOGC set
// K layout: the GGUF stores q/k with the RoPE pairs interleaved, the HF model half-split; keys from the PyTorch side
// process must be permuted: gguf[h][2 i + p] = hf[h][64 p + i]. KPERM=0 switches it off.
static void kperm(std::vector<uint8_t> &kv, int n) {
    if (const char *e = getenv("KPERM")) if (atoi(e) == 0) return;
    uint8_t t[512];
    for (size_t r = 0; r < (size_t)13 * n; r++) { uint8_t *row = &kv[r * 512]; memcpy(t, row, 512);
        for (int h = 0; h < 2; h++) for (int i = 0; i < 64; i++) for (int q = 0; q < 2; q++) memcpy(row + 2 * (h * 128 + 2 * i + q), t + 2 * (h * 128 + 64 * q + i), 2); }
}
static bool file_exists(const std::string &p) { std::ifstream f(p); return f.good(); }
// ---- g32 helpers begin (12-28) ----
// g32 (A): a first-line conclusion ends at the first line break. Guard for a thought that runs on without one: the byte offset where
// the second line's opening starts directly behind sentence-ending punctuation (.!?), or npos. Check both supported prefixes.

static size_t g32_runon(const std::string &b, size_t from = 0) {   // from: bytes at the start that are not searched
    size_t best = std::string::npos;
    for (const char *p : {".", "!", "?"}) for (const char *w : {"Check", "Revision:", " Check", " Revision:"}) {
        size_t i = b.find(std::string(p) + w, from); if (i != std::string::npos) best = std::min(best, i + strlen(p)); }
    return best;
}
// g32 (B): the THINK / SPEAK texts of branch_prompts.txt, parsed as beacon_lib.py ts_prompts: a section starts at a line
// "### NAME..." (NAME = ASCII letters, upper-cased) and runs to the next "### " line or the end; its text is the lines between, joined
// by line breaks, without the line breaks at its two ends. \r\n and \r count as line breaks (python's text mode).
static bool g32_ts_prompts(const std::string &path, std::string &think, std::string &speak) {
    std::ifstream f(path, std::ios::binary); if (!f.good()) return false;
    std::string raw((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>()), txt;
    for (size_t i = 0; i < raw.size(); i++) { if (raw[i] == '\r') { txt += '\n'; if (i + 1 < raw.size() && raw[i + 1] == '\n') i++; } else txt += raw[i]; }
    std::map<std::string, std::string> sec; std::string cur; bool have = false; size_t p = 0;
    while (true) {
        size_t e = txt.find('\n', p); std::string l = txt.substr(p, e == std::string::npos ? std::string::npos : e - p);
        if (l.rfind("### ", 0) == 0) {
            cur.clear(); for (size_t k = 4; k < l.size() && (unsigned char)l[k] < 0x80 && isalpha((unsigned char)l[k]); k++) cur += (char)toupper((unsigned char)l[k]);
            have = !cur.empty(); if (have) sec[cur].clear();
        } else if (have) { sec[cur] += l; sec[cur] += '\n'; }
        if (e == std::string::npos) break;
        p = e + 1;
    }
    auto strip = [](std::string s) { size_t a = s.find_first_not_of('\n'); if (a == std::string::npos) return std::string(); size_t b = s.find_last_not_of('\n'); return s.substr(a, b - a + 1); };
    think = strip(sec["THINK"]); speak = strip(sec["SPEAK"]);
    return !think.empty() && !speak.empty();
}
// g32 (C): harness time stamps (training format): full "[YYYY-MM-DD HH:MM +HH:MM Www]", short "[HH:MM]"
static std::string g32_tz(const struct tm &lt) { char z[16]; strftime(z, sizeof z, "%z", &lt); std::string s = z; if (s.size() == 5) s.insert(3, ":"); return s; }
static std::string g32_full(time_t t) {
    static const char *WD[] = {"Sun", "Mon", "Tue", "Wed", "Thu", "Fri", "Sat"};
    struct tm lt; localtime_r(&t, &lt); char a[32]; strftime(a, sizeof a, "%Y-%m-%d %H:%M", &lt);
    return std::string("[") + a + " " + g32_tz(lt) + " " + WD[lt.tm_wday] + "]";
}
static std::string g32_short(time_t t) { struct tm lt; localtime_r(&t, &lt); char a[16]; strftime(a, sizeof a, "[%H:%M]", &lt); return a; }
static bool g32_hm(const std::string &s) { return s.size() == 5 && isdigit((unsigned char)s[0]) && isdigit((unsigned char)s[1]) && s[2] == ':' && isdigit((unsigned char)s[3]) && isdigit((unsigned char)s[4]); }
// ---- g32 helpers end ----
// distinct character bigrams over word characters only (punctuation never forms a bigram), for the retrieval hook
static std::set<std::u32string> bigram_set(const std::string &s) {
    auto w = word_chars(s); std::set<std::u32string> B; for (size_t i = 0; i + 1 < w.size(); i++) B.insert(w.substr(i, 2)); return B;
}
static int shared_bigrams(const std::set<std::u32string> &Q, const std::string &s) { auto B = bigram_set(s); int n = 0; for (auto &g : Q) n += (int)B.count(g); return n; }
// MEM: end of helpers
// cluster rows idx (cells) of one layer into C centroids; write centroid c into carrier cell car[c]
static void merge_layer(std::vector<uint8_t> &b, size_t koff, size_t voff, uint64_t krow, uint64_t vrow,
                        const std::vector<int> &idx, const std::vector<int> &car, int C) {
    int n = idx.size(), dk = krow / 2, dv = vrow / 2;
    auto K = [&](int i, int d) { ggml_fp16_t h; memcpy(&h, &b[koff + (size_t)idx[i] * krow + 2 * d], 2); return ggml_fp16_to_fp32(h); };
    auto V = [&](int i, int d) { ggml_fp16_t h; memcpy(&h, &b[voff + (size_t)idx[i] * vrow + 2 * d], 2); return ggml_fp16_to_fp32(h); };
    std::vector<float> cen(C * dk); std::vector<int> asg(n, 0);
    for (int c = 0; c < C; c++) { int i0 = (int)((long)c * n / C); for (int d = 0; d < dk; d++) cen[c * dk + d] = K(i0, d); }
    for (int it = 0; it < 6; it++) {
        for (int i = 0; i < n; i++) { float best = 1e30f; for (int c = 0; c < C; c++) { float dd = 0; for (int d = 0; d < dk; d++) { float t = K(i, d) - cen[c * dk + d]; dd += t * t; } if (dd < best) { best = dd; asg[i] = c; } } }
        std::vector<float> sum(C * dk, 0.f); std::vector<int> cnt(C, 0);
        for (int i = 0; i < n; i++) { cnt[asg[i]]++; for (int d = 0; d < dk; d++) sum[asg[i] * dk + d] += K(i, d); }
        for (int c = 0; c < C; c++) if (cnt[c]) for (int d = 0; d < dk; d++) cen[c * dk + d] = sum[c * dk + d] / cnt[c];
    }
    std::vector<float> vs(C * dv, 0.f); std::vector<int> cnt(C, 0);
    for (int i = 0; i < n; i++) { cnt[asg[i]]++; for (int d = 0; d < dv; d++) vs[asg[i] * dv + d] += V(i, d); }
    
    // r_c proportional to its cluster size (largest remainder, every non-empty cluster gets at least one when T >= C)
    int T = car.size(); std::vector<int> r(C, 0); std::vector<double> quota(C, 0.); int used = 0, nz = 0;
    for (int c = 0; c < C; c++) if (cnt[c]) nz++;
    int lo = T >= nz ? 1 : 0;
    for (int c = 0; c < C; c++) { if (!cnt[c]) continue; quota[c] = (double)T * cnt[c] / n; r[c] = std::max(lo, (int)std::floor(quota[c])); used += r[c]; }
    while (used < T) { int bc = -1; double bg = -1e9; for (int c = 0; c < C; c++) if (cnt[c] && quota[c] - r[c] > bg) { bg = quota[c] - r[c]; bc = c; } r[bc]++; used++; }
    while (used > T) { int bc = -1; double bg = -1e9; for (int c = 0; c < C; c++) if (cnt[c] && r[c] > lo && r[c] - quota[c] > bg) { bg = r[c] - quota[c]; bc = c; } r[bc]--; used--; }
    int slot = 0;
    for (int c = 0; c < C; c++) for (int k = 0; k < r[c] && slot < T; k++, slot++) {
        for (int d = 0; d < dk; d++) { ggml_fp16_t h = ggml_fp32_to_fp16(cen[c * dk + d]); memcpy(&b[koff + (size_t)car[slot] * krow + 2 * d], &h, 2); }
        for (int d = 0; d < dv; d++) { ggml_fp16_t h = ggml_fp32_to_fp16(vs[c * dv + d] / cnt[c]); memcpy(&b[voff + (size_t)car[slot] * vrow + 2 * d], &h, 2); }
    }
}

struct Engine {
    llama_model *model = nullptr; llama_context *ctx = nullptr; const llama_vocab *vocab = nullptr;
    llama_batch batch{};
    int trunk_end = 0;                    // next free position on the trunk (seq 0)
    std::vector<llama_token> trunk_tok;   // tokens of the trunk, for bookkeeping
    struct Ev { int start, hdr_end, end; std::string kind; bool pruned = false; int live = -1; std::vector<float> surp; std::vector<std::vector<int>> groups; std::vector<int> carpos; bool gone = false; std::vector<float> score; };   // score: importance used instead of surp when set   // gone: whole message removed   // groups: kept raw positions, highest surprisal first   // surp[i] = -log p of token start+i   // live = body cells kept after pruning
    std::vector<Ev> events;               // committed events with their position ranges
    int sys_end = 0;
    FILE *log = nullptr;

    std::vector<llama_token> tok(const std::string &s, bool special = true) {
        std::vector<llama_token> v(s.size() + 16);
        int n = llama_tokenize(vocab, s.c_str(), (int)s.size(), v.data(), (int)v.size(), false, special);
        if (n < 0) { v.resize(-n); n = llama_tokenize(vocab, s.c_str(), (int)s.size(), v.data(), (int)v.size(), false, special); }
        v.resize(n); return v;
    }
    std::string piece(llama_token t) {
        char buf[256]; int n = llama_token_to_piece(vocab, t, buf, sizeof(buf), 0, true); return n > 0 ? std::string(buf, n) : "";
    }
    // decode tokens for one sequence starting at position pos. With surp: score targets [s_lo, s_hi) by -log p from the
    // previous position (review rev1225h #3: only those rows ask for logits; 64-row batches keep the host buffer ~49 MiB)
    void decode_seq(const std::vector<llama_token> &t, int seq, int pos, bool want_last, std::vector<float> *surp = nullptr, int s_lo = 0, int s_hi = 0) {
        if (surp) surp->assign(t.size(), 0.f);
        const int nv = llama_vocab_n_tokens(vocab); const size_t CH = surp ? 64 : 256;
        for (size_t i = 0; i < t.size(); i += CH) {
            batch.n_tokens = 0;
            size_t n = std::min<size_t>(CH, t.size() - i);
            for (size_t j = 0; j < n; j++) {
                int k = batch.n_tokens++; size_t tg = i + j + 1;
                batch.token[k] = t[i + j]; batch.pos[k] = pos + (int)(i + j); batch.n_seq_id[k] = 1; batch.seq_id[k][0] = seq;
                batch.logits[k] = (surp && (int)tg >= s_lo && (int)tg < s_hi) || (want_last && i + j == t.size() - 1);
            }
            if (llama_decode(ctx, batch) != 0) { fprintf(stderr, "decode failed\n"); exit(1); }
            if (surp) for (size_t j = 0; j < n; j++) {
                size_t tg = i + j + 1; if ((int)tg < s_lo || (int)tg >= s_hi || tg >= t.size()) continue;
                const float *lg = llama_get_logits_ith(ctx, (int)j);
                if (!lg) { fprintf(stderr, "missing surprisal logits\n"); exit(1); }
                float mx = *std::max_element(lg, lg + nv); double z = 0;
                for (int v = 0; v < nv; v++) z += std::exp((double)lg[v] - mx);
                double sc = (double)mx + std::log(z) - lg[t[tg]];
                if (!std::isfinite(sc) || sc > 1e30) { fprintf(stderr, "non-finite surprisal\n"); exit(1); }
                (*surp)[tg] = (float)sc;
            }
        }
    }
    void logj(const std::string &kind, const std::string &text, const std::string &extra = "") {
        fprintf(log, "{\"t\": %.2f, \"kind\": \"%s\", \"text\": \"%s\"%s}\n", now_s(), kind.c_str(), jesc(text).c_str(), extra.c_str()); fflush(log);
        printf("[%7.1fs] %s: %s\n", now_s(), kind.c_str(), text.c_str()); fflush(stdout);
    }
    // append a full message to the trunk
    void commit(const std::string &header, const std::string &body, const std::string &kind) {
        auto h = tok(header), b = tok(body, false), e = tok("<|eot|>");
        std::vector<llama_token> all = h; all.insert(all.end(), b.begin(), b.end()); all.insert(all.end(), e.begin(), e.end());
        int lo = (int)h.size() + KEEP, hi = (int)(h.size() + b.size());
        if (LIB) { g_cap.on = true; g_cap.want_q = kind == "heard"; g_cap.bad = false; g_cap.K.assign(NG, {}); g_cap.Q.assign(NG, {}); }
        std::vector<float> sp; decode_seq(all, 0, trunk_end, false, (KEEPF > 0 && hi - lo > CENT) ? &sp : nullptr, lo, hi);
        events.push_back({trunk_end, trunk_end + (int)h.size(), trunk_end + (int)all.size(), kind}); events.back().surp = sp;
        if (kind == "heard") heard_turns++;
        heard_idx_of_ev.push_back(kind == "heard" ? heard_turns : -1);
        if (LIB) { g_cap.on = false; store_capture((int)events.size() - 1, (int)all.size(), (int)h.size(), (int)b.size(), kind == "heard"); }
        
        // person has not said before gets +100; when the other person later uses one of its words it gets +50 per use
        if (NOVEL && !sp.empty()) {
            Ev &ev = events.back();
            if (kind == "said" || kind == "said_cut") {
                ev.score = sp;
                for (int q = ev.hdr_end - ev.start; q < ev.end - ev.start - 1; q++) {
                    llama_token t = all[q]; if (!is_punct(t) && !heard_count.count(t)) ev.score[q] += 100.f;
                }
            }
        }
        if (NOVEL && kind == "heard") {
            std::map<llama_token, int> here; for (auto t : b) if (!is_punct(t)) here[t]++;
            for (auto &ev : events) {
                if (ev.gone || ev.score.empty() || (ev.kind != "said" && ev.kind != "said_cut")) continue;
                for (int q = ev.hdr_end - ev.start; q < ev.end - ev.start - 1; q++) if (here.count(trunk_tok[ev.start + q])) ev.score[q] += 50.f;
            }
            for (auto &kv : here) heard_count[kv.first] += kv.second;
        }
        trunk_end += (int)all.size(); trunk_tok.insert(trunk_tok.end(), all.begin(), all.end());
    }
    int live_tokens() { int n = sys_end + marker_len; for (auto &e : events) n += e.gone ? 0 : e.pruned ? (e.hdr_end - e.start + (e.live >= 0 ? e.live : std::min(KEEP + CENT_LIVE, e.end - e.hdr_end)) + 1) : (e.end - e.start); return n; }
    double MASSF = 0;                     // carriers per merged event = max(CENT, round(body * MASSF)); 0 = just CENT
    double KEEPF = 0; int NB = 1;          // keep the top KEEPF of body tokens by surprisal as raw KV, each with NB neighbours
    
    std::vector<char> keep_mask(const Ev &e, std::vector<std::vector<int>> *groups = nullptr) {
        int a = e.hdr_end + KEEP, n = std::max(0, e.end - 1 - a); std::vector<char> m(n, 0);
        if (KEEPF <= 0 || n <= 0 || (int)e.surp.size() != e.end - e.start) return m;
        int quota = std::max(1, (int)std::lround(n * KEEPF)), used = 0; std::vector<int> ord(n); for (int i = 0; i < n; i++) ord[i] = i;
        std::stable_sort(ord.begin(), ord.end(), [&](int x, int y) { const auto &S = e.score.empty() ? e.surp : e.score; return S[a - e.start + x] > S[a - e.start + y]; });
        for (int i = 0; i < n && used < quota; i++) {
            if (m[ord[i]]) continue;
            if (SKIP_PUNCT && is_punct(trunk_tok[a + ord[i]])) continue;
            std::vector<int> g; for (int d = -NB; d <= NB; d++) { int q = ord[i] + d; if (q >= 0 && q < n && !m[q]) g.push_back(q); }
            if (used + (int)g.size() > quota) { g = {ord[i]}; }          // not enough room for the neighbours: the seed alone
            for (int q : g) m[q] = 1; used += g.size();
            if (groups) { std::vector<int> gp; for (int q : g) gp.push_back(a + q); groups->push_back(gp); }
        }
        return m;
    }
    struct Plan { Ev *e; std::vector<char> mask; std::vector<std::vector<int>> groups; int nk, T; int mode; };   // mode 0 compress, 1 halve, 2 evict
    Plan make_plan(Ev &e) {
        Plan p{&e, {}, {}, 0, 0, 0}; p.mask = keep_mask(e, &p.groups); for (char x : p.mask) p.nk += x;
        int R = (int)p.mask.size() - p.nk; p.T = CENT == 0 ? 0 : R > CENT ? std::max(CENT, (int)std::lround(R * MASSF)) : R; return p;   
    }
    int nraw(const Ev &e) { int c = 0; for (auto &g : e.groups) c += g.size(); return c; }
    bool pruned_now = false; int kept_log = 0;
    
    // earlier conversation is incomplete. It carries no facts; it only tells the model the past has holes, so that it can
    
    bool forgot_now = false, marker_done = false; int marker_len = 0;
    std::string MARKER = "<|start|>system<|message|><prompt_text prompt, not included><|eot|>";
    void place_marker() {
        if (marker_done) return;
        int first = trunk_end; for (auto &e : events) if (!e.gone) { first = e.start; break; }
        auto mt = tok(MARKER);
        if (first - sys_end < (int)mt.size()) return;                  // gap not wide enough yet; try after the next deletion
        // llama.cpp needs each sequence's new tokens to continue its last position (chatrt36 died here at turn ~250),
        // so the marker is decoded on a scratch sequence that holds only the system prompt, then its cells are shared
        // into the trunk
        auto mem = llama_get_memory(ctx);
        llama_memory_seq_rm(mem, 3, -1, -1);
        llama_memory_seq_cp(mem, 0, 3, 0, sys_end);
        decode_seq(mt, 3, sys_end, false);                              // sees only the system prompt
        llama_memory_seq_cp(mem, 3, 0, sys_end, sys_end + (int)mt.size());
        llama_memory_seq_rm(mem, 3, -1, -1);
        marker_len = (int)mt.size(); marker_done = true; logj("memory_marker", "placed " + std::to_string(marker_len) + " tokens at " + std::to_string(sys_end));
    } bool DROP_THOUGHTS = false; bool SKIP_PUNCT = false; bool NOVEL = false; std::map<llama_token, int> heard_count;
    std::map<std::string, int> kept_log_kind;
    bool is_punct(llama_token t) {               // the piece has no letter, digit or CJK character
        std::string p = piece(t); size_t i = 0;
        while (i < p.size()) {
            unsigned char c = p[i];
            if (c < 0x80) { if (isalnum(c)) return false; i++; continue; }
            int n = (c >> 5) == 6 ? 2 : (c >> 4) == 14 ? 3 : (c >> 3) == 30 ? 4 : 1;
            if (n == 3 && i + 2 < p.size()) {
                unsigned cp = ((c & 0x0F) << 12) | ((p[i + 1] & 0x3F) << 6) | (p[i + 2] & 0x3F);
                if (cp >= 0x3400 && cp <= 0x9FFF) return false;            // CJK ideographs
            }
            if (n == 4) return false;
            i += n;
        }
        return true;
    }
    int CENT_LIVE = 3;
    int BUDGET = 6000, KEEP = 4, RECENT = 2048;   
    int CENT = 3;
    static std::string utf8_clean(const std::string &s) {   // drop bytes that do not form complete UTF-8 characters
        std::string o; size_t i = 0;
        while (i < s.size()) {
            unsigned char c = s[i]; int n = c < 0x80 ? 1 : (c >> 5) == 6 ? 2 : (c >> 4) == 14 ? 3 : (c >> 3) == 30 ? 4 : 0;
            bool ok = n > 0 && i + n <= s.size(); for (int k = 1; ok && k < n; k++) ok = ((unsigned char)s[i + k] >> 6) == 2;
            if (ok) { o.append(s, i, n); i += n; } else i++;
        }
        return o;
    }
    static bool is_thought(const std::string &k) { return k == "thought" || k == "note"; }
    // ---- page library (duo_rt24) ----
    bool LIB = false; int LIBSEQ = 4, LIB_CAP = 40000, LIB_RESTORE = 1024, LIB_PAGES = 4, LIB_NB = 1; double LIB_MIN = 2.0;
    
    // with its LIB_NB nearest library neighbours on each side in time (event order), as EM-LLM's contiguity buffer
    struct Page { int ev; std::vector<std::pair<int,int>> ranges; bool restored = false; int ntok = 0; int recalls = 0, last_turn = 0, level = 0; std::set<int> gone; };   // rt30: gone = positions shrink() deleted (review #31)
    
    // the memory recalled least (then least recently, in heard turns) loses half of its body tokens - punctuation first,
    // then filler words, digits and content words last; after LIB_LEVELS halvings it goes whole. Being recalled counts
    // as use. The kept tokens' KV still carry what the dropped ones said (shift_test 12-25), so a thinned memory is fuzzy.
    int heard_turns = 0, LIB_LEVELS = 3; double LIB_C = 8.0;
    std::vector<int> heard_idx_of_ev;   // rt28: heard-turn number of each event (-1 for other kinds), for the trunk_window log
    int oldest_whole_heard() { for (size_t i = 0; i < events.size(); i++) if (events[i].kind == "heard" && !events[i].pruned && !events[i].gone) return heard_idx_of_ev[i]; return heard_turns; }
    std::vector<Page> pages; std::map<int, int> page_of_ev;
    std::map<int, std::vector<float>> evK;     // event index -> keys, [token][global layer][kv head][128]
    std::vector<float> lastQ;                  // last heard body: [token][global layer][kv head][128], mean of each 16-head group
    struct LibAdd { Ev *e; int lo, hi; bool whole; }; std::vector<LibAdd> lib_pend;
    void store_capture(int ei, int n, int nh, int nb, bool heard) {
        const size_t KR = KV_H * HD, QR = Q_H * HD;
        bool ok = !g_cap.bad; for (int g = 0; g < NG && ok; g++) ok = g_cap.K[g].size() == (size_t)n * KR && (!heard || g_cap.Q[g].size() == (size_t)n * QR);
        if (!ok) { logj("memory_error", "key capture incomplete for event " + std::to_string(ei) + ": n=" + std::to_string(n) + " K0=" + std::to_string(g_cap.K[0].size() / KR) +
                         " Q0=" + std::to_string(g_cap.Q[0].size() / QR) + " " + g_cap.why); return; }
        std::vector<float> k((size_t)n * NG * KR);
        for (int i = 0; i < n; i++) for (int g = 0; g < NG; g++) memcpy(&k[((size_t)i * NG + g) * KR], &g_cap.K[g][(size_t)i * KR], KR * sizeof(float));
        evK[ei] = std::move(k);
        if (heard) {
            lastQ.assign((size_t)nb * NG * KR, 0.f);
            for (int i = 0; i < nb; i++) for (int g = 0; g < NG; g++) for (int h = 0; h < Q_H; h++)
                for (int d = 0; d < HD; d++) lastQ[(((size_t)i * NG + g) * KV_H + h / (Q_H / KV_H)) * HD + d] += g_cap.Q[g][(size_t)(nh + i) * QR + h * HD + d] / (Q_H / KV_H);
        }
    }
    
    
    // back. (They were kept out because the old English reasoning crowded the budget; cfirst notes are short.)
    void lib_add(Ev *e, int lo, int hi, bool whole) { if (LIB && e->kind != "thought" && hi > lo) lib_pend.push_back({e, lo, hi, whole}); }
    void lib_commit() {
        auto mem = llama_get_memory(ctx);
        for (auto &la : lib_pend) {
            int ei = (int)(la.e - events.data()); auto it = page_of_ev.find(ei);
            if (it == page_of_ev.end()) { pages.push_back({ei, {}}); pages.back().last_turn = heard_turns; it = page_of_ev.emplace(ei, (int)pages.size() - 1).first; }
            Page &pg = pages[it->second];
            if (la.whole) {   // rt30: a whole commit after an earlier halving must skip the tokens shrink() already deleted
                pg.ranges.clear();
                for (int q = la.e->start; q < la.e->end; q++) { if (pg.gone.count(q)) continue; if (!pg.ranges.empty() && pg.ranges.back().second == q) pg.ranges.back().second++; else pg.ranges.push_back({q, q + 1}); }
            } else pg.ranges.push_back({la.lo, la.hi});
            pg.ntok = 0; for (auto &r : pg.ranges) pg.ntok += r.second - r.first;
        }
        lib_pend.clear();
        int total = 0; for (auto &pg : pages) total += pg.ev >= 0 ? pg.ntok : 0;
        int shrunk = 0, dropped = 0;
        while (total > LIB_CAP) {
            int v = -1;
            for (size_t pi = 0; pi < pages.size(); pi++) {
                const Page &pg = pages[pi]; if (pg.ev < 0 || pg.ntok == 0) continue;
                if (v < 0 || std::make_pair(pg.recalls, pg.last_turn) < std::make_pair(pages[v].recalls, pages[v].last_turn)) v = (int)pi;
            }
            if (v < 0) break;
            total -= shrink(v, shrunk, dropped);
        }
        if (shrunk || dropped) logj("memory_shrink", std::to_string(shrunk) + " memories thinned, " + std::to_string(dropped) + " forgotten whole; memory now " + std::to_string(total) + " tokens");
        for (auto it = evK.begin(); it != evK.end();) {                    // keys of thoughts and of fully gone non-library events are not needed
            const Ev &e = events[it->first]; bool lib = page_of_ev.count(it->first);
            if (!lib && (e.gone || (is_thought(e.kind) && e.pruned))) it = evK.erase(it); else ++it;
        }
    }
    // halve one memory's body (or forget it whole at the last level); returns the number of tokens freed
    int shrink(int pi, int &shrunk, int &dropped) {
        static const std::set<std::string> STOP = {"a","an","the","and","or","of","to","at","in","on","for","by","as","is","are","was","were","be","it","this","that","I","you","we","they","so","then","just","also"};
        auto mem = llama_get_memory(ctx); Page &pg = pages[pi]; const Ev &e = events[pg.ev];
        std::vector<int> body;   // header tokens and the end token stay; only body tokens can go
        for (auto &r : pg.ranges) for (int q = r.first; q < r.second; q++) if (q >= e.hdr_end && q < e.end - 1) body.push_back(q);
        int before = pg.ntok;
        if (pg.level >= LIB_LEVELS || (int)body.size() <= 4) {
            for (auto &r : pg.ranges) { llama_memory_seq_rm(mem, LIBSEQ, r.first, r.second); if (pg.restored) llama_memory_seq_rm(mem, 0, r.first, r.second); }
            evK.erase(pg.ev); page_of_ev.erase(pg.ev); pg.ev = -1; pg.restored = false; pg.ranges.clear(); pg.ntok = 0; dropped++; return before;
        }
        auto prio = [&](int q) { std::string pc = piece(trunk_tok[q]); if (is_punct(trunk_tok[q])) return 0;
            for (char c : pc) if (c >= '0' && c <= '9') return 3;
            std::string t = pc; while (!t.empty() && t[0] == ' ') t.erase(0, 1); return STOP.count(t) ? 1 : 2; };
        std::vector<int> ord = body; std::stable_sort(ord.begin(), ord.end(), [&](int a, int b) { int pa = prio(a), pb = prio(b); return pa != pb ? pa < pb : a > b; });
        std::set<int> drop(ord.begin(), ord.begin() + body.size() / 2);
        for (int q : drop) { llama_memory_seq_rm(mem, LIBSEQ, q, q + 1); if (pg.restored) llama_memory_seq_rm(mem, 0, q, q + 1); pg.gone.insert(q); }
        std::vector<std::pair<int,int>> nr;   // rebuild the ranges from what is left
        for (auto &r : pg.ranges) for (int q = r.first; q < r.second; q++) { if (drop.count(q)) continue; if (!nr.empty() && nr.back().second == q) nr.back().second++; else nr.push_back({q, q + 1}); }
        pg.ranges = nr; pg.ntok = 0; for (auto &r : nr) pg.ntok += r.second - r.first; pg.level++; shrunk++;
        return before - pg.ntok;
    }
    int content_tokens(const Page &pg) { const Ev &e = events[pg.ev]; int n = 0;
        for (auto &r : pg.ranges) for (int q = r.first; q < r.second; q++) if (q >= e.hdr_end && q < e.end - 1 && !is_punct(trunk_tok[q])) n++; return n; }
    int restored_tokens() { int n = 0; for (auto &pg : pages) if (pg.restored) n += pg.ntok; return n; }
    void restore(int pi) { auto mem = llama_get_memory(ctx); Page &pg = pages[pi]; if (pg.ev < 0) return; for (auto &r : pg.ranges) llama_memory_seq_cp(mem, LIBSEQ, 0, r.first, r.second); pg.restored = true; }
    std::vector<int> unrestore_all() {
        auto mem = llama_get_memory(ctx); std::vector<int> was;
        for (size_t pi = 0; pi < pages.size(); pi++) if (pages[pi].restored) { for (auto &r : pages[pi].ranges) llama_memory_seq_rm(mem, 0, r.first, r.second); pages[pi].restored = false; was.push_back((int)pi); }
        return was;
    }
    std::string page_text(const Page &pg) { std::string t; for (auto &r : pg.ranges) for (int q = r.first; q < r.second; q++) t += piece(trunk_tok[q]); return utf8_clean(t); }
    // score every library page against the last heard line; restore the ones with far more than their share of attention
    void lib_select() {
        unrestore_all(); if (!LIB || lastQ.empty()) return;
        double t0 = now_s(); const size_t KR = KV_H * HD;
        std::vector<const float *> key; std::vector<int> src;       // one entry per library token
        for (size_t pi = 0; pi < pages.size(); pi++) {
            const Page &pg = pages[pi]; if (pg.ev < 0) continue; auto it = evK.find(pg.ev); if (it == evK.end()) continue;
            const Ev &e = events[pg.ev];
            for (auto &r : pg.ranges) for (int q = r.first; q < r.second; q++) { key.push_back(&it->second[(size_t)(q - e.start) * NG * KR]); src.push_back((int)pi); }
        }
        const int L = (int)key.size(), nq = (int)(lastQ.size() / (NG * KR)); if (L == 0 || nq == 0) return;
        const float sc = 1.0f / std::sqrt((float)HD);
        // per (global layer, kv head): for each query token a softmax over all library tokens; a page's mass is the max over
        // query tokens of the mass on its tokens; the page score is the mean of that over the 26 (layer, head) pairs
        std::vector<std::vector<double>> part(NG * KV_H, std::vector<double>(pages.size(), 0.));
        auto job = [&](int j) {
            int g = j / KV_H, h = j % KV_H; std::vector<double> lg(L), best(pages.size(), 0.), m(pages.size());
            for (int qi = 0; qi < nq; qi++) {
                const float *qv = &lastQ[(((size_t)qi * NG + g) * KV_H + h) * HD]; double mx = -1e30;
                for (int t = 0; t < L; t++) { const float *kv = key[t] + ((size_t)g * KV_H + h) * HD; float d = 0; for (int x = 0; x < HD; x++) d += qv[x] * kv[x]; lg[t] = d * sc; mx = std::max(mx, lg[t]); }
                double z = 0; for (int t = 0; t < L; t++) { lg[t] = std::exp(lg[t] - mx); z += lg[t]; }
                std::fill(m.begin(), m.end(), 0.); for (int t = 0; t < L; t++) m[src[t]] += lg[t] / z;
                for (size_t pi = 0; pi < pages.size(); pi++) best[pi] = std::max(best[pi], m[pi]);
            }
            part[j] = best;
        };
        std::vector<std::thread> th; for (int j = 0; j < NG * KV_H; j++) { th.emplace_back(job, j); if (th.size() == 8) { for (auto &x : th) x.join(); th.clear(); } }
        for (auto &x : th) x.join();
        std::vector<std::pair<double,int>> rank;
        for (size_t pi = 0; pi < pages.size(); pi++) {
            if (pages[pi].ev < 0 || pages[pi].ntok == 0) continue; double s = 0; for (auto &pp : part) s += pp[pi]; s /= part.size();
            rank.push_back({s * L / ((double)pages[pi].ntok + LIB_C), (int)pi});   // share of attention over its length, smoothed by LIB_C
            
        }
        std::sort(rank.rbegin(), rank.rend());
        int used = 0, n = 0, nb = 0; std::string out;
        for (auto &rp : rank) {
            if (rp.first < LIB_MIN || n >= LIB_PAGES) break;
            const Page &pg = pages[rp.second]; if (pg.restored || used + pg.ntok > LIB_RESTORE) continue;
            restore(rp.second); used += pg.ntok; n++; pages[rp.second].recalls++; pages[rp.second].last_turn = heard_turns;   // rt26: being recalled is use
            char b[64]; snprintf(b, sizeof b, "%.1f", rp.first); out += std::string(n > 1 ? " | " : "") + "x" + b + " " + page_text(pg).substr(0, 120);
            // neighbours in time: the nearest library pages before and after this event
            auto it = page_of_ev.find(pg.ev);
            auto lo = it, hi = it;
            for (int k = 0; k < LIB_NB; k++) {
                if (lo != page_of_ev.begin()) { --lo; Page &q = pages[lo->second]; if (!q.restored && q.ev >= 0 && used + q.ntok <= LIB_RESTORE) { restore(lo->second); used += q.ntok; nb++; out += " [prev:" + page_text(q).substr(0, 60) + "]"; } }
                if (hi != page_of_ev.end()) { ++hi; if (hi != page_of_ev.end()) { Page &q = pages[hi->second]; if (!q.restored && q.ev >= 0 && used + q.ntok <= LIB_RESTORE) { restore(hi->second); used += q.ntok; nb++; out += " [next:" + page_text(q).substr(0, 60) + "]"; } } }
            }
        }
        char tb[96]; snprintf(tb, sizeof tb, " (library %d tokens in %zu pages, %.0f ms)", L, rank.size(), 1000 * (now_s() - t0));
        logj("lib_restore", std::to_string(n) + " pages + " + std::to_string(nb) + " neighbours, " + std::to_string(used) + " tokens" + tb + (out.empty() ? "" : ": " + out));
    }
    // memory: thin out the oldest events' bodies when the trunk gets long.
    // Level 1: keep high-surprisal tokens raw, merge the rest into CENT centres (repeated T times). Level 2 (when level 1
    // cannot reach the budget): oldest already-compressed events lose everything after KEEP, in the same kind order.
    void prune() {
        if (MEM) return;   // MEM: old text is handled by mem_handover() / mem_poll(), called once per loop iteration
        auto mem = llama_get_memory(ctx);
        std::vector<Plan> sel; int est = live_tokens();
        
        // so the memory budget is spent on what it heard and said. Done every prune, whatever the budget.
        if (DROP_THOUGHTS)
            for (auto &e : events)
                if (is_thought(e.kind) && !e.gone && e.end <= trunk_end - RECENT) {
                    int cur = e.pruned ? (e.hdr_end - e.start + e.live + 1) : (e.end - e.start);
                    est -= cur; sel.push_back(Plan{&e, {}, {}, 0, 0, 3});
                }
        for (const char *kind : {"thought", "note", "said", "said_cut", "heard"})
            for (auto &e : events) {
                if (est <= BUDGET) break;
                if (e.pruned || e.gone || e.kind != kind || e.end > trunk_end - RECENT || (DROP_THOUGHTS && is_thought(e.kind))) continue;
                Plan p = make_plan(e); int gain = (int)p.mask.size() - p.nk - p.T;
                if (gain > 0) { est -= gain; sel.push_back(std::move(p)); }
            }
        
        // carriers; an event is deleted down to KEEP only once it has no raw tokens and at most one carrier left
        std::vector<char> chosen(events.size(), 0);
        // one blur step per event per prune (review rev1225i #1: extra passes could not free anything)
            for (size_t ei = 0; ei < events.size() && est > BUDGET; ei++) {
                Ev &e = events[ei];
                if (!e.pruned || e.gone || e.live <= KEEP || chosen[ei] || e.end > trunk_end - RECENT) continue;
                int r = nraw(e), T = (int)e.carpos.size();
                if (r == 0 && T <= 1) { est -= e.live - KEEP; sel.push_back(Plan{&e, {}, {}, 0, 0, 2}); chosen[ei] = 1; continue; }
                int keep_r = 0; std::vector<std::vector<int>> g2;
                if (!e.score.empty()) {                            // NOVEL: groups its words were used in since compression move up
                    auto gs = [&](const std::vector<int> &g) { float m = -1e30f; for (int q : g) m = std::max(m, e.score[q - e.start]); return m; };
                    std::stable_sort(e.groups.begin(), e.groups.end(), [&](const std::vector<int> &x, const std::vector<int> &y) { return gs(x) > gs(y); });
                }
                int ng = (int)e.groups.size() / 2;                // rev1225i #3: halve by groups, the top groups stay whole
                for (int gi = 0; gi < ng; gi++) { g2.push_back(e.groups[gi]); keep_r += e.groups[gi].size(); }
                int T2 = T > 1 ? std::max(1, T / 2) : T;
                est -= (r - keep_r) + (T - T2); sel.push_back(Plan{&e, {}, g2, keep_r, T2, 1}); chosen[ei] = 1;
            }
        // level 3: each deleted message still holds header + KEEP + end token (~10 cells), so over a long run the stubs
        // alone outgrow the budget (chatrt31: +373 at turn 252). Oldest stubs then go whole: its words first, then heard.
        // (duo_rt15: strict age order, so the gap opens right after the system prompt, where the marker goes)
        for (size_t ei = 0; ei < events.size() && est > BUDGET; ei++) {
            Ev &e = events[ei];
            if (e.gone || !e.pruned || e.live > KEEP || chosen[ei] || is_thought(e.kind) || e.end > trunk_end - RECENT) continue;
            est -= e.hdr_end - e.start + e.live + 1; sel.push_back(Plan{&e, {}, {}, 0, 0, 3}); chosen[ei] = 1; forgot_now = true;
        }
        if (sel.empty()) { if (live_tokens() > BUDGET) logj("memory_over_budget", std::to_string(live_tokens() - BUDGET)); return; }
        // the sequence state is read only when some event is really merged (plain deletes need only seq_rm)
        bool need_state = false; for (auto &p : sel) if (p.mode == 0 && !(p.T == 0 && p.nk == 0)) need_state = true;
        size_t sz = 0; std::vector<uint8_t> buf, orig; BaseView bv;
        if (need_state) {
            sz = llama_state_seq_get_size(ctx, 0); buf.resize(sz);
            if (sz == 0) { logj("memory_error", "empty KV state"); return; }
            if (llama_state_seq_get_data(ctx, buf.data(), sz, 0) != sz) { logj("memory_error", "get_data"); return; }
            bv = parse_base(buf, 0);
            if (!bv.ok) { logj("memory_error", "unsupported KV layout; nothing pruned"); return; }
            orig = buf;
        }
        std::vector<std::pair<int,int>> drop;                // position ranges to delete after the write-back
        std::vector<std::pair<Ev*,int>> upd;                 // bookkeeping, applied only after the whole transaction succeeded
        std::vector<std::string> kept_logs;
        int merged = 0, evicted = 0, halved = 0, skipped = 0, raw = 0, cars = 0;
        std::vector<Ev*> gone; std::vector<std::pair<Ev*, std::vector<std::vector<int>>>> halved_g; std::vector<std::pair<Ev*, std::vector<int>>> halved_c;
        for (auto &p : sel) {
            Ev *e = p.e; int a = e->hdr_end + KEEP, b = e->end - 1;
            if (p.mode == 3) { drop.push_back({e->start, e->end}); lib_add(e, e->start, e->end, true); gone.push_back(e); evicted++; continue; }
            if (p.mode == 2) { drop.push_back({a, b}); lib_add(e, a, b, false); upd.push_back({e, KEEP}); halved_g.push_back({e, {}}); halved_c.push_back({e, {}}); evicted++; continue; }
            if (p.mode == 1) {                                  // halve: delete the dropped raw groups and the tail carriers
                std::vector<char> keep(b - a, 0); for (auto &g : p.groups) for (int q : g) keep[q - a] = 1;
                std::vector<int> c2; int T0 = (int)e->carpos.size();   // rev1225i #2: evenly spaced, not a prefix (keeps every centre's share)
                for (int jj = 0; jj < p.T; jj++) c2.push_back(e->carpos[(size_t)((2LL * jj + 1) * T0 / (2LL * p.T))]);
                for (int q : c2) keep[q - a] = 1;
                for (int q = 0; q < b - a;) { if (keep[q]) { q++; continue; } int r = q; while (r < b - a && !keep[r]) r++; drop.push_back({a + q, a + r}); q = r; }
                upd.push_back({e, KEEP + p.nk + p.T}); halved_g.push_back({e, p.groups}); halved_c.push_back({e, c2}); halved++; continue;
            }
            if (p.T == 0 && p.nk == 0) { drop.push_back({a, b}); lib_add(e, a, b, false); upd.push_back({e, KEEP}); halved_g.push_back({e, {}}); halved_c.push_back({e, {}}); evicted++; continue; }
            std::vector<int> idx; for (uint32_t i = 0; i < bv.cells; i++) if (bv.pos[i] >= a && bv.pos[i] < b) idx.push_back(i);
            // review rev1225f #3: cells are serialised in physical order, not position order; sort, and the body must be complete
            std::sort(idx.begin(), idx.end(), [&](int x, int y) { return bv.pos[x] < bv.pos[y]; });
            if ((int)idx.size() != b - a || (int)p.mask.size() != b - a) { skipped++; continue; }
            std::vector<int> ridx; for (int q = 0; q < b - a; q++) if (!p.mask[q]) ridx.push_back(idx[q]);
            if ((int)ridx.size() <= p.T) { skipped++; continue; }
            std::vector<int> car; std::vector<char> is_car(b - a, 0);
            std::vector<int> cp;
            for (int c = 0; c < p.T; c++) { int k = ridx[(size_t)((long)c * ridx.size() / p.T)]; car.push_back(k); is_car[bv.pos[k] - a] = 1; cp.push_back(bv.pos[k]); }
            halved_g.push_back({e, p.groups}); halved_c.push_back({e, cp});
            for (uint32_t l = 0; l < bv.n_layer; l++) merge_layer(buf, bv.koff[l], bv.voff[l], bv.k_row, bv.v_row, ridx, car, CENT);
            for (int q = 0; q < b - a;) {                       // delete every run of positions that is neither kept nor a carrier
                if (p.mask[q] || is_car[q]) { q++; continue; }
                int r = q; while (r < b - a && !p.mask[r] && !is_car[r]) r++; drop.push_back({a + q, a + r}); q = r;
            }
            if (KEEPF > 0 && kept_log_kind[e->kind]++ < 20) {   // up to 20 samples per kind   // kept runs, each cleaned to valid UTF-8 (rev1225h #2)
                std::string txt, run;
                for (int q = 0; q <= b - a; q++) {
                    if (q < b - a && p.mask[q]) { run += piece(trunk_tok[a + q]); continue; }
                    if (!run.empty()) { if (!txt.empty()) txt += " | "; txt += utf8_clean(run); run.clear(); }
                }
                kept_logs.push_back(e->kind + " @" + std::to_string(e->start) + " body=" + std::to_string(b - a) + " raw=" + std::to_string(p.nk) +
                                    " carriers=" + std::to_string(p.T) + ": " + txt.substr(0, 400));
            }
            raw += p.nk; cars += p.T; upd.push_back({e, KEEP + p.nk + p.T}); merged++;
        }
        bool ok = true;
        std::vector<int> was_restored = unrestore_all();             // drops must not cut into restored pages
        for (auto &la : lib_pend) llama_memory_seq_cp(mem, 0, LIBSEQ, la.lo, la.hi);   // cells stay, now owned by the library too
        if (merged) { ok = llama_memory_seq_rm(mem, 0, -1, -1); ok = ok && llama_state_seq_set_data(ctx, buf.data(), sz, 0) == sz; }
        for (auto &r : drop) { if (!ok) break; ok = llama_memory_seq_rm(mem, 0, r.first, r.second); }
        if (!ok) { lib_pend.clear(); for (int pi : was_restored) restore(pi); }
        if (!ok && orig.empty()) { logj("memory_error", "seq_rm failed (plain delete, no snapshot)"); return; }
        if (!ok) {
            if (!llama_memory_seq_rm(mem, 0, -1, -1) || llama_state_seq_set_data(ctx, orig.data(), sz, 0) != sz) { fprintf(stderr, "fatal: KV rollback failed\n"); exit(1); }
            logj("memory_error", "prune failed; rolled back"); return;
        }
        lib_commit(); for (int pi : was_restored) restore(pi);
        for (auto &u : upd) { u.first->pruned = true; u.first->live = u.second; }
        for (auto *g : gone) { g->gone = true; g->pruned = true; g->live = 0; g->groups.clear(); g->carpos.clear(); }
        for (auto &h : halved_g) h.first->groups = h.second;
        for (auto &h : halved_c) h.first->carpos = h.second;
        for (auto &k : kept_logs) { logj("memory_kept", utf8_clean(k)); kept_log++; }
        if (skipped) logj("memory_error", std::to_string(skipped) + " events skipped: body cells incomplete");
        pruned_now = !upd.empty() || !gone.empty();
        if (live_tokens() > BUDGET) logj("memory_over_budget", std::to_string(live_tokens() - BUDGET));
        if (forgot_now) { forgot_now = false; if (!LIB) place_marker(); }   
        logj("memory", "merged " + std::to_string(merged) + " (raw " + std::to_string(raw) + ", carriers " + std::to_string(cars) + ") / halved " + std::to_string(halved) + " / evicted " +
             std::to_string(evicted) + " event bodies");
    }
    // ---------- MEM: compressed memory of the external side process (duo_rt31; logic copied from mem_chat.cpp) ----------
    bool MEM = false, MEM_LOGC = false; std::string MEMDIR; int SEG = 2048;
    std::vector<llama_token> mem_sys;                 // ids of MEM/sys.txt: the ONE system prompt the side process was trained with
    int mem_nseg = 0; bool mem_pending = false; double mem_t0 = 0;   // next segment number; segment mem_nseg handed over at mem_t0, answer not applied yet
    std::vector<std::pair<int,int>> mem_holes;        // per segment: the position range its events left in the trunk
    std::map<int, std::pair<int,int>> memmap; std::vector<float> posbias;   // segment -> (first position, cells) of its memory block now in the trunk; attention bias per position
    struct MemSeg { int n; std::string text; int turn0, turn1; };   // archive for the retrieval hook: plain text, first / last heard-turn number
    std::vector<MemSeg> mem_arch;
    int mem_cells() { int c = 0; for (auto &kvp : memmap) c += kvp.second.second; return c; }
    // any failure: log it and fall back to duo_rt30's prune() for the rest of the run (never exit). Memory cells already
    // in the trunk stay; the forgetting marker would be decoded onto their positions, so it is not placed any more.
    void mem_off(const std::string &why) {
        MEM = false; mem_pending = false; if (!memmap.empty()) marker_done = true;
        logj("memory_error", why + "; MEM mode is off for the rest of the run");
    }
    // hand the oldest whole events (about SEG tokens) to the side process and delete their cells at once.
    // Thoughts / notes inside the range are deleted with it but are not part of the segment text.
    bool mem_handover() {
        int raw = 0, first = -1;
        for (size_t i = 0; i < events.size(); i++) if (!events[i].gone) { if (first < 0) first = (int)i; raw += events[i].end - events[i].start; }
        if (first < 0 || raw <= SEG + RECENT) return false;
        int take = 0, last = -1; std::vector<llama_token> ids; MemSeg ms{mem_nseg, "", -1, -1};
        for (int i = first; i < (int)events.size(); i++) {
            Ev &e = events[i]; if (e.gone) continue;
            if (e.end > trunk_end - RECENT) break;                       // the recent window is never handed over
            if (!is_thought(e.kind)) {
                const int len = e.end - e.start; if (take && take + len > SEG) break;
                take += len; ids.insert(ids.end(), trunk_tok.begin() + e.start, trunk_tok.begin() + e.end);
                std::string body; for (int q = e.hdr_end; q < e.end - 1; q++) body += piece(trunk_tok[q]);
                ms.text += std::string(e.kind == "heard" ? "User: " : "Assistant: ") + utf8_clean(body) + "\n";
                if (heard_idx_of_ev[i] >= 0) { if (ms.turn0 < 0) ms.turn0 = heard_idx_of_ev[i]; ms.turn1 = heard_idx_of_ev[i]; }
            }
            last = i;
        }
        if (take == 0) return false;
        const std::string sn = std::to_string(mem_nseg); const int a = events[first].start, b = events[last].end;
        // answers of an earlier run in the same directory would be injected as if they were this run's
        if (file_exists(MEMDIR + "/state_" + sn + ".kv")) { mem_off("stale " + MEMDIR + "/state_" + sn + ".kv from an earlier run"); return false; }
        { std::ofstream o(MEMDIR + "/seg_" + sn + ".ids"); for (auto t : ids) o << t << ' '; if (!o) { mem_off("cannot write " + MEMDIR + "/seg_" + sn + ".ids"); return false; } }
        { std::ofstream o(MEMDIR + "/seg_" + sn + ".ids.done"); o << 1; if (!o) { mem_off("cannot write " + MEMDIR + "/seg_" + sn + ".ids.done"); return false; } }
        llama_memory_seq_rm(llama_get_memory(ctx), 0, a, b);
        for (int i = first; i <= last; i++) { Ev &e = events[i]; e.gone = true; e.pruned = true; e.live = 0; e.groups.clear(); e.carpos.clear(); }
        mem_holes.push_back({a, b}); mem_arch.push_back(ms); mem_pending = true; mem_t0 = now_s();
        logj("memory_handover", "segment " + sn + ": positions " + std::to_string(a) + "-" + std::to_string(b) + " (" + std::to_string(take) + " tokens, heard turns " +
             std::to_string(ms.turn0) + "-" + std::to_string(ms.turn1) + ") handed over");
        return true;
    }
    // non-blocking: apply the answer for the pending segment if it is there. Returns true when the trunk's cells changed
    // (the caller re-places the branches). The update is INCREMENTAL as in mem_chat: only dirty blocks are re-injected.
    bool mem_poll() {
        if (!mem_pending) return false;
        const std::string sn = std::to_string(mem_nseg), kp = MEMDIR + "/state_" + sn + ".kv", jp = MEMDIR + "/state_" + sn + ".json";
        auto late = [&]() { if (now_s() - mem_t0 > 120) mem_off("side process did not answer for segment " + sn + " in 120 s"); return false; };
        if (!file_exists(kp) || !file_exists(jp)) return late();
        const double t_ap = now_s(); auto mem = llama_get_memory(ctx); const bool logc = MEM_LOGC;
        const int n0 = (int)mem_sys.size(); const llama_token PH = mem_sys[n0 - 1];
        std::ifstream jf(jp); std::string js((std::istreambuf_iterator<char>(jf)), std::istreambuf_iterator<char>());
        { size_t z = js.find_last_not_of(" \t\r\n"); if (z == std::string::npos || js[z] != '}' || js.find("\"blocks\"") == std::string::npos) return late(); }   // still being written
        struct Blk { int seg, count, dirty; }; std::vector<Blk> blk; std::set<int> alive;
        for (size_t q = js.find("\"blocks\""); (q = js.find("\"seg\":", q)) != std::string::npos; q++) {
            const size_t qc = js.find("\"count\":", q), qd = js.find("\"dirty\":", q); if (qc == std::string::npos || qd == std::string::npos) return late();
            Blk b; b.seg = atoi(js.c_str() + q + 6); b.count = atoi(js.c_str() + qc + 8); b.dirty = atoi(js.c_str() + qd + 8); blk.push_back(b); alive.insert(b.seg); }
        std::ifstream kf(kp, std::ios::binary); int32_t hd[4]; kf.read((char *)hd, 16); if (!kf) return late();   // still being written
        const int n = hd[0]; if (hd[1] != 13 || hd[2] != 256 || n < 0 || n > 1000000) { mem_off("bad state file " + kp); return false; }
        std::vector<uint8_t> kv((size_t)n * 512 * 26); kf.read((char *)kv.data(), kv.size()); if (!kf) return late();
        kperm(kv, n); std::vector<Blk> dirty; int tot = 0; for (auto &x : blk) if (x.dirty) { if (x.count < 0) x.count = 0; dirty.push_back(x); tot += x.count; }
        if (tot != n) { mem_off("segment " + sn + ": dirty blocks hold " + std::to_string(tot) + " cells, file " + std::to_string(n)); return false; }
        int n_ = n; std::vector<float> cellbias(n, 0.f); std::vector<int> bcells; for (auto &d : dirty) bcells.push_back(d.count);
        if (logc) {   // one cell per merged token, + log(count) in the attention mask (patched library) instead of `count` copies
            std::vector<int> first, cnt, src; int bi = 0, used = 0;
            for (int i = 0; i < n; i++) {
                while (bi < (int)dirty.size() && i >= used + dirty[bi].count) { used += dirty[bi].count; bi++; }
                const bool same = i && src.back() == bi && !memcmp(&kv[(size_t)i * 512], &kv[(size_t)(i - 1) * 512], 512) && !memcmp(&kv[((size_t)13 * n + i) * 512], &kv[((size_t)13 * n + i - 1) * 512], 512);
                if (same) cnt.back()++; else { first.push_back(i); cnt.push_back(1); src.push_back(bi); }
            }
            const int m = (int)first.size(); std::vector<uint8_t> kv2((size_t)m * 512 * 26);
            for (int l = 0; l < 26; l++) for (int i = 0; i < m; i++) memcpy(&kv2[((size_t)l * m + i) * 512], &kv[((size_t)l * n + first[i]) * 512], 512);
            std::fill(bcells.begin(), bcells.end(), 0); cellbias.clear(); for (int i = 0; i < m; i++) { bcells[src[i]]++; cellbias.push_back(std::log((float)cnt[i])); }
            kv.swap(kv2); n_ = m;
        }
        // every check that needs no KV access comes before the first change to the trunk
        std::vector<int> off(dirty.size()); { int o_ = n0; for (size_t i = 0; i < dirty.size(); i++) { off[i] = o_; o_ += bcells[i]; } }
        for (size_t i = 0; i < dirty.size(); i++) {
            if (dirty[i].seg < 0 || dirty[i].seg >= (int)mem_holes.size()) { mem_off("segment " + sn + ": block of unknown segment " + std::to_string(dirty[i].seg)); return false; }
            const int ha = mem_holes[dirty[i].seg].first, hb = mem_holes[dirty[i].seg].second;
            if (bcells[i] > hb - ha) { mem_off("block of segment " + std::to_string(dirty[i].seg) + " (" + std::to_string(bcells[i]) + " cells) does not fit its hole (" + std::to_string(hb - ha) + ")"); return false; }
            // the moves below cannot collide only when the shift (hole - scratch position) never decreases: blocks oldest first
            if (i && ha - off[i] < mem_holes[dirty[i - 1].seg].first - off[i - 1]) { mem_off("segment " + sn + ": dirty blocks are not in segment order"); return false; }
        }
        auto drop_cells = [&](int seg) { auto it = memmap.find(seg); if (it == memmap.end()) return; llama_memory_seq_rm(mem, 0, it->second.first, it->second.first + it->second.second);
            for (int j = 0; j < it->second.second; j++) if (it->second.first + j < (int)posbias.size()) posbias[it->second.first + j] = 0.f; memmap.erase(it); };
        { std::vector<int> gone; for (auto &kvp : memmap) if (!alive.count(kvp.first)) gone.push_back(kvp.first); for (int g : gone) drop_cells(g); }
        for (auto &d : dirty) drop_cells(d.seg);
        if (n_ > 0) {
            // scratch sequence 3 (free here: place_marker() uses it only inside prune(), which is off in MEM mode): a fresh
            // copy of the trained system prompt + placeholders, never shared with another sequence while its state is read / set
            auto dec3 = [&](const std::vector<llama_token> &t, int pos) {   // like decode_seq, but a failure must not exit the engine
                for (size_t i = 0; i < t.size(); i += 256) {
                    batch.n_tokens = 0; size_t nn = std::min<size_t>(256, t.size() - i);
                    for (size_t j = 0; j < nn; j++) { int k = batch.n_tokens++; batch.token[k] = t[i + j]; batch.pos[k] = pos + (int)(i + j); batch.n_seq_id[k] = 1; batch.seq_id[k][0] = 3; batch.logits[k] = 0; }
                    if (llama_decode(ctx, batch) != 0) return false;
                }
                return true; };
            llama_memory_seq_rm(mem, 3, -1, -1); std::string err; size_t sz = 0; std::vector<uint8_t> buf; BaseView bv; std::vector<int> idx;
            if (!dec3(mem_sys, 0) || !dec3(std::vector<llama_token>(n_, PH), n0)) err = "scratch decode failed";
            if (err.empty()) { sz = llama_state_seq_get_size(ctx, 3); buf.resize(sz); if (sz == 0 || llama_state_seq_get_data(ctx, buf.data(), sz, 3) != sz) err = "get_data failed"; }
            if (err.empty()) { bv = parse_base(buf, 3); if (!bv.ok) err = "unsupported KV layout"; }
            if (err.empty()) {
                for (uint32_t i = 0; i < bv.cells; i++) if (bv.pos[i] >= n0) idx.push_back(i);
                std::sort(idx.begin(), idx.end(), [&](int x, int y) { return bv.pos[x] < bv.pos[y]; });
                if ((int)idx.size() != n_) err = "found " + std::to_string(idx.size()) + " placeholder cells, want " + std::to_string(n_);
            }
            if (err.empty()) {
                for (int l = 0; l < 13; l++) for (int i = 0; i < n_; i++) {
                    memcpy(&buf[bv.koff[l] + (size_t)idx[i] * 512], &kv[((size_t)l * n_ + i) * 512], 512);
                    memcpy(&buf[bv.voff[l] + (size_t)idx[i] * 512], &kv[((size_t)(13 + l) * n_ + i) * 512], 512);
                }
                if (!llama_memory_seq_rm(mem, 3, -1, -1) || llama_state_seq_set_data(ctx, buf.data(), sz, 3) != sz) err = "set_data failed";
            }
            if (!err.empty()) { llama_memory_seq_rm(mem, 3, -1, -1); mem_off("segment " + sn + ": " + err); return true; }   // old dirty blocks are already gone: the branches must re-sync
            // the changed blocks into the holes of their own segments. mem_chat: last block first, only upward moves (always so
            // when the engine's system prompt is at least as long as MEM/sys.txt). A shorter engine prompt gives downward
            // moves for the first blocks: those go first, in ascending order, after the scratch system prompt is removed.
            if (mem_holes[dirty[0].seg].first < off[0]) llama_memory_seq_rm(mem, 3, 0, n0);
            std::vector<int> ord;
            for (int i = 0; i < (int)dirty.size(); i++) if (mem_holes[dirty[i].seg].first < off[i]) ord.push_back(i);
            for (int i = (int)dirty.size() - 1; i >= 0; i--) if (mem_holes[dirty[i].seg].first >= off[i]) ord.push_back(i);
            for (int i : ord) {
                const int ha = mem_holes[dirty[i].seg].first, c = bcells[i]; if (c == 0) continue;
                if (ha != off[i]) llama_memory_seq_add(mem, 3, off[i], off[i] + c, ha - off[i]);
                llama_memory_seq_cp(mem, 3, 0, ha, ha + c); memmap[dirty[i].seg] = {ha, c};
                if ((int)posbias.size() < ha + c) posbias.resize(ha + c, 0.f); for (int j = 0; j < c; j++) posbias[ha + j] = logc ? cellbias[off[i] - n0 + j] : 0.f;
            }
            llama_memory_seq_rm(mem, 3, -1, -1);
        }
        if (logc) llama_mem_set_pos_bias(posbias.data(), (int)posbias.size());
        const int cells_now = mem_cells(); char ex[200];
        snprintf(ex, sizeof ex, ", \"seg\": %d, \"cells\": %d, \"blocks\": %d, \"changed_blocks\": %d, \"changed_cells\": %d, \"wait_s\": %.2f, \"apply_s\": %.2f",
                 mem_nseg, cells_now, (int)memmap.size(), (int)dirty.size(), n_, now_s() - mem_t0, now_s() - t_ap);
        logj("memory_update", "segment " + sn + ": " + std::to_string(cells_now) + " cells in " + std::to_string(memmap.size()) + " blocks (" + std::to_string(dirty.size()) + " blocks / " +
             std::to_string(n_) + " cells changed), applied " + std::to_string(now_s() - mem_t0).substr(0, 5) + " s after the hand-over", ex);
        mem_nseg++; mem_pending = false; return true;
    }
    // retrieval hook (simple first version): the archived segment sharing most character bigrams with the heard line;
    // returns the note text, up to 300 characters around its best-matching sentence
    std::string mem_retrieve(const std::string &heard, int &seg, int &best) {
        const auto Q = bigram_set(heard); seg = -1; best = 0; const MemSeg *bs = nullptr;
        for (auto &m : mem_arch) { int c = shared_bigrams(Q, m.text); if (c > best) { best = c; bs = &m; } }
        if (!bs || best < 3) return "No relevant text found.";
        seg = bs->n; const std::string &t = bs->text; size_t s0 = 0, bl = 0, bh = t.size(); int bc = -1;
        auto delim = [&](size_t i) -> size_t { return t[i] == '\n' || t[i] == '.' || t[i] == '!' || t[i] == '?' ? 1 : 0; };
        for (size_t i = 0; i < t.size();) {
            const size_t d = delim(i); if (!d && i + 1 < t.size()) { i++; continue; }
            const size_t e = d ? i + d : t.size(); int c = shared_bigrams(Q, t.substr(s0, e - s0)); if (c > bc) { bc = c; bl = s0; bh = e; } s0 = e; i = e;
        }
        std::vector<size_t> cs; for (size_t i = 0; i < t.size(); i++) if (((unsigned char)t[i] & 0xC0) != 0x80) cs.push_back(i);   // character starts
        const int N = (int)cs.size(), ia = (int)(std::lower_bound(cs.begin(), cs.end(), bl) - cs.begin()), ib = (int)(std::lower_bound(cs.begin(), cs.end(), bh) - cs.begin());
        int lo = std::max(0, ia - std::max(0, 300 - (ib - ia)) / 2), hi = std::min(N, lo + 300); lo = std::max(0, hi - 300);
        std::string ex = t.substr(cs[lo], (hi < N ? cs[hi] : t.size()) - cs[lo]); for (char &c : ex) if (c == '\n') c = ' ';
        while (!ex.empty() && ex.back() == ' ') ex.pop_back();
        // relevance floor: at least 30 % of the heard line's bigrams must occur in the excerpt (never-said questions reach ~0.27 at
        // their 90th percentile against a 19k-line archive, answerable ones 0.24 at their 10th: measured 2026-12-27 on memlong5)
        if (Q.empty() || shared_bigrams(Q, ex) < 0.3 * (double)Q.size()) { seg = -1; return "No relevant text found."; }
        return "Retrieved text: " + ex;
    }
    // MEM: end
};


// cells each sequence sees in the global-layer cache; trunk must equal live_tokens(), an active branch trunk + its tail
void check_seqs(Engine &E, bool a1, int t1, bool a2, int t2) {
    static int calls = 0; if (calls++ % 20) return;          // every 20th prune: reading three sequence states is not free
    int lv = E.live_tokens() + E.restored_tokens() + E.mem_cells(); int want[3] = {lv, a1 ? lv + t1 : 0, a2 ? lv + t2 : 0}, got[3];   // MEM: memory cells stay in the trunk after a fallback to prune()
    for (int s = 0; s < 3; s++) {
        size_t sz = llama_state_seq_get_size(E.ctx, s); std::vector<uint8_t> b(sz);
        if (sz <= 64) { got[s] = 0; continue; }
        if (llama_state_seq_get_data(E.ctx, b.data(), sz, s) != sz) { got[s] = -2; continue; }
        BaseView v = parse_base(b, s); got[s] = v.ok ? (int)v.cells : -1;
    }
    std::string out; bool ok = true;
    for (int s = 0; s < 3; s++) { out += "seq" + std::to_string(s) + "=" + std::to_string(got[s]) + "/" + std::to_string(want[s]) + " "; ok = ok && got[s] == want[s]; }
    E.logj(ok ? "memory_check" : "memory_check_mismatch", out + "trunk_end=" + std::to_string(E.trunk_end));
}

struct Branch {
    int seq; std::string header; bool active = false; int pos0 = 0;     // pos0 = trunk_end when the branch started
    std::vector<llama_token> tail; std::string text; llama_token next = -1; int logit_idx = -1; std::string prefill;
    std::string priv;   // private prefix: only this branch sees it, it never enters the trunk
    int phase = 0;      // think branch: 0 = reasoning (to=self), 1 = the conclusion that becomes the thought
};

int main(int argc, char **argv) {
    if (argc < 3) { fprintf(stderr, "usage: duo_rt model.gguf dir [budget]\n"); return 1; }
    std::string dir = argv[2];
    Engine E; if (argc > 3) E.BUDGET = atoi(argv[3]); if (argc > 4) E.RECENT = atoi(argv[4]); if (argc > 5) E.KEEP = atoi(argv[5]);
    if (argc > 6) { E.CENT = atoi(argv[6]); E.CENT_LIVE = E.CENT; }
    if (argc > 7) E.MASSF = atof(argv[7]);
    if (argc > 8) E.KEEPF = atof(argv[8]);
    if (argc > 9) E.NB = atoi(argv[9]);
    if (argc > 10) E.DROP_THOUGHTS = atoi(argv[10]) != 0;
    if (argc > 11) E.SKIP_PUNCT = atoi(argv[11]) != 0;
    if (argc > 12) E.NOVEL = atoi(argv[12]) != 0;
    if (E.CENT < 0 || (E.CENT == 0 && E.KEEPF > 0) || E.KEEP < 0 || E.RECENT < 0 || E.BUDGET <= 0 || !std::isfinite(E.MASSF) || E.MASSF < 0 || E.MASSF > 1 || !std::isfinite(E.KEEPF) || E.KEEPF < 0 || E.KEEPF > 1 || E.NB < 0 || E.NB > 8) { fprintf(stderr, "bad arguments\n"); return 1; }
    llama_backend_init();
    auto mp = llama_model_default_params(); mp.n_gpu_layers = 99;
    E.model = llama_model_load_from_file(argv[1], mp); E.vocab = llama_model_get_vocab(E.model);
    if (const char *lb = getenv("LIB")) E.LIB = atoi(lb) != 0;
    if (const char *v = getenv("LIB_CAP")) E.LIB_CAP = atoi(v);
    if (const char *v = getenv("LIB_RESTORE")) E.LIB_RESTORE = atoi(v);
    if (const char *v = getenv("LIB_PAGES")) E.LIB_PAGES = atoi(v);
    if (const char *v = getenv("LIB_MIN")) E.LIB_MIN = atof(v);
    if (const char *v = getenv("LIB_NB")) E.LIB_NB = atoi(v);
    if (const char *v = getenv("LIB_LEVELS")) E.LIB_LEVELS = atoi(v);
    if (const char *v = getenv("LIB_C")) E.LIB_C = atof(v);
    // MEM: the side process's memory replaces prune() and the page library (LIB forced off, so sequence 4 is unused and
    // sequence 3 stays the only scratch: n_seq_max 4 is enough)
    if (const char *md = getenv("MEM")) { E.MEM = true; E.MEMDIR = md; E.LIB = false; E.MEM_LOGC = getenv("LOGC") != nullptr;
        if (const char *v = getenv("SEG")) if (atoi(v) > 0) E.SEG = atoi(v); }
    auto cp = llama_context_default_params(); cp.n_ctx = E.LIB ? 32768 + ((E.LIB_CAP + 4095) / 4096) * 4096 : 32768; cp.n_batch = 512; cp.n_ubatch = 512; cp.n_seq_max = E.LIB ? 5 : 4; cp.n_threads = 8; cp.n_threads_batch = 8;   // seq 3 = scratch for the forgetting marker
    cp.kv_unified = true; cp.swa_full = true; cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;   // V not transposed
    if (E.MEM) if (const char *v = getenv("NCTX")) if (atoi(v) > 0) cp.n_ctx = atoi(v);   // MEM: as mem_chat; the memory state grows with the run
    if (E.LIB) { cp.cb_eval = cap_cb; cp.cb_eval_user_data = nullptr; fprintf(stderr, "LIB on: cap %d, restore %d tokens / %d pages, min x%.1f\n", E.LIB_CAP, E.LIB_RESTORE, E.LIB_PAGES, E.LIB_MIN); }
    E.ctx = llama_init_from_model(E.model, cp);
    
    // as a LoRA (rt/make_unc_lora.py) on top of the official INT4 GGUF, for every decode (trunk, thought, speech)
    if (const char *bl = getenv("BASE_LORA")) {
        llama_adapter_lora *ad = llama_adapter_lora_init(E.model, bl);
        if (!ad) { fprintf(stderr, "could not load BASE_LORA %s\n", bl); return 1; }
        float sc = 1.0f; if (llama_set_adapters_lora(E.ctx, &ad, 1, &sc) != 0) { fprintf(stderr, "could not set BASE_LORA\n"); return 1; }
        fprintf(stderr, "BASE_LORA loaded: %s\n", bl);
    }
    E.batch = llama_batch_init(512, 0, 3);
    E.log = fopen((dir + "/events.jsonl").c_str(), "a");
    std::string sys =
        "<|begin_of_text|><|start|>system<|message|><prompt_text prompt, not included>\n\nReasoning strength: 4.\n\n# Valid recipients: \"self\", \"commentary\", \"user\".<|eot|>";
    auto st = E.tok(sys); E.decode_seq(st, 0, 0, false); E.trunk_end = (int)st.size(); E.sys_end = E.trunk_end; E.trunk_tok = st;
    E.logj("ready", "system prompt " + std::to_string(st.size()) + " tokens");
    // MEM: the side process was trained with ONE system prompt (MEM/sys.txt). The trunk keeps the engine's own prompt;
    // the ids of sys.txt are only decoded on the scratch sequence for the placeholder step. A difference is logged.
    if (E.MEM) {
        { std::ifstream f(E.MEMDIR + "/sys.txt"); int x; while (f >> x) E.mem_sys.push_back(x); }
        bool bad = false; for (auto t : E.mem_sys) if (t < 0 || t >= llama_vocab_n_tokens(E.vocab)) bad = true;
        if (E.mem_sys.empty() || bad) E.mem_off(E.mem_sys.empty() ? "no " + E.MEMDIR + "/sys.txt (side process not ready)" : "token ids of " + E.MEMDIR + "/sys.txt are outside the vocabulary");
        else {
            if (E.mem_sys != st) { size_t d = 0; while (d < st.size() && d < E.mem_sys.size() && st[d] == E.mem_sys[d]) d++;
                E.logj("memory_warning", "the engine's system prompt (" + std::to_string(st.size()) + " tokens) differs from MEM/sys.txt (" + std::to_string(E.mem_sys.size()) + " tokens), first at token " + std::to_string(d)); }
            E.logj("memory_mode", "MEM " + E.MEMDIR + ", SEG " + std::to_string(E.SEG) + ", RECENT " + std::to_string(E.RECENT) + ", LOGC " + std::to_string((int)E.MEM_LOGC) + ", n_ctx " + std::to_string(cp.n_ctx));
        }
    }
    auto mem = llama_get_memory(E.ctx);
    llama_token eot = E.tok("<|eot|>")[0], eom = E.tok("<|eom|>").size() == 1 ? E.tok("<|eom|>")[0] : eot;
    Branch think{1, "<|start|>assistant to=self<|message|>"}, speak{2, "<|start|>assistant to=user<|message|>"};
    const std::string H_USER = "<|start|>assistant to=user<|message|>", H_COMM = "<|start|>assistant to=commentary<|message|>";
    
    // them and stops analysing them; the thinking branch gets its own short private prefix
    // a private prefix for thinking made it analyse that prefix instead of the conversation (12-25 test), so none
    
    // server runs: the think branch gets the inner-voice task as a private system message, reasons on the self channel
    // (strength 32 = medium), then writes a short conclusion; only the conclusion is committed. Roles are written as
    
    
    const char *ts_env = getenv("THINK_STRENGTH"); std::string think_strength = ts_env ? ts_env : "32";
    think.priv = "<|start|>system<|message|><prompt_text prompt, not included><|eot|>";
    
    // as short conclusions committed to the trunk as to=self messages; the local think branch is off
    speak.priv = "<|start|>system<|message|><prompt_text prompt, not included><|eot|>";
    
    
    // committed as a note the moment its line ends, so speech can use it ~1 s after it heard the line; a later line
    
    const char *tm_env = getenv("THINK_MODE"); const bool CFIRST = tm_env && std::string(tm_env) == "cfirst";
    
    const char *wa_env = getenv("WAIT_ALL"); const double WAIT_ALL_S = wa_env ? atof(wa_env) : 1.5; std::string last_heard; double heard_t = -1;   // 12-25 A/B: B (1.5 s) is the default; WAIT_ALL=0 turns it off
    auto is_question = [](std::string h) {
        for (char &c : h) c = (char)std::tolower((unsigned char)c);
        h = " " + h + " ";
        for (const char *q : {"?", " what ", " who ", " when ", " where ", " why ", " how ", " which ", " should ", " can ", " could ", " do ", " does ", " is "})
            if (h.find(q) != std::string::npos) return true;
        return false;
    };
    const std::string CF_PRE = "Conclusion: "; const size_t CF_REASON = 100; size_t cf_t0 = 0; bool cf_revised = false; double think_t0 = 0;   // rt27: 100 (1 revision in 432 teacher turns at 300)
    
    
    
    
    std::string cf_pending_miss, retry_prefill; int think_retry_left = 0; bool want_think_restart = false;
    bool mem_retrieved = false;   // MEM: the retrieval hook runs at most once per heard line
    if (CFIRST) {
        think.priv = "<|start|>system<|message|><prompt_text prompt, not included><|eot|>";   
        think.prefill = CF_PRE;
        fprintf(stderr, "THINK_MODE cfirst\n");
    }
    // g32 (B): TS_PROMPTS=<branch_prompts.txt>: the two private prompt texts come from that file (the one the training side reads,
    // beacon_lib.py ts_prompts); the system-message wrapping stays. Not set: the texts above. The file's THINK text is a conclusion-first
    // prompt, so it replaces the think prompt only with THINK_MODE=cfirst.
    if (const char *tp = getenv("TS_PROMPTS")) if (*tp) {
        std::string th_txt, sp_txt;
        if (!g32_ts_prompts(tp, th_txt, sp_txt)) { fprintf(stderr, "TS_PROMPTS: cannot read %s or it has no ### THINK / ### SPEAK section\n", tp); return 1; }
        speak.priv = "<|start|>system<|message|>" + sp_txt + "<|eot|>";
        if (CFIRST) think.priv = "<|start|>system<|message|>" + th_txt + "<|eot|>";
        else fprintf(stderr, "TS_PROMPTS: THINK_MODE is not cfirst, the think prompt stays the built-in one\n");
        fprintf(stderr, "TS_PROMPTS %s: think %d bytes%s, speak %d bytes\n", tp, (int)th_txt.size(), CFIRST ? "" : " (not used)", (int)sp_txt.size());
    }
    const bool LOCAL_THINK = true; size_t thought_lines = 0;
    std::vector<std::string> recent_speech; std::set<std::string> corrected;   // corrections dedup by the quoted words
    const std::string H_CONCL = "<|start|>assistant to=user<|message|>";
    const size_t REASON_CAP = 3000;
    
    
    // there; a thought takes ~6 s, so a 2 s wait would rarely catch one and would slow every turn - WAIT_OTHER 0)
    const std::string HOLD = "Checking now";
    const double HOLD_MAX = 8.0, HOLD_NUDGE = 4.0, WAIT_OTHER = 0.0;
    bool hold = false, hold_nudged = false, after_hold = false; double hold_start = 0;      // bytes of reasoning before the conclusion is forced
    
    // a low temperature, with a repetition penalty on the tokens of its last 3 lines and of the line being spoken.
    // Thinking stays greedy.
    std::mt19937 rng(1225); const float TEMP = 0.6f, REP = 1.2f; const int TOPK = 40;
    // rt28 (12-25): speech that opens by repeating the line it just heard is dropped and restarted with its first token
    
    llama_token speak_ban_first = -1; bool echo_checked = false; int echo_restarts = 0;
    // 12-27 final setting: with 16k raw history, speech repeated whole statements back (111 of 271 turns) and the
    // repeats in the trunk fed more repeats. ECHO_ALL=1 applies the restart to statements too (default: questions and short lines).
    const bool ECHO_ALL = getenv("ECHO_ALL") && atoi(getenv("ECHO_ALL")) != 0;
    auto pick = [&](Branch &b, const float *lg) -> llama_token {
        int nv0 = llama_vocab_n_tokens(E.vocab);
        if (b.seq != speak.seq) return (llama_token)(std::max_element(lg, lg + nv0) - lg);
        std::vector<float> l(lg, lg + nv0); std::set<llama_token> seen;
        if (speak_ban_first >= 0 && b.tail.size() == E.tok(b.priv + b.header).size()) { l[speak_ban_first] = -1e30f; speak_ban_first = -1; }
        for (size_t i = recent_speech.size() > 3 ? recent_speech.size() - 3 : 0; i < recent_speech.size(); i++) for (auto t : E.tok(recent_speech[i], false)) seen.insert(t);
        size_t h = E.tok(b.priv + b.header).size(); for (size_t i = h; i < b.tail.size(); i++) seen.insert(b.tail[i]);
        for (auto t : seen) if (t >= 0 && t < nv0 && !llama_vocab_is_eog(E.vocab, t)) l[t] = l[t] > 0 ? l[t] / REP : l[t] * REP;
        std::vector<int> idx(nv0); for (int i = 0; i < nv0; i++) idx[i] = i;
        std::partial_sort(idx.begin(), idx.begin() + TOPK, idx.end(), [&](int x, int y) { return l[x] > l[y]; });
        std::vector<double> w(TOPK); double mx = l[idx[0]];
        for (int i = 0; i < TOPK; i++) w[i] = std::exp((l[idx[i]] - mx) / TEMP);
        std::discrete_distribution<int> d(w.begin(), w.end()); return (llama_token)idx[d(rng)];
    };
    
    // sees the reasoning written so far. The think branch's cells after its private prefix (its header and reasoning) are
    // shared into the speak sequence, and the speak tail is placed after them, opened by an end token so the shared
    // part reads as a finished message. Re-placed every SHARE_EVERY think tokens.
    const char *sh_env = getenv("SHARE_THINK"); const bool SHARE = sh_env && atoi(sh_env) != 0; const size_t SHARE_EVERY = 48;
    int think_privlen = (int)E.tok(think.priv).size(); size_t last_share = 0;   // g32: not const, the think prompt changes with STAMP_RULE
    // ---- DUMP_BRANCH_IDS begin (12-28, for moments/compare_ids.py; changes nothing when the variable is not set) ----
    // DUMP_BRANCH_IDS=<path>: while the heard-line count is 1..DUMP_BRANCH_N (default 5), every time a branch is placed (started, or
    // re-placed after the trunk changed) one JSON line is appended: turn = number of heard lines so far, the last heard line, the
    // branch, n_trunk / n_tail, and ids = the trunk's tokens that are still in the context (system prompt + events not handed over;
    // injected memory cells have no token ids and are not listed) followed by the branch's own tokens (private prompt, header,
    // prefill, and what it has generated so far when it is re-placed). Not written for a SHARE_THINK placement (its cells are shared, not tokens).
    const char *dump_env = getenv("DUMP_BRANCH_IDS"); FILE *dump_f = (dump_env && *dump_env) ? fopen(dump_env, "a") : nullptr;
    const int DUMP_N = getenv("DUMP_BRANCH_N") ? atoi(getenv("DUMP_BRANCH_N")) : 5;
    if (dump_env && *dump_env && !dump_f) fprintf(stderr, "DUMP_BRANCH_IDS: cannot open %s\n", dump_env);
    auto dump_branch = [&](const Branch &b) {
        if (!dump_f || E.heard_turns < 1 || E.heard_turns > DUMP_N) return;
        std::vector<llama_token> tr(E.trunk_tok.begin(), E.trunk_tok.begin() + E.sys_end);
        for (auto &e : E.events) if (!e.gone) tr.insert(tr.end(), E.trunk_tok.begin() + e.start, E.trunk_tok.begin() + e.end);
        fprintf(dump_f, "{\"turn\": %d, \"heard\": \"%s\", \"branch\": \"%s\", \"n_trunk\": %d, \"n_tail\": %d, \"ids\": [", E.heard_turns, jesc(last_heard).c_str(),
                b.seq == think.seq ? "think" : "speak", (int)tr.size(), (int)b.tail.size());
        bool first = true; for (auto t : tr) { fprintf(dump_f, "%s%d", first ? "" : ", ", (int)t); first = false; }
        for (auto t : b.tail) { fprintf(dump_f, "%s%d", first ? "" : ", ", (int)t); first = false; }
        fprintf(dump_f, "]}\n"); fflush(dump_f);
    };
    // ---- DUMP_BRANCH_IDS end ----
    // ---- g32 (C) STAMP_RULE begin (12-28; changes nothing when STAMP_RULE is not 1) ----
    // STAMP_RULE=1: a user line enters the trunk as "<stamp> <line>": the full stamp on the first line, on a new local
    // day and on a new timezone; "[HH:MM]" when at least 5 minutes have passed since the last stamp; nothing otherwise. The think
    
    // starts it there instead (tests). No double stamps: a line that already starts with a stamp ("[HH:MM] " or the full form) is
    // committed as it came, and from then on the engine adds none (the feeder applies the rule); the think prompt's time is then
    
    // The log keeps "text" as the line came; the added stamp is in the extra field "stamp", the think prompt's time in "think_now".
    const bool STAMP_RULE = getenv("STAMP_RULE") && atoi(getenv("STAMP_RULE")) != 0;
    const time_t stamp_wall0 = time(nullptr); const long long stamp_t0 = getenv("STAMP_T0") ? atoll(getenv("STAMP_T0")) : 0;
    auto stamp_clock = [&]() -> time_t { time_t w = time(nullptr); return stamp_t0 > 0 ? (time_t)(stamp_t0 + (long long)(w - stamp_wall0)) : w; };
    bool stamp_have = false, stamp_ext = false; time_t stamp_last = 0; int stamp_day = -1; std::string stamp_tz, x_date, x_hm, x_tz, x_wd;
    const std::string think_priv0 = think.priv;   // ends with <|eot|>
    // returns what goes in front of the line in the trunk ("" or "<stamp> "); bare = the line without a stamp it brought itself
    auto stamp_for = [&](const std::string &h, std::string &bare) -> std::string {
        bare = h;
        size_t e = h.find("] ");
        if (h.size() > 7 && h[0] == '[' && e != std::string::npos && e <= 40) {
            std::vector<std::string> w; { std::string in = h.substr(1, e - 1), c; for (char ch : in) { if (ch == ' ') { w.push_back(c); c.clear(); } else c += ch; } w.push_back(c); }
            const bool sh = w.size() == 1 && g32_hm(w[0]), fu = w.size() == 4 && w[0].size() == 10 && w[0][4] == '-' && w[0][7] == '-' && g32_hm(w[1]);
            if (sh || fu) { stamp_ext = true; bare = h.substr(e + 2); if (sh) x_hm = w[0]; else { x_date = w[0]; x_hm = w[1]; x_tz = w[2]; x_wd = w[3]; } return ""; }
        }
        if (stamp_ext) return "";
        if (h.rfind("(Day ", 0) == 0 && h.size() >= 6 && h.back() == ')') return "";
        time_t t = stamp_clock(); struct tm lt; localtime_r(&t, &lt); const int day = lt.tm_year * 1000 + lt.tm_yday; const std::string z = g32_tz(lt); std::string st;
        if (!stamp_have || day != stamp_day || z != stamp_tz) st = g32_full(t);
        else if (difftime(t, stamp_last) >= 300) st = g32_short(t);
        if (!st.empty()) { stamp_have = true; stamp_last = t; stamp_day = day; stamp_tz = z; st += " "; }
        return st;
    };
    auto stamp_think_now = [&]() -> std::string {   // the current time for the think prompt
        if (!stamp_ext) return g32_full(stamp_clock());
        return x_date.empty() ? "[" + x_hm + "]" : "[" + x_date + " " + x_hm + " " + x_tz + " " + x_wd + "]";
    };
    // ---- g32 (C) STAMP_RULE end ----
    auto place = [&](Branch &b) {
        llama_memory_seq_rm(mem, b.seq, -1, -1);
        llama_memory_seq_cp(mem, 0, b.seq, -1, -1);
        int base = E.trunk_end; std::vector<llama_token> dec = b.tail; int lead = 0;
        if (SHARE && b.seq == speak.seq && think.active) {
            int p0 = think.pos0 + think_privlen, p1 = think.pos0 + (int)think.tail.size();
            if (p1 > p0) { llama_memory_seq_cp(mem, think.seq, b.seq, p0, p1); base = p1; dec.insert(dec.begin(), eot); lead = 1; last_share = think.tail.size(); }
        }
        b.pos0 = base + lead;
        if (lead == 0) dump_branch(b);   // DUMP_BRANCH_IDS
        E.decode_seq(dec, b.seq, base, true);
        float *lg = llama_get_logits_ith(E.ctx, -1); b.next = pick(b, lg);
    };
    auto start_branch = [&](Branch &b) {
        b.tail = E.tok(b.priv + b.header); b.text.clear(); b.active = true; b.phase = 0;
        if (!b.prefill.empty()) { auto pf = E.tok(b.prefill, false); b.tail.insert(b.tail.end(), pf.begin(), pf.end()); b.text = b.prefill; }
        place(b);
    };
    auto rebase = [&](Branch &b) {             // trunk grew: re-place this branch's tail after the new trunk end
        if (!b.active) return;
        place(b);
    };
    std::ifstream inbox; size_t inbox_lines = 0;
    std::vector<std::string> pending_heard;
    bool turn_pending = false; double spoken_until = 0; std::string played, utf8_buf;   // speech playback bookkeeping
    std::vector<std::pair<double, std::string>> pieces;                       // generated speech piece, time its playback ends
    auto played_so_far = [&]() { std::string o; double t = now_s(); for (auto &p : pieces) if (p.first <= t) o += p.second; return o; };
    const bool THINK_AFTER_SAY = true;    
    int fixes_this_turn = 0; bool new_event_for_think = true; double last_think_end = -1; std::vector<std::string> recent_thoughts;
    const int CHAIN = 0; int chain_left = CHAIN;
    bool follow_pending = false, spoke_this_turn = false; const bool ENABLE_FOLLOW = false; bool speak_draining = false;
    const double RATE = 5.0, AHEAD = 1.5;
    
    // correction quote, commit it as a to=self note, release a hold, re-place speech
    auto handle_thought = [&](const std::string &th_in) {
                    // 12-27 final setting (16k raw history): thoughts repeat old ones far more often, so the retry prefill
                    
                    // only steers the retry; it is cut from the note that enters the trunk.
                    std::string th = th_in; { const std::string pre = "User input: <" + last_heard + ">, "; if (!last_heard.empty() && th.rfind(pre, 0) == 0) th = th.substr(pre.size()); }
                    bool silent = th.find("[Silent]") != std::string::npos || word_chars(th).size() < 2;   // rt30: was th.size() <= 6 bytes = two CJK chars (review #36)
                    // rt28 (12-25): a thought that mostly copies the thinking instructions is not a thought (days7run3 copied
                    
                    if (!silent && word_chars(th).size() > 12 && bigram_containment(th, think.priv) > 0.6) { silent = true; E.logj("thought_copied_prompt", th.substr(0, 90)); }
                    // a thought that repeats the previous one is not new: drop it and wait for the next event
                    
                    // of shared character bigrams in both directions instead
                    auto overlap = [&](const std::string &a, const std::string &b) {
                        if (a.empty() || b.empty()) return 0.0; return std::min(bigram_containment(a, b), bigram_containment(b, a)); };
                    for (auto &prev : recent_thoughts)
                        if (!silent && overlap(th, prev) > 0.6) { silent = true; E.logj("thought_repeat_dropped", th.substr(0, 60));
                            if (CFIRST && think_retry_left > 0) { think_retry_left--; new_event_for_think = true; want_think_restart = true;
                                retry_prefill = CF_PRE + "User input: <" + last_heard + ">, "; E.logj("think_retry", "the thought repeated an old one; thinking again about what was just said"); } }
                    if (!silent) { think_retry_left = 0; recent_thoughts.push_back(th);   // rt27: only the first thought after a heard line is retried (chatrt51: 38 retries of after-speech thoughts in 91 turns)
                     if (recent_thoughts.size() > 5) recent_thoughts.erase(recent_thoughts.begin()); }
                    if (!silent) {
                        // a correction must quote words it really said, and each quoted sentence is corrected once
                        if (th.rfind("[Correction]", 0) == 0) {
                            size_t q0 = th.find("<"), q1 = th.find(">");
                            std::string q = (q0 != std::string::npos && q1 != std::string::npos && q1 > q0) ? th.substr(q0 + 1, q1 - q0 - 1) : "";
                            bool real = !q.empty(); if (real) { real = false; for (auto &h : recent_speech) if (h.find(q) != std::string::npos) real = true; }
                            if (real && !corrected.count(q)) { corrected.insert(q); if (!speak.active && !speak_draining && !turn_pending) follow_pending = true; }
                            else { E.logj("correction_not_used", real ? "already corrected" : "quote not in its words"); return; }   // rt30 (review #38): not committed
                        }
                        E.commit("<|start|>assistant to=self<|message|>", th, "note"); E.logj("thought", th);
                        if (hold) { hold = false; after_hold = true; turn_pending = true; E.logj("hold_released", "thought after " + std::to_string(now_s() - hold_start).substr(0, 4) + " s"); }
                        E.prune(); rebase(speak); if (E.pruned_now) { E.pruned_now = false; check_seqs(E, think.active, (int)think.tail.size(), speak.active, (int)speak.tail.size()); }
                        // a finished thought may lead to one spoken follow-up per turn, on the commentary channel;
                        // the model decides: if it has nothing to add it ends the message at once and nothing is said
                        // follow-ups repeated what it had just said (12-25 test), so they are off for now
                        if (ENABLE_FOLLOW && !speak.active && !turn_pending && spoke_this_turn && fixes_this_turn < 1) { follow_pending = true; fixes_this_turn++; }
                        // one thought per outside event, plus at most CHAIN follow-up thoughts so it can push a plan forward
                        
                        if (chain_left > 0) { chain_left--; new_event_for_think = true; }
                    }
    };
    while (true) {
        // ---- input ----
        { std::ifstream f(dir + "/inbox.txt"); std::string line; size_t n = 0;
          while (std::getline(f, line)) { if (n++ >= inbox_lines && !line.empty()) pending_heard.push_back(line); }
          inbox_lines = n; }
        if (std::ifstream(dir + "/stop").good()) break;
        if (speak_draining && pending_heard.empty() && now_s() >= spoken_until) {   // playback finished: commit the whole utterance
            E.commit(speak.header, played, "said"); E.logj("said", played); recent_speech.push_back(played); if (recent_speech.size() > 6) recent_speech.erase(recent_speech.begin()); rebase(think); new_event_for_think = THINK_AFTER_SAY && !hold && played.rfind(HOLD, 0) != 0; spoke_this_turn = true; chain_left = CHAIN;
            played.clear(); pieces.clear(); speak_draining = false; E.prune(); rebase(think); if (E.pruned_now) { E.pruned_now = false; check_seqs(E, think.active, (int)think.tail.size(), speak.active, (int)speak.tail.size()); }
        }
        if (!pending_heard.empty() && speak_draining) {            // barge-in while the last words were still playing
            std::string done = played_so_far(); speak_draining = false; pieces.clear(); played.clear();
            if (!done.empty()) E.commit(speak.header, done + "...", "said_cut");
            E.logj("speak_stopped", done);
        }
        if (!pending_heard.empty()) {
            if (speak.active) {                // barge-in: commit only what was played so far
                std::string done = played_so_far(); speak.active = false; llama_memory_seq_rm(mem, speak.seq, -1, -1);
                pieces.clear(); played.clear();
                if (!done.empty()) E.commit(speak.header, done + "...", "said_cut");
                E.logj("speak_stopped", done);
            }
            E.unrestore_all();   // rt30 (review #33): last turn's restored memories go before the new line is decoded
            // rt30 (review #4): a thought still running for the previous line is stopped; the new line gets its own
            if (think.active) { think.active = false; think.phase = 0; llama_memory_seq_rm(mem, think.seq, -1, -1); cf_pending_miss.clear(); want_think_restart = false; retry_prefill.clear(); E.logj("think_stopped", "new line heard"); }
            for (auto &h : pending_heard) {
                std::string bare = h, st; if (STAMP_RULE) st = stamp_for(h, bare);   // g32 (C): off = st empty, bare = h, no extra log field
                E.commit("<|start|>user<|message|>", st + h, "heard"); E.logj("heard", h, STAMP_RULE ? ", \"stamp\": \"" + jesc(st) + "\"" : std::string()); last_heard = bare; heard_t = now_s(); }
            think_retry_left = 1; echo_restarts = 0; mem_retrieved = false;   // MEM: one retrieval per heard line
            hold = false; after_hold = false;
            pending_heard.clear(); turn_pending = true; fixes_this_turn = 0; new_event_for_think = true; spoke_this_turn = false; chain_left = CHAIN;
            rebase(think);
            E.prune(); E.lib_select(); rebase(think);
            E.logj("trunk_window", "oldest whole heard line in the trunk is turn " + std::to_string(E.oldest_whole_heard()) + " of " + std::to_string(E.heard_turns));   
            if (E.pruned_now) { E.pruned_now = false; check_seqs(E, think.active, (int)think.tail.size(), speak.active, (int)speak.tail.size()); }
        }
        // MEM: once per loop iteration, never blocking on the side process: apply the pending segment's answer if it is
        // there; hand over the next segment only when nothing is pending (segment n is applied before n+1 goes out).
        // After a memory update the branches are re-placed exactly as after prune(), so they see the new memory cells.
        // (After a hand-over alone they are not: an active branch keeps the deleted cells until its next re-place.)
        if (E.MEM) {
            const bool changed = E.mem_poll();
            if (E.MEM && !E.mem_pending) E.mem_handover();
            if (changed) { rebase(think); rebase(speak); }
        }
        // ---- thoughts from the thinker (one line each) ----
        { std::ifstream f(dir + "/thoughts.txt"); std::string line; size_t n = 0; std::vector<std::string> fresh;
          while (std::getline(f, line)) { if (n++ >= thought_lines && !line.empty()) fresh.push_back(line); }
          thought_lines = n;
          for (auto &th : fresh) {
              E.commit("<|start|>assistant to=self<|message|>", th, "note"); E.logj("thought", th);
              E.prune(); rebase(speak);
              if (E.pruned_now) { E.pruned_now = false; check_seqs(E, think.active, (int)think.tail.size(), speak.active, (int)speak.tail.size()); }
              if (th.rfind("[Correction]", 0) == 0 && !speak.active && !speak_draining && !turn_pending && fixes_this_turn < 1) { follow_pending = true; fixes_this_turn++; }
          } }
        if (LOCAL_THINK && !think.active && new_event_for_think) {
            if (!retry_prefill.empty()) think.prefill = retry_prefill;
            if (STAMP_RULE) { const std::string tn = stamp_think_now();   // g32 (C): the think branch is given the current time
                think.priv = think_priv0.substr(0, think_priv0.size() - 7) + "Current time: " + tn + "<|eot|>"; think_privlen = (int)E.tok(think.priv).size(); E.logj("think_now", tn); }
            start_branch(think); new_event_for_think = false; think_t0 = now_s(); cf_revised = false; cf_pending_miss.clear();
            if (CFIRST) think.prefill = CF_PRE; retry_prefill.clear(); }
        if (hold && !hold_nudged && !speak.active && !speak_draining && now_s() - hold_start > HOLD_NUDGE) {   // half a sentence
            hold_nudged = true; std::string w = "Recalculating."; int chars = 0; for (unsigned char c : w) if ((c & 0xC0) != 0x80) chars++;
            spoken_until = now_s() + chars / RATE; played = w; pieces.clear(); pieces.push_back({spoken_until, w}); E.logj("say_tok", w); speak_draining = true;
        }
        if (hold && now_s() - hold_start > HOLD_MAX) { hold = false; after_hold = true; turn_pending = true; E.logj("hold_released", "timeout"); }
        bool wait_concl = WAIT_ALL_S > 0 && turn_pending && !follow_pending && think.active && is_question(last_heard) &&
            ((think.phase == 0 && now_s() - heard_t < WAIT_ALL_S) || (!cf_pending_miss.empty() && now_s() - heard_t < WAIT_ALL_S + 2.5) || (want_think_restart || !retry_prefill.empty()));   
        if (!speak.active && !speak_draining && (turn_pending || follow_pending) && !wait_concl) {
            speak.header = H_USER;   // a correction is said to the other person too
            start_branch(speak); turn_pending = false; follow_pending = false; played.clear(); pieces.clear(); utf8_buf.clear(); spoken_until = now_s(); echo_checked = false;
            if (after_hold) {                                  // the real answer must not start with the hold phrase again
                float *lg = llama_get_logits_ith(E.ctx, -1); int nv0 = llama_vocab_n_tokens(E.vocab); auto ban = E.tok("Checking", false);
                std::vector<float> l2(lg, lg + nv0); for (auto t : ban) l2[t] = -1e30f;
                speak.next = (llama_token)(std::max_element(l2.begin(), l2.end()) - l2.begin()); after_hold = false;
            }
        }
        // pacing: pause speech generation when it is far ahead of playback
        bool speak_step = speak.active && (spoken_until - now_s() < AHEAD);
        if (!think.active && !speak_step) {
            // advance playback of anything already generated, then idle a little
            std::this_thread::sleep_for(std::chrono::milliseconds(50));
        } else {
            // ---- one step: both active branches advance one token in the same batch ----
            E.batch.n_tokens = 0; int it = -1, is = -1;
            if (think.active) { int k = E.batch.n_tokens++; it = k; E.batch.token[k] = think.next; E.batch.pos[k] = think.pos0 + (int)think.tail.size();
                E.batch.n_seq_id[k] = 1; E.batch.seq_id[k][0] = think.seq; E.batch.logits[k] = 1; }
            if (speak_step) { int k = E.batch.n_tokens++; is = k; E.batch.token[k] = speak.next; E.batch.pos[k] = speak.pos0 + (int)speak.tail.size();
                E.batch.n_seq_id[k] = 1; E.batch.seq_id[k][0] = speak.seq; E.batch.logits[k] = 1; }
            if (llama_decode(E.ctx, E.batch) != 0) { fprintf(stderr, "step decode failed\n"); return 1; }
            int nv = llama_vocab_n_tokens(E.vocab);
            // read BOTH branches' logits before anything else decodes (a commit reuses the batch and the logits buffer)
            llama_token nt = -1, ns = -1;
            if (it >= 0) { float *lg = llama_get_logits_ith(E.ctx, it); nt = (llama_token)(std::max_element(lg, lg + nv) - lg); }
            if (is >= 0) { float *lg = llama_get_logits_ith(E.ctx, is); ns = pick(speak, lg); }
            auto advance = [&](Branch &b, llama_token nxt) -> bool {   // returns true when the message ended
                llama_token cur = b.next; b.tail.push_back(cur);
                bool end = (cur == eot || cur == eom || llama_vocab_is_eog(E.vocab, cur));
                if (!end) b.text += E.piece(cur);
                b.next = nxt;
                return end;
            };
            // advance both branches first; commits (which re-decode the other branch's tail) come after
            bool end_t = it >= 0 ? advance(think, nt) : false;
            bool end_s = is >= 0 ? advance(speak, ns) : false;
            if (SHARE && speak.active && !end_s && think.active && think.tail.size() >= last_share + SHARE_EVERY) {
                place(speak); E.logj("share", std::to_string(think.tail.size() - think_privlen) + " think tokens visible to speech");
            }
            if (it >= 0 && CFIRST) {
                bool end = end_t || E.piece(think.tail.back()).rfind("<|", 0) == 0;
                std::string body = think.text.substr(std::min(think.text.size(), CF_PRE.size())), fire;
                bool fire_first = think.phase == 0;   
                if (think.phase == 0) {
                    size_t g0 = 0; { const std::string pre = "User input: <" + last_heard + ">, "; if (!last_heard.empty() && body.rfind(pre, 0) == 0) g0 = pre.size(); }   // g32 (A): a retry prefill quotes the user's line; the guard does not look inside the quote
                    size_t nl = std::min(body.find('\n'), g32_runon(body, g0));   
                    if (!end && nl == std::string::npos && body.size() > 360) nl = body.size();   // a conclusion line that runs on: cut at ~120 characters
                    if (end || (nl != std::string::npos && nl > 0)) {
                        fire = body.substr(0, nl == std::string::npos ? body.size() : nl); while (!fire.empty() && fire.back() == ' ') fire.pop_back();
                        think.phase = 2; cf_t0 = think.tail.size();
                        E.logj("think_concluded", std::to_string(now_s() - think_t0).substr(0, 4) + " s after the thought started");
                        if (!end && (fire.rfind("No record", 0) == 0 || fire.rfind("No user statement", 0) == 0)) {   // g32 (D): the new THINK prompt's wording too
                            cf_pending_miss = fire; fire.clear(); E.logj("think_miss_held", "first line reports no record; held until the reasoning checks it"); }
                    }
                } else if (!cf_revised) {
                    size_t r = body.rfind("Revision: ");
                    if (r != std::string::npos) {
                        std::string rv = body.substr(r + strlen("Revision: ")); size_t e = rv.find('\n');
                        bool echo = rv.find("revised conclusion") != std::string::npos || rv.rfind(">", 0) == 0;
                        if ((e != std::string::npos || end) && !echo) { rv = rv.substr(0, e); if (rv.size() > 6) { fire = rv; cf_revised = true; cf_pending_miss.clear(); E.logj("think_revised", rv); } }
                    }
                }
                bool stop = end || (think.phase == 2 && think.tail.size() - cf_t0 >= CF_REASON);
                if (stop) { think.phase = 0; think.active = false; llama_memory_seq_rm(mem, think.seq, -1, -1); last_think_end = now_s();
                    if (fire.empty() && !cf_pending_miss.empty()) { fire = cf_pending_miss; fire_first = true; E.logj("think_miss_confirmed", "the reasoning found nothing either"); } cf_pending_miss.clear(); }   // MEM: a confirmed miss is the held first line
                if (!fire.empty()) handle_thought(fire);
                if (want_think_restart) { want_think_restart = false; if (think.active) { think.phase = 0; think.active = false; llama_memory_seq_rm(mem, think.seq, -1, -1); } }
                // MEM: retrieval hook. A first-line conclusion that says it only half remembers: look the heard line up in the
                // archive of handed-over segments and commit what was found (or that nothing was) as a note, once per heard line.
                
                if (fire_first && !fire.empty() && !mem_retrieved && !E.mem_arch.empty() && !last_heard.empty()) {
                    bool vague = false; for (const char *w : {"Uncertain", "Unclear", "Unknown detail", "Approximate:"}) if (fire.find(w) != std::string::npos) vague = true;
                    if (vague) {
                        mem_retrieved = true; int rseg = -1, rscore = 0; const std::string note = E.mem_retrieve(last_heard, rseg, rscore);
                        E.commit("<|start|>assistant to=self<|message|>", note, "note");
                        E.logj("retrieval", note, ", \"seg\": " + std::to_string(rseg) + ", \"bigrams\": " + std::to_string(rscore) + ", \"segments\": " + std::to_string(E.mem_arch.size()) + ", \"query\": \"" + jesc(last_heard) + "\"");
                        rebase(think); rebase(speak);
                    }
                }
            } else if (it >= 0) {
                bool end = end_t;
                bool cut = false;
                if (think.phase == 0 && (end || think.text.size() > REASON_CAP)) {
                    // reasoning done (or too long): close it if needed, then force the conclusion header.
                    // The last generated token is already in the tail and the KV; think.next (not in the KV) is dropped.
                    std::vector<llama_token> dec; if (!end) dec.push_back(eot);
                    auto hc = E.tok(H_CONCL); dec.insert(dec.end(), hc.begin(), hc.end());
                    E.decode_seq(dec, think.seq, think.pos0 + (int)think.tail.size(), true);
                    think.tail.insert(think.tail.end(), dec.begin(), dec.end());
                    float *lg = llama_get_logits_ith(E.ctx, -1); think.next = (llama_token)(std::max_element(lg, lg + nv) - lg);
                    E.logj("think_reasoned", std::to_string(think.text.size()) + " bytes");
                    think.text.clear(); think.phase = 1; end = false;
                }
                if (!end && think.phase == 1 && think.text.size() > 400) { end = true; cut = true; }   // cut a runaway conclusion
                if (end) {
                    think.phase = 0;
                    think.active = false; llama_memory_seq_rm(mem, think.seq, -1, -1);
                    handle_thought(think.text);
                    last_think_end = now_s();
                }
            }
            if (is >= 0) {
                bool end = end_s;
                // chatrt38 turn 1: greedy speech echoed the heard line over and over (one line per repeat). A spoken
                // turn is one paragraph: stop at the first line break, and at ~120 characters at most
                if (!end && (speak.text.find('\n') != std::string::npos || speak.text.size() > 360)) { end = true; }
                // only for questions and very short lines: repeating a statement back is a normal way to take it in
                
                if (!end && !echo_checked && !last_heard.empty() && (ECHO_ALL || is_question(last_heard) || word_chars(last_heard).size() <= 4)) {
                    auto a = word_chars(speak.text), b = word_chars(last_heard); size_t n = std::min<size_t>(10, b.size());
                    if (n >= 2 && a.size() >= n) {
                        echo_checked = true;
                        if (a.compare(0, n, b, 0, n) == 0 && echo_restarts < 2) {
                            echo_restarts++; E.logj("speak_echo_restart", speak.text);
                            size_t h0 = E.tok(speak.priv + speak.header).size(); speak_ban_first = speak.tail.size() > h0 ? speak.tail[h0] : -1;
                            speak.active = false; llama_memory_seq_rm(mem, speak.seq, -1, -1); played.clear(); pieces.clear(); utf8_buf.clear();
                            turn_pending = true; continue;
                        }
                    }
                }
                if (!hold && speak.text.rfind(HOLD, 0) == 0 && (end || speak.text.size() > HOLD.size())) {   
                    end = true;
                    if (think.active) { hold = true; hold_nudged = false; hold_start = now_s(); E.logj("hold", "waiting for the thought"); }
                    else { after_hold = true; turn_pending = true; E.logj("hold_released", "no thought running"); }   
                }
                utf8_buf += end ? "" : E.piece(speak.tail.back());
                size_t cut = utf8_buf.size();                  // keep an incomplete multi-byte character for the next token
                for (size_t k = utf8_buf.size(); k > 0 && k + 4 > utf8_buf.size(); k--) {
                    unsigned char c = utf8_buf[k - 1];
                    if ((c & 0xC0) == 0xC0) { size_t need = (c & 0xF0) == 0xF0 ? 4 : (c & 0xE0) == 0xE0 ? 3 : 2; if (utf8_buf.size() - (k - 1) < need) cut = k - 1; break; }
                    if ((c & 0x80) == 0) break;
                }
                std::string add = utf8_buf.substr(0, cut); utf8_buf = utf8_buf.substr(cut);
                if (!add.empty()) {
                    // playback: each character takes 1/RATE s
                    int chars = 0; for (unsigned char c : add) if ((c & 0xC0) != 0x80) chars++;
                    spoken_until = std::max(spoken_until, now_s()) + chars / RATE;
                    played += add; pieces.push_back({spoken_until, add}); E.logj("say_tok", add);
                }
                if (end) {                                     // generation done; commit when playback has finished
                    speak.active = false; llama_memory_seq_rm(mem, speak.seq, -1, -1);
                    if (!played.empty()) speak_draining = true; else { played.clear(); pieces.clear(); }
                }
            }
        }
    }
    llama_batch_free(E.batch); llama_free(E.ctx); llama_model_free(E.model); llama_backend_free();
    return 0;
}
