
// The memory of one held episode (K/V of the 13 global layers for n memory tokens, counts already expanded into repeated
// tokens; file from gen_merged.py DUMP=...) is written into the cells of n placeholder tokens right after the system prompt.
// 2047 filler tokens + the first token of the question follow and the filler is deleted again: llama.cpp wants contiguous
// positions, and the question must be > 2048 positions away so that the sliding layers never see the placeholder cells
// (training: questions read the memory through the global layers only). Every question is then decoded on a copy and
// answered greedily; the first answer token's top-20 log-probs are printed for the comparison with PyTorch.
// usage: inject_test model.gguf dump_dir rows.txt   (rows.txt: "ep g n_ids id id ..." per question, from inject_prep.py)  env BASE_LORA, NOMEM=1
#include "llama.h"
#include "ggml.h"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>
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
extern "C" void llama_mem_set_pos_bias(const float *bias, int n);   // only in the patched library (tools/llama_mem): + log(count) per cell position
static llama_context *ctx; static const llama_vocab *vocab; static llama_batch batch; static int nv;
static void decode(const std::vector<llama_token> &t, int seq, int pos) {
    for (size_t i = 0; i < t.size(); i += 256) {
        batch.n_tokens = 0; size_t n = std::min<size_t>(256, t.size() - i);
        for (size_t j = 0; j < n; j++) { int k = batch.n_tokens++; batch.token[k] = t[i + j]; batch.pos[k] = pos + (int)(i + j);
            batch.n_seq_id[k] = 1; batch.seq_id[k][0] = seq; batch.logits[k] = i + j == t.size() - 1; }
        if (llama_decode(ctx, batch) != 0) { fprintf(stderr, "decode failed (seq %d pos %d)\n", seq, pos); exit(1); }
    }
}
// K layout: the GGUF stores q/k with the RoPE pairs interleaved, the HF model half-split (build_int4_base.py undoes exactly this:
// reshape(nh, 64, 2).swapaxes(1, 2)). SYSCMP 12-27: V cos 0.99, K cos ~0 with equal norms -> keys from PyTorch must be permuted:
// gguf[h][2 i + p] = hf[h][64 p + i]. KPERM=0 switches it off.
static void kperm(std::vector<uint8_t> &kv, int n) {
    if (const char *e = getenv("KPERM")) if (atoi(e) == 0) return;
    uint8_t t[512];
    for (size_t r = 0; r < (size_t)13 * n; r++) { uint8_t *row = &kv[r * 512]; memcpy(t, row, 512);
        for (int h = 0; h < 2; h++) for (int i = 0; i < 64; i++) for (int q = 0; q < 2; q++) memcpy(row + 2 * (h * 128 + 2 * i + q), t + 2 * (h * 128 + 64 * q + i), 2); }
}
int main(int argc, char **argv) {
    if (argc < 4) { fprintf(stderr, "usage: inject_test model.gguf dump_dir rows.txt\n"); return 1; }
    llama_backend_init(); auto mp = llama_model_default_params(); mp.n_gpu_layers = 99;
    llama_model *model = llama_model_load_from_file(argv[1], mp); vocab = llama_model_get_vocab(model); nv = llama_vocab_n_tokens(vocab);
    auto cp = llama_context_default_params(); cp.n_ctx = 16384; cp.n_batch = 512; cp.n_ubatch = 512; cp.n_seq_max = 4; cp.n_threads = 8; cp.n_threads_batch = 8;
    cp.kv_unified = true; cp.swa_full = true; cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    ctx = llama_init_from_model(model, cp);
    if (const char *bl = getenv("BASE_LORA")) { auto *ad = llama_adapter_lora_init(model, bl); float sc = 1.f; llama_set_adapters_lora(ctx, &ad, 1, &sc); }
    batch = llama_batch_init(512, 0, 1); auto mem = llama_get_memory(ctx); const bool nomem = getenv("NOMEM") != nullptr; const bool gap = getenv("GAP") != nullptr;
    const std::string dir = argv[2]; std::vector<llama_token> sys;
    { std::ifstream f(dir + "/sys.txt"); int x; while (f >> x) sys.push_back(x); }
    const int n0 = (int)sys.size(); const llama_token FILL = sys[n0 - 1], PH = sys[n0 - 1];   // placeholder / filler token: <|eot|>
    if (getenv("SYSCMP")) {   // same tokens on both sides: per layer cosine between llama.cpp's cached K/V of the system prompt and PyTorch's (sys.kv)
        std::ifstream kf(dir + "/sys.kv", std::ios::binary); int32_t hd[4]; kf.read((char *)hd, 16); const int n = hd[0];
        std::vector<uint8_t> kv((size_t)n * 512 * 26); kf.read((char *)kv.data(), kv.size()); if (!kf || n != n0) { fprintf(stderr, "bad sys.kv\n"); return 1; } kperm(kv, n);
        decode(sys, 0, 0); size_t sz = llama_state_seq_get_size(ctx, 0); std::vector<uint8_t> buf(sz); llama_state_seq_get_data(ctx, buf.data(), sz, 0);
        BaseView bv = parse_base(buf, 0); if (!bv.ok) { fprintf(stderr, "unsupported KV layout\n"); return 1; }
        std::vector<int> idx(n); for (uint32_t i = 0; i < bv.cells; i++) idx[bv.pos[i]] = i;
        auto row = [&](const uint8_t *p, float *o) { for (int j = 0; j < 256; j++) { ggml_fp16_t x; memcpy(&x, p + 2 * j, 2); o[j] = ggml_fp16_to_fp32(x); } };
        auto cosv = [&](const float *a, const float *b, int m) { double ab = 0, aa = 0, bb = 0; for (int j = 0; j < m; j++) { ab += a[j] * b[j]; aa += a[j] * a[j]; bb += b[j] * b[j]; } return ab / std::sqrt(aa * bb + 1e-30); };
        for (int w = 0; w < 2; w++) for (int l = 0; l < 13; l++) {
            double c = 0, cs = 0, na = 0, nb = 0, best = -2; int bl = -1; float a[256], b[256], b2[256];
            for (int i = 1; i < n; i++) { row(&buf[(w ? bv.voff[l] : bv.koff[l]) + (size_t)idx[i] * 512], a); row(&kv[((size_t)(w * 13 + l) * n + i) * 512], b);
                c += cosv(a, b, 256); for (int j = 0; j < 128; j++) { b2[j] = b[128 + j]; b2[128 + j] = b[j]; } cs += cosv(a, b2, 256);
                for (int j = 0; j < 256; j++) { na += a[j] * a[j]; nb += b[j] * b[j]; } }
            for (int l2 = 0; l2 < 13; l2++) { double c2 = 0; for (int i = 1; i < n; i += 4) { row(&buf[(w ? bv.voff[l] : bv.koff[l]) + (size_t)idx[i] * 512], a); row(&kv[((size_t)(w * 13 + l2) * n + i) * 512], b); c2 += cosv(a, b, 256); } if (c2 > best) { best = c2; bl = l2; } }
            printf("SYSCMP %s layer %d: cos %.4f  cos(heads swapped) %.4f  norm llama %.3f pytorch %.3f  best-matching pytorch layer %d\n", w ? "V" : "K", l, c / (n - 1), cs / (n - 1), std::sqrt(na / (n - 1)), std::sqrt(nb / (n - 1)), bl);
        }
        return 0;
    }
    std::ifstream rf(argv[3]); std::string line; int cur_ep = -1, cur_g = -1, qpos = 0;
    while (std::getline(rf, line)) {
        std::istringstream ss(line); int ep, g, nh; ss >> ep >> g >> nh; std::vector<llama_token> head(nh); for (auto &x : head) ss >> x;
        if (ep != cur_ep || g != cur_g) {
            cur_ep = ep; cur_g = g; llama_memory_seq_rm(mem, 0, -1, -1);
            std::ifstream kf(dir + "/ep" + std::to_string(ep) + "_g" + std::to_string(g) + ".kv", std::ios::binary); int32_t hd[4];
            kf.read((char *)hd, 16); if (!kf || hd[1] != 13 || hd[2] != 256) { fprintf(stderr, "bad kv file for ep %d g %d\n", ep, g); return 1; }
            const int n = hd[0]; std::vector<uint8_t> kv((size_t)n * 512 * 26); kf.read((char *)kv.data(), kv.size()); if (!kf) { fprintf(stderr, "short kv file\n"); return 1; } kperm(kv, n);
            int n_ = n;   // LOGC=1: the file holds every merged token `count` times in a row - keep one cell each and give it + log(count)
            if (getenv("LOGC") && !nomem) {
                std::vector<int> first, cnt; for (int i = 0; i < n; i++) { if (i && !memcmp(&kv[(size_t)i * 512], &kv[(size_t)(i - 1) * 512], 512) && !memcmp(&kv[((size_t)13 * n + i) * 512], &kv[((size_t)13 * n + i - 1) * 512], 512)) cnt.back()++; else { first.push_back(i); cnt.push_back(1); } }
                const int m = (int)first.size(); std::vector<uint8_t> kv2((size_t)m * 512 * 26);
                for (int l = 0; l < 26; l++) for (int i = 0; i < m; i++) memcpy(&kv2[((size_t)l * m + i) * 512], &kv[((size_t)l * n + first[i]) * 512], 512);
                std::vector<float> bias(n0 + m, 0.f); for (int i = 0; i < m; i++) bias[n0 + i] = std::log((float)cnt[i]);
                llama_mem_set_pos_bias(bias.data(), (int)bias.size()); kv.swap(kv2); n_ = m; fprintf(stderr, "LOGC: %d cells for %d tokens\n", m, n);
            }
            decode(sys, 0, 0);
            if (!nomem) decode(std::vector<llama_token>(n_, PH), 0, n0);
            const int m_end = n0 + (nomem ? 0 : n_);
            if (!nomem) {
                size_t sz = llama_state_seq_get_size(ctx, 0); std::vector<uint8_t> buf(sz);
                if (llama_state_seq_get_data(ctx, buf.data(), sz, 0) != sz) { fprintf(stderr, "get_data failed\n"); return 1; }
                BaseView bv = parse_base(buf, 0); if (!bv.ok) { fprintf(stderr, "unsupported KV layout\n"); return 1; }
                std::vector<int> idx; for (uint32_t i = 0; i < bv.cells; i++) if (bv.pos[i] >= n0 && bv.pos[i] < n0 + n_) idx.push_back(i);
                std::sort(idx.begin(), idx.end(), [&](int x, int y) { return bv.pos[x] < bv.pos[y]; });
                if ((int)idx.size() != n_) { fprintf(stderr, "found %d placeholder cells, want %d\n", (int)idx.size(), n); return 1; }
                if (cur_g == g && getenv("KDIFF")) {   // how far is the placeholder's own K from the injected one (sanity: same scale?)
                    double a = 0, b = 0; const uint8_t *o = &buf[bv.koff[0] + (size_t)idx[0] * 512], *w = &kv[0];
                    for (int j = 0; j < 256; j++) { ggml_fp16_t x, y; memcpy(&x, o + 2 * j, 2); memcpy(&y, w + 2 * j, 2); float fx = ggml_fp16_to_fp32(x), fy = ggml_fp16_to_fp32(y); a += fx * fx; b += fy * fy; }
                    fprintf(stderr, "layer 0 cell 0: |K placeholder| %.3f  |K injected| %.3f\n", std::sqrt(a), std::sqrt(b));
                }
                for (int l = 0; l < 13; l++) for (int i = 0; i < n_; i++) {
                    memcpy(&buf[bv.koff[l] + (size_t)idx[i] * 512], &kv[((size_t)l * n_ + i) * 512], 512);
                    memcpy(&buf[bv.voff[l] + (size_t)idx[i] * 512], &kv[((size_t)(13 + l) * n_ + i) * 512], 512);
                }
                if (!llama_memory_seq_rm(mem, 0, -1, -1) || llama_state_seq_set_data(ctx, buf.data(), sz, 0) != sz) { fprintf(stderr, "set_data failed\n"); return 1; }
            }
            // filler and the first question token AFTER the injection (12-27 06:5x: decoded before it, that token had read the
            // placeholders' own K/V, which differs between the copied-cells and the log-count versions)
            if (gap) qpos = m_end + 2048;   
            else { std::vector<llama_token> fl(2047, FILL); fl.push_back(head[0]); decode(fl, 0, m_end);
                   llama_memory_seq_rm(mem, 0, m_end, m_end + 2047); qpos = m_end + 2048; }   // head[0] stays at m_end + 2047
            fprintf(stderr, "ep %d g %d: %d memory tokens injected, question at pos %d\n", ep, g, nomem ? 0 : n, qpos);
        }
        llama_memory_seq_rm(mem, 1, -1, -1); llama_memory_seq_cp(mem, 0, 1, -1, -1);
        decode(std::vector<llama_token>(head.begin() + (gap ? 0 : 1), head.end()), 1, qpos);
        const float *lg = llama_get_logits_ith(ctx, -1); std::vector<float> l(lg, lg + nv); float mx = *std::max_element(l.begin(), l.end());
        double z = 0; for (float x : l) z += std::exp(x - mx); const float lz = mx + (float)std::log(z);
        std::vector<int> ord(nv); for (int i = 0; i < nv; i++) ord[i] = i; std::partial_sort(ord.begin(), ord.begin() + 20, ord.end(), [&](int a, int b) { return l[a] > l[b]; });
        printf("ROW %d %d TOP", ep, g); for (int i = 0; i < 20; i++) printf(" %d:%.4f", ord[i], l[ord[i]] - lz);
        printf(" GEN"); int p = qpos + nh - (gap ? 0 : 1);
        for (int i = 0; i < 40; i++) {
            const float *q = llama_get_logits_ith(ctx, -1); llama_token t = (llama_token)(std::max_element(q, q + nv) - q);
            if (llama_vocab_is_eog(vocab, t)) break; printf(" %d", t); decode({t}, 1, p++);
        }
        printf("\n"); fflush(stdout);
    }
    llama_batch_free(batch); llama_free(ctx); llama_model_free(model); llama_backend_free(); return 0;
}
