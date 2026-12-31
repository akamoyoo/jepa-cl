// Linked by rt40zc_selftest.py. Real engine and files, byte tokenizer and D=1 CPU rows.
#include "duo_rt40.cpp"
#include <cassert>

void llama_backend_init() {}
void llama_backend_free() {}
llama_model_params llama_model_default_params() { return {}; }
llama_context_params llama_context_default_params() { return {}; }
llama_model *llama_model_load_from_file(const char*,llama_model_params) { return nullptr; }
const llama_vocab *llama_model_get_vocab(const llama_model*) { return nullptr; }
llama_context *llama_init_from_model(llama_model*,llama_context_params) { return nullptr; }
void llama_model_free(llama_model*) {}
void llama_free(llama_context*) {}
int llama_model_n_layer(const llama_model*) { return 52; }
int llama_model_n_embd(const llama_model*) { return 1; }
int llama_vocab_n_tokens(const llama_vocab*) { return 258; }
llama_memory_t llama_get_memory(const llama_context*) { return nullptr; }
bool llama_memory_seq_rm(llama_memory_t,int,int,int) { return true; }
static int cursor=0;
void llama_memory_clear(llama_memory_t,bool) {
    cursor=0;
    std::ofstream("context",std::ios::trunc);
}
int llama_tokenize(const llama_vocab*,const char *s,int n,int *out,int cap,bool,bool special) {
    assert(n<=cap);
    if (special && !strcmp(s,"<|image_start|>")) { *out=256; return 1; }
    if (special && !strcmp(s,"<|image_end|>")) { *out=257; return 1; }
    for (int i=0;i<n;i++) out[i]=(unsigned char)s[i];
    return n;
}
int llama_token_to_piece(const llama_vocab*,int t,char *buf,int cap,int,bool) {
    return snprintf(buf,cap,"%s",t==256?"<|image_start|>":"<|image_end|>");
}
llama_batch llama_batch_init(int n,int dim,int) {
    llama_batch b{};
    if (dim) b.embd=new float[n]; else b.token=new int[n];
    b.pos=new int[n]; b.n_seq_id=new int[n]; b.logits=new int8_t[n];
    b.seq_id=new int*[n]; b.seq_id[0]=new int[n];
    for (int i=1;i<n;i++) b.seq_id[i]=b.seq_id[0]+i;
    return b;
}
void llama_batch_free(llama_batch b) {
    delete[] b.token; delete[] b.embd; delete[] b.pos; delete[] b.n_seq_id;
    delete[] b.logits; delete[] b.seq_id[0]; delete[] b.seq_id;
}
int llama_decode(llama_context*,llama_batch b) {
    std::ofstream f("context",std::ios::app);
    for (int i=0;i<b.n_tokens;i++) {
        assert(b.seq_id[i][0]==0 && b.pos[i]==cursor++);
        f.put(b.token?char(b.token[i]):'#');
    }
    if (auto out=hid.wants("l_out-26"))
        hid.capture(*out,true,1,b.n_tokens,4,[&](float *row,size_t offset,size_t) {
            *row=b.pos[offset/4];
        });
    return 0;
}
