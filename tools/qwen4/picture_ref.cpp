// picture_ref MODEL TOKEN... : the logits of llama.cpp (processor) for a prompt of the small
// Qwen4 test model with a picture in it, as src/test/.../Qwen4PassSuite feeds it: six tokens,
// a picture of 3 columns and 3 rows whose value i of row r is 0.05 * sin(0.37 i + 1.3 r), then
// the tokens that are left. Prints, as JSON, the logits after row 33, after row 59 and after
// the last row (the suite gives it the 50 tokens of its prompt 'far' four times: 209 rows,
// of whose 52 blocks the indexer reads 8).
// Build: g++ -O1 -I include picture_ref.cpp -L build/bin -lllama -Wl,-rpath,build/bin -o picture_ref
#include "llama.h"
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

static void decode_tokens(llama_context * ctx, const std::vector<llama_token> & ids, llama_pos pos0) {
    std::vector<llama_token> tok(ids);
    std::vector<llama_pos> pos(ids.size());
    std::vector<int32_t> n_seq(ids.size(), 1);
    std::vector<llama_seq_id> zero(1, 0);
    std::vector<llama_seq_id *> seq(ids.size(), zero.data());
    std::vector<int8_t> out(ids.size(), 0);
    for (size_t i = 0; i < ids.size(); i++) pos[i] = pos0 + (llama_pos) i;
    out.back() = 1;
    llama_batch batch = { (int32_t) ids.size(), tok.data(), nullptr, pos.data(), n_seq.data(), seq.data(), out.data() };
    if (llama_decode(ctx, batch) != 0) { fprintf(stderr, "decode failed\n"); exit(1); }
}

static void print_logits(llama_context * ctx, const llama_vocab * vocab, const char * name, bool last) {
    const float * logits = llama_get_logits_ith(ctx, -1);
    printf("  \"%s\": [", name);
    for (int i = 0; i < llama_vocab_n_tokens(vocab); i++) printf("%s%.6f", i ? ", " : "", logits[i]);
    printf("]%s\n", last ? "" : ",");
}

int main(int argc, char ** argv) {
    llama_backend_init();
    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = 0;
    llama_model * model = llama_model_load_from_file(argv[1], mp);
    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = 256; cp.n_batch = 256; cp.n_ubatch = 256; cp.n_threads = 4; cp.n_threads_batch = 4;
    llama_context * ctx = llama_init_from_model(model, cp);
    std::vector<llama_token> ids;
    for (int i = 2; i < argc; i++) ids.push_back(atoi(argv[i]));
    const int dim = llama_model_n_embd_inp(model), columns = 3, rows = 9, before = 6;

    decode_tokens(ctx, std::vector<llama_token>(ids.begin(), ids.begin() + before), 0);

    std::vector<float> embd((size_t) rows * dim);
    for (int r = 0; r < rows; r++) for (int i = 0; i < dim; i++) embd[(size_t) r * dim + i] = (float) (0.05 * sin(0.37 * i + 1.3 * r));
    // Four positions a row, as mtmd lays them out: all times, then all rows, all columns, all zeros.
    std::vector<llama_pos> pos(4 * rows, 0);
    for (int r = 0; r < rows; r++) { pos[r] = before; pos[rows + r] = before + r / columns; pos[2 * rows + r] = before + r % columns; }
    std::vector<int32_t> n_seq(rows, 1);
    std::vector<llama_seq_id> zero(1, 0);
    std::vector<llama_seq_id *> seq(rows, zero.data());
    std::vector<int8_t> out(rows, 0);
    llama_batch picture = { rows, nullptr, embd.data(), pos.data(), n_seq.data(), seq.data(), out.data() };
    if (llama_decode(ctx, picture) != 0) { fprintf(stderr, "decode of the picture failed\n"); return 1; }

    // The text goes on behind the longer side of the picture; row 33 of the sequence is the 18th token after it.
    const llama_pos next = before + columns;
    const int first = 33 - before - rows;
    const llama_vocab * vocab = llama_model_get_vocab(model);
    printf("{\n");
    decode_tokens(ctx, std::vector<llama_token>(ids.begin() + before, ids.begin() + before + first), next);
    print_logits(ctx, vocab, "after33", false);
    const int second = 59 - before - rows;
    decode_tokens(ctx, std::vector<llama_token>(ids.begin() + before + first, ids.begin() + before + second), next + first);
    print_logits(ctx, vocab, "after59", false);
    decode_tokens(ctx, std::vector<llama_token>(ids.begin() + before + second, ids.end()), next + second);
    print_logits(ctx, vocab, "afterAll", true);
    printf("}\n");
    return 0;
}
