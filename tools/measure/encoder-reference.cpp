// Runs the embedding path of Ollama's installed llama.cpp library without a listening socket.
// Build against the headers of the installed runner. It writes one ID line and vector per input.
#include <llama.h>
#include <algorithm>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

int main(int argc, char **argv) {
    if (argc < 4) {
        std::cerr << "usage: encoder-reference OLLAMA_LIB GGUF TEXT [TEXT ...]\n";
        return 2;
    }
    ggml_backend_load_all_from_path(argv[1]);
    llama_backend_init();
    auto load = llama_model_default_params();
    ggml_backend_dev_t cpu_only[] = {nullptr};
    load.devices = cpu_only;
    load.n_gpu_layers = 0;
    auto model = llama_model_load_from_file(argv[2], load);
    if (!model) return 1;
    auto vocab = llama_model_get_vocab(model);
    std::vector<std::vector<llama_token>> prompts;
    unsigned capacity = 256;
    for (int i = 3; i < argc; ++i) {
        std::string text(argv[i]);
        std::vector<llama_token> ids(text.size() + 4);
        int count = llama_tokenize(vocab, text.data(), text.size(), ids.data(), ids.size(), true, true);
        if (count < 1 || unsigned(count) > llama_model_n_ctx_train(model)) return 1;
        ids.resize(count);
        prompts.push_back(std::move(ids));
        capacity = std::max(capacity, unsigned(count));
    }
    auto params = llama_context_default_params();
    params.n_ctx = params.n_batch = params.n_ubatch = capacity;
    params.n_threads = params.n_threads_batch = 6;
    params.offload_kqv = params.op_offload = false;
    params.embeddings = true;
    auto ctx = llama_init_from_model(model, params);
    if (!ctx) return 1;
    std::cerr << "rope type " << llama_model_rope_type(model) << "\n";
    std::cout << std::setprecision(9);
    for (auto &ids : prompts) {
        int count = ids.size();
        for (int j = 0; j < count; ++j) std::cout << (j ? " " : "") << ids[j];
        std::cout << "\n";
        auto batch = llama_batch_get_one(ids.data(), count);
        if (auto memory = llama_get_memory(ctx)) llama_memory_clear(memory, true);
        if (llama_encode(ctx, batch) != 0) return 1;
        auto vector = llama_get_embeddings_seq(ctx, 0);
        if (!vector) return 1;
        int width = llama_model_n_embd_out(model);
        double squares = 0;
        for (int d = 0; d < width; ++d) squares += double(vector[d]) * vector[d];
        for (int d = 0; d < width; ++d) std::cout << (d ? " " : "") << vector[d] / std::sqrt(squares);
        std::cout << std::endl;
    }
    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
}
