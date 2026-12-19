// Checks the MoE experts callback: a context that computes the experts in the callback must give the same logits as a stock context.
// The callback computes the experts on the CPU from the F32 expert tensors of the model file.
// usage: llama-glacial-moe-hook model.gguf

#include "llama.h"
#include "ggml.h"
#include "gguf.h"

#include <algorithm>
#include <clocale>
#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

struct local_experts {
    ggml_context * ctx = nullptr;
    int64_t n_calls = 0;
    int64_t n_rows  = 0;
};

static const float * expert_tensor(local_experts * le, int32_t il, const char * kind, int64_t & ne0, int64_t & ne1) {
    const std::string name = "blk." + std::to_string(il) + "." + kind + ".weight";
    ggml_tensor * t = ggml_get_tensor(le->ctx, name.c_str());
    if (t == nullptr || t->type != GGML_TYPE_F32) {
        fprintf(stderr, "missing F32 tensor %s\n", name.c_str());
        return nullptr;
    }
    ne0 = t->ne[0];
    ne1 = t->ne[1];
    return (const float *) t->data;
}

// out = sum_k weights[k] * down_e(silu(gate_e(x)) * up_e(x)), e = ids[k]
static bool compute_experts(int32_t il, int64_t n_embd, int64_t n_tokens, int32_t n_expert_used,
        const float * x, const int32_t * ids, const float * weights, float * out, void * user_data) {
    auto * le = static_cast<local_experts *>(user_data);
    int64_t ne0, n_ff, ne0_d, ne1_d;
    const float * gate = expert_tensor(le, il, "ffn_gate_exps", ne0, n_ff);
    const float * up   = expert_tensor(le, il, "ffn_up_exps",   ne0, n_ff);
    const float * down = expert_tensor(le, il, "ffn_down_exps", ne0_d, ne1_d);
    if (!gate || !up || !down || ne0 != n_embd || ne0_d != n_ff || ne1_d != n_embd) {
        return false;
    }
    std::vector<float> h(n_ff);
    for (int64_t t = 0; t < n_tokens; ++t) {
        const float * xt = x + t*n_embd;
        float * ot = out + t*n_embd;
        std::fill(ot, ot + n_embd, 0.0f);
        for (int32_t k = 0; k < n_expert_used; ++k) {
            const int32_t e = ids[t*n_expert_used + k];
            const float   w = weights[t*n_expert_used + k];
            const float * g_e = gate + e*n_ff*n_embd;
            const float * u_e = up   + e*n_ff*n_embd;
            const float * d_e = down + e*n_embd*n_ff;
            for (int64_t j = 0; j < n_ff; ++j) {
                float g = 0.0f, u = 0.0f;
                for (int64_t i = 0; i < n_embd; ++i) {
                    g += g_e[j*n_embd + i] * xt[i];
                    u += u_e[j*n_embd + i] * xt[i];
                }
                h[j] = g / (1.0f + std::exp(-g)) * u;
            }
            for (int64_t i = 0; i < n_embd; ++i) {
                float s = 0.0f;
                for (int64_t j = 0; j < n_ff; ++j) {
                    s += d_e[i*n_ff + j] * h[j];
                }
                ot[i] += w * s;
            }
        }
    }
    le->n_calls += 1;
    le->n_rows  += n_tokens;
    return true;
}

static llama_context * new_context(llama_model * model) {
    llama_context_params cp = llama_context_default_params();
    cp.n_ctx     = 256;
    cp.n_batch   = 64;
    cp.n_threads = 2;
    cp.n_threads_batch = 2;
    return llama_init_from_model(model, cp);
}

// decode tokens at pos_0.., return the logits of every token
static bool decode(llama_context * ctx, llama_batch_ext * batch, const std::vector<llama_token> & tokens, llama_pos pos_0, int32_t n_vocab, std::vector<float> & logits) {
    llama_batch_ext_clear(batch);
    for (size_t i = 0; i < tokens.size(); ++i) {
        const int32_t idx = llama_batch_ext_add_token(batch, 0, tokens[i]);
        const llama_pos pos = pos_0 + (llama_pos) i;
        llama_batch_ext_set_pos(batch, idx, &pos);
        llama_batch_ext_set_output_logits(batch, idx, true);
    }
    if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch) != 0) {
        return false;
    }
    logits.clear();
    for (size_t i = 0; i < tokens.size(); ++i) {
        const float * l = llama_get_logits_ith(ctx, (int32_t) i);
        logits.insert(logits.end(), l, l + n_vocab);
    }
    return true;
}

static float max_abs_diff(const std::vector<float> & a, const std::vector<float> & b, float & max_abs) {
    float d = 0.0f;
    max_abs = 0.0f;
    for (size_t i = 0; i < a.size(); ++i) {
        d = std::max(d, std::fabs(a[i] - b[i]));
        max_abs = std::max(max_abs, std::fabs(a[i]));
    }
    return d;
}

int main(int argc, char ** argv) {
    std::setlocale(LC_NUMERIC, "C");
    if (argc != 2) {
        fprintf(stderr, "usage: %s model.gguf\n", argv[0]);
        return 2;
    }
    llama_backend_init();

    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = 0;
    llama_model * model = llama_model_load_from_file(argv[1], mp);
    if (model == nullptr) {
        return 1;
    }
    const int32_t n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model));

    local_experts le;
    gguf_init_params gp = { /*no_alloc =*/ false, /*ctx =*/ &le.ctx };
    gguf_context * gctx = gguf_init_from_file(argv[1], gp);
    if (gctx == nullptr) {
        return 1;
    }

    llama_context * ref = new_context(model);
    llama_context * hooked = new_context(model);
    llama_set_moe_experts_callback(hooked, compute_experts, &le);

    llama_batch_ext * batch_ref = llama_batch_ext_init(ref);
    llama_batch_ext * batch_hk  = llama_batch_ext_init(hooked);

    std::vector<llama_token> prompt;
    for (int i = 0; i < 24; ++i) {
        prompt.push_back((llama_token) ((i * 131 + 7) % n_vocab));
    }

    const float tol = 1e-3f;
    bool ok = true;
    std::vector<float> la, lb;
    float scale;

    if (!decode(ref, batch_ref, prompt, 0, n_vocab, la) || !decode(hooked, batch_hk, prompt, 0, n_vocab, lb)) {
        fprintf(stderr, "decode failed\n");
        return 1;
    }
    float d = max_abs_diff(la, lb, scale);
    printf("prompt (%zu tokens): max |diff| = %.3g (max |logit| = %.3g)\n", prompt.size(), d, scale);
    ok &= d <= tol * std::max(1.0f, scale);

    // greedy generation, one token per decode
    llama_pos pos = (llama_pos) prompt.size();
    for (int step = 0; step < 8; ++step) {
        const float * last = la.data() + la.size() - n_vocab;
        const llama_token next = (llama_token) (std::max_element(last, last + n_vocab) - last);
        if (!decode(ref, batch_ref, { next }, pos, n_vocab, la) || !decode(hooked, batch_hk, { next }, pos, n_vocab, lb)) {
            fprintf(stderr, "decode failed\n");
            return 1;
        }
        d = max_abs_diff(la, lb, scale);
        const bool same = std::max_element(la.begin(), la.end()) - la.begin() == std::max_element(lb.begin(), lb.end()) - lb.begin();
        printf("step %d: token %d, max |diff| = %.3g, same argmax: %s\n", step, next, d, same ? "yes" : "no");
        ok &= same && d <= tol * std::max(1.0f, scale);
        pos++;
    }

    printf("callback: %lld calls, %lld token rows\n", (long long) le.n_calls, (long long) le.n_rows);
    ok &= le.n_calls > 0;

    // the callback output must be what the model uses: dropping the experts must change the logits
    {
        llama_context * dropped = new_context(model);
        llama_set_moe_experts_callback(dropped, [](int32_t, int64_t n_embd, int64_t n_tokens, int32_t, const float *, const int32_t *, const float *, float * out, void *) {
            std::fill(out, out + n_embd*n_tokens, 0.0f);
            return true;
        }, nullptr);
        llama_batch_ext * batch_dr = llama_batch_ext_init(dropped);
        std::vector<float> l0, lr;
        if (!decode(dropped, batch_dr, prompt, 0, n_vocab, l0)) {
            return 1;
        }
        llama_memory_clear(llama_get_memory(ref), true);
        decode(ref, batch_ref, prompt, 0, n_vocab, lr);
        d = max_abs_diff(lr, l0, scale);
        printf("experts dropped: max |diff| = %.3g (must be large)\n", d);
        ok &= d > 0.1f;
        llama_batch_ext_free(batch_dr);
        llama_free(dropped);
    }
    printf("%s\n", ok ? "PASS" : "FAIL");

    llama_batch_ext_free(batch_ref);
    llama_batch_ext_free(batch_hk);
    llama_free(hooked);
    llama_free(ref);
    gguf_free(gctx);
    ggml_free(le.ctx);
    llama_model_free(model);
    llama_backend_free();
    return ok ? 0 : 1;
}
