// Glacial worker: serves the Compute service of compute.proto for one model.
//   ExpertForward: applies one routed expert to rows of activations
//   CoreStep:      decodes tokens with the MoE experts callback, the experts are computed by the caller (glaciald)
// usage: glacial-worker -m model.gguf [--listen 127.0.0.1:50051] [-t n_threads]

#include "compute.grpc.pb.h"

#include "ggml.h"
#include "ggml-cpu.h"
#include "gguf.h"
#include "llama.h"

#include <grpcpp/grpcpp.h>

#include <clocale>
#include <cstdio>
#include <cstring>
#include <map>
#include <mutex>
#include <string>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <vector>

namespace cv0 = glacial::compute::v0;

// the expert tensors of the model file, read without llama
struct expert_store {
    ggml_context * ctx  = nullptr;
    gguf_context * gctx = nullptr;
    int64_t n_embd = 0;
    int n_threads  = 4;

    void * map  = nullptr; // the model file, mapped read-only and shared with every process mapping it
    size_t map_size = 0;

    bool load(const char * path) {
        gguf_init_params gp = { /*no_alloc =*/ true, /*ctx =*/ &ctx };
        gctx = gguf_init_from_file(path, gp);
        if (gctx == nullptr) {
            return false;
        }
        const int fd = open(path, O_RDONLY);
        if (fd < 0) {
            return false;
        }
        struct stat st;
        if (fstat(fd, &st) != 0) {
            close(fd);
            return false;
        }
        map_size = st.st_size;
        map = mmap(nullptr, map_size, PROT_READ, MAP_SHARED, fd, 0);
        close(fd);
        if (map == MAP_FAILED) {
            map = nullptr;
            return false;
        }
        const size_t data_offset = gguf_get_data_offset(gctx);
        for (int64_t i = 0; i < gguf_get_n_tensors(gctx); i++) {
            ggml_tensor * t = ggml_get_tensor(ctx, gguf_get_tensor_name(gctx, i));
            const size_t off = data_offset + gguf_get_tensor_offset(gctx, i);
            if (t == nullptr || off + ggml_nbytes(t) > map_size) {
                return false;
            }
            t->data = (char *) map + off;
        }
        return true;
    }

    ggml_tensor * get(uint32_t il, const char * kind) const {
        const std::string name = "blk." + std::to_string(il) + "." + kind + ".weight";
        return ggml_get_tensor(ctx, name.c_str());
    }

    // out = down_e(silu(gate_e(h)) * up_e(h)) for each row of h
    std::string forward(uint32_t il, uint32_t e, const std::string & h, std::string & err) const {
        ggml_tensor * gate = get(il, "ffn_gate_exps");
        ggml_tensor * up   = get(il, "ffn_up_exps");
        ggml_tensor * down = get(il, "ffn_down_exps");
        if (!gate || !up || !down) {
            err = "layer has no routed experts";
            return {};
        }
        const int64_t n_embd = gate->ne[0];
        const int64_t n_ff   = gate->ne[1];
        if (e >= gate->ne[2]) {
            err = "expert out of range";
            return {};
        }
        if (h.size() == 0 || h.size() % (n_embd*sizeof(float)) != 0) {
            err = "h is not whole rows of n_embd float32";
            return {};
        }
        const int64_t n_rows = h.size() / (n_embd*sizeof(float));

        const size_t mem = ggml_tensor_overhead()*16 + ggml_graph_overhead() + n_rows*(3*n_ff + 2*n_embd)*sizeof(float) + 1024*1024;
        ggml_init_params ip = { mem, nullptr, false };
        ggml_context * c = ggml_init(ip);

        ggml_tensor * x = ggml_new_tensor_2d(c, GGML_TYPE_F32, n_embd, n_rows);
        memcpy(x->data, h.data(), h.size());

        auto expert = [&](ggml_tensor * w) {
            return ggml_view_2d(c, w, w->ne[0], w->ne[1], w->nb[1], e*w->nb[2]);
        };
        ggml_tensor * g   = ggml_mul_mat(c, expert(gate), x);
        ggml_tensor * u   = ggml_mul_mat(c, expert(up),   x);
        ggml_tensor * act = ggml_swiglu_split(c, g, u);
        ggml_tensor * out = ggml_mul_mat(c, expert(down), act); // [n_embd, n_rows]

        ggml_cgraph * gf = ggml_new_graph(c);
        ggml_build_forward_expand(gf, out);
        const bool ok = ggml_graph_compute_with_ctx(c, gf, n_threads) == GGML_STATUS_SUCCESS;

        std::string res;
        if (ok) {
            res.assign((const char *) out->data, n_rows*n_embd*sizeof(float));
        } else {
            err = "compute failed";
        }
        ggml_free(c);
        return res;
    }
};

// one CoreStep stream: a llama context whose MoE layers ask the stream for their experts
struct core_session {
    grpc::ServerReaderWriter<cv0::CoreOut, cv0::CoreIn> * stream;
    uint64_t next_call = 1;
    bool failed = false;
    std::string error;

    void fail(const std::string & msg) {
        if (!failed) {
            failed = true;
            error = msg;
        }
    }
};

static bool experts_from_stream(int32_t il, int64_t n_embd, int64_t n_tokens, int32_t n_expert_used,
        const float * x, const int32_t * ids, const float * weights, float * out, void * user_data) {
    auto * s = static_cast<core_session *>(user_data);
    std::fill(out, out + n_embd*n_tokens, 0.0f);
    if (s->failed) {
        return true;
    }

    // one call per selected expert, with the rows of all tokens routed to it
    struct pending {
        std::vector<int64_t> rows;  // token index of each row
        std::vector<float>   w;     // router weight of each row
        std::string          out;   // the expert's result, once it arrives
    };
    std::map<int32_t, pending> by_expert;
    for (int64_t t = 0; t < n_tokens; ++t) {
        for (int32_t k = 0; k < n_expert_used; ++k) {
            auto & p = by_expert[ids[t*n_expert_used + k]];
            p.rows.push_back(t);
            p.w.push_back(weights[t*n_expert_used + k]);
        }
    }

    std::map<uint64_t, pending *> calls;
    for (auto & [e, p] : by_expert) {
        cv0::CoreOut msg;
        auto * call = msg.mutable_expert_call();
        const uint64_t id = s->next_call++;
        call->set_call_id(id);
        call->set_layer(il);
        call->set_expert(e);
        std::string h(p.rows.size()*n_embd*sizeof(float), '\0');
        for (size_t r = 0; r < p.rows.size(); ++r) {
            memcpy(&h[r*n_embd*sizeof(float)], x + p.rows[r]*n_embd, n_embd*sizeof(float));
        }
        call->set_h(std::move(h));
        if (!s->stream->Write(msg)) {
            s->fail("stream closed while sending expert calls");
            return true;
        }
        calls[id] = &p;
    }

    while (!calls.empty()) {
        cv0::CoreIn in;
        if (!s->stream->Read(&in)) {
            s->fail("stream closed while waiting for expert results");
            return true;
        }
        if (!in.has_expert_result()) {
            s->fail("expected an expert result");
            return true;
        }
        const auto & r = in.expert_result();
        auto it = calls.find(r.call_id());
        if (it == calls.end()) {
            s->fail("result for an unknown call");
            return true;
        }
        pending & p = *it->second;
        if (r.out().size() != p.rows.size()*n_embd*sizeof(float)) {
            s->fail("expert result has the wrong size");
            return true;
        }
        p.out = r.out();
        calls.erase(it);
    }

    // sum each token's experts in router order, as stock llama.cpp does, so that the result does not
    // depend on the order the holders answer in (float addition is not associative, and with quantized
    // weights the activations are rounded again at every layer, which amplifies the difference)
    std::map<int32_t, size_t> next_row; // per expert, the next of its rows to use; rows are in token order
    for (int64_t t = 0; t < n_tokens; ++t) {
        float * dst = out + t*n_embd;
        for (int32_t k = 0; k < n_expert_used; ++k) {
            const int32_t e = ids[t*n_expert_used + k];
            const pending & p = by_expert[e];
            const size_t row = next_row[e]++;
            const float * o = (const float *) p.out.data() + row*n_embd;
            for (int64_t i = 0; i < n_embd; ++i) {
                dst[i] += p.w[row] * o[i];
            }
        }
    }

    cv0::CoreOut done;
    done.mutable_layer_done()->set_layer(il);
    s->stream->Write(done);
    return true;
}

class compute_service final : public cv0::Compute::Service {
public:
    compute_service(llama_model * model, const expert_store & experts, int n_threads) : model(model), experts(experts), n_threads(n_threads) {}

    grpc::Status ExpertForward(grpc::ServerContext *, const cv0::ExpertReq * req, cv0::ExpertResp * resp) override {
        std::string err;
        std::string out = experts.forward(req->layer(), req->expert(), req->h(), err);
        if (!err.empty()) {
            return grpc::Status(grpc::StatusCode::INVALID_ARGUMENT, err);
        }
        resp->set_out(std::move(out));
        return grpc::Status::OK;
    }

    grpc::Status CoreStep(grpc::ServerContext *, grpc::ServerReaderWriter<cv0::CoreOut, cv0::CoreIn> * stream) override {
        cv0::CoreIn in;
        if (!stream->Read(&in) || !in.has_start()) {
            return grpc::Status(grpc::StatusCode::INVALID_ARGUMENT, "first message must be start");
        }
        const auto & start = in.start();

        llama_context_params cp = llama_context_default_params();
        cp.n_ctx           = 2048;
        cp.n_batch         = 512;
        cp.n_threads       = n_threads;
        cp.n_threads_batch = n_threads;
        llama_context * ctx = llama_init_from_model(model, cp);
        if (ctx == nullptr) {
            return grpc::Status(grpc::StatusCode::INTERNAL, "cannot create context");
        }

        core_session s;
        s.stream = stream;
        if (!start.local_experts()) {
            llama_set_moe_experts_callback(ctx, experts_from_stream, &s);
        }

        llama_batch_ext * batch = llama_batch_ext_init(ctx);
        const int32_t n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model));
        llama_pos pos = 0;
        grpc::Status status = grpc::Status::OK;

        std::vector<uint32_t> tokens(start.tokens().begin(), start.tokens().end());
        while (true) {
            if (tokens.empty() || pos + (llama_pos) tokens.size() > (llama_pos) cp.n_ctx) {
                status = grpc::Status(grpc::StatusCode::INVALID_ARGUMENT, "no tokens, or context full");
                break;
            }
            llama_batch_ext_clear(batch);
            for (size_t i = 0; i < tokens.size(); ++i) {
                if (tokens[i] >= (uint32_t) n_vocab) {
                    status = grpc::Status(grpc::StatusCode::INVALID_ARGUMENT, "token out of range");
                    break;
                }
                const int32_t idx = llama_batch_ext_add_token(batch, 0, (llama_token) tokens[i]);
                const llama_pos p = pos + (llama_pos) i;
                llama_batch_ext_set_pos(batch, idx, &p);
            }
            if (!status.ok()) {
                break;
            }
            llama_batch_ext_set_output_logits(batch, (int32_t) tokens.size() - 1, true);
            const int ret = llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch);
            if (s.failed) {
                status = grpc::Status(grpc::StatusCode::ABORTED, s.error);
                break;
            }
            if (ret != 0) {
                status = grpc::Status(grpc::StatusCode::INTERNAL, "decode failed");
                break;
            }
            pos += (llama_pos) tokens.size();

            cv0::CoreOut msg;
            const float * logits = llama_get_logits_ith(ctx, -1);
            msg.mutable_logits()->set_values(std::string((const char *) logits, n_vocab*sizeof(float)));
            if (!stream->Write(msg)) {
                break;
            }

            if (!stream->Read(&in)) {
                break; // client is done
            }
            if (!in.has_append()) {
                status = grpc::Status(grpc::StatusCode::INVALID_ARGUMENT, "expected append");
                break;
            }
            tokens.assign(in.append().tokens().begin(), in.append().tokens().end());
        }

        llama_batch_ext_free(batch);
        llama_free(ctx);
        return status;
    }

private:
    llama_model * model;
    const expert_store & experts;
    int n_threads;
};

int main(int argc, char ** argv) {
    std::setlocale(LC_NUMERIC, "C");
    std::string model_path;
    std::string listen = "127.0.0.1:50051";
    int n_threads = 4;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "-m" && i + 1 < argc) {
            model_path = argv[++i];
        } else if (a == "--listen" && i + 1 < argc) {
            listen = argv[++i];
        } else if (a == "-t" && i + 1 < argc) {
            n_threads = std::stoi(argv[++i]);
        } else {
            fprintf(stderr, "usage: %s -m model.gguf [--listen host:port] [-t n_threads]\n", argv[0]);
            return 2;
        }
    }
    if (model_path.empty()) {
        fprintf(stderr, "usage: %s -m model.gguf [--listen host:port] [-t n_threads]\n", argv[0]);
        return 2;
    }

    llama_backend_init();
    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = 0;
    llama_model * model = llama_model_load_from_file(model_path.c_str(), mp);
    if (model == nullptr) {
        return 1;
    }
    expert_store experts;
    experts.n_threads = n_threads;
    if (!experts.load(model_path.c_str())) {
        fprintf(stderr, "cannot read %s\n", model_path.c_str());
        return 1;
    }

    compute_service service(model, experts, n_threads);
    grpc::ServerBuilder builder;
    builder.SetMaxReceiveMessageSize(256*1024*1024);
    builder.SetMaxSendMessageSize(256*1024*1024);
    builder.AddListeningPort(listen, grpc::InsecureServerCredentials());
    builder.RegisterService(&service);
    std::unique_ptr<grpc::Server> server = builder.BuildAndStart();
    if (!server) {
        fprintf(stderr, "cannot listen on %s\n", listen.c_str());
        return 1;
    }
    fprintf(stderr, "glacial-worker: listening on %s\n", listen.c_str());
    server->Wait();

    if (experts.map) {
        munmap(experts.map, experts.map_size);
    }
    gguf_free(experts.gctx);
    ggml_free(experts.ctx);
    llama_model_free(model);
    llama_backend_free();
    return 0;
}
