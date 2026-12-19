# glacial-worker

Serves the `Compute` gRPC service of [compute.proto](compute.proto) (copied from the glacial repo) for one GGUF model, on the CPU:

- `ExpertForward`: applies one routed expert to rows of activations, read straight from the model file's expert tensors (any ggml type).
- `CoreStep`: a session that decodes tokens with `llama_set_moe_experts_callback`. Each MoE layer streams one `ExpertCall` per selected expert (with the rows of every token routed to it), waits for the `ExpertResult`s, applies the router weights and continues. `AppendTokens` decodes more tokens in the same session. With `local_experts` the core computes its own experts (reference run).

Build (needs `libgrpc++-dev protobuf-compiler-grpc`; on Ubuntu 24.04 apt has them):

```
cmake -B build && cmake --build build --target glacial-worker
```

End-to-end check with three processes on one machine, using the tiny model from `examples/glacial-moe-hook` and `glacial-split` from the glacial repo:

```
python3 examples/glacial-moe-hook/make_tiny_olmoe.py /tmp/tiny-olmoe.gguf
./build/bin/glacial-worker -m /tmp/tiny-olmoe.gguf --listen 127.0.0.1:50051 &   # core
./build/bin/glacial-worker -m /tmp/tiny-olmoe.gguf --listen 127.0.0.1:50052 &   # expert holder
./build/bin/glacial-worker -m /tmp/tiny-olmoe.gguf --listen 127.0.0.1:50053 &   # expert holder
glacial-split -core 127.0.0.1:50051 -experts 127.0.0.1:50052,127.0.0.1:50053
```

Current limits: every worker loads the whole model (cores still hold the experts, holders still hold the core); activations are float32; no transcript hashes yet.
