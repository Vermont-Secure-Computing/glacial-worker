# glacial-moe-hook

Test for `llama_set_moe_experts_callback` (Glacial split inference, step 1).

With the callback set, each MoE layer still runs its router in the graph, then hands the expert input, the selected experts and their router weights to the callback and uses the returned weighted sum as the layer output. The expert FFNs do not run in the graph. `glaciald` will implement the callback by sending the expert calls to expert holders.

The test computes the experts in the callback on the CPU from the model's F32 expert tensors, and checks that the logits match a stock context (prompt and 8 single-token decode steps), and that zeroing the callback output changes them.

```
python3 examples/glacial-moe-hook/make_tiny_olmoe.py /tmp/tiny-olmoe.gguf   # needs numpy
cmake -B build && cmake --build build --target llama-glacial-moe-hook
./build/bin/llama-glacial-moe-hook /tmp/tiny-olmoe.gguf
```

The tiny model is OLMoE-shaped (3 layers, 8 experts, top-2, random F32 weights, no tokenizer).

Not supported yet with the callback: expert biases, post-expert norms, router weights applied before the experts (Llama 4), and GPU offload of the layers (the callback op runs on the CPU).
