#!/usr/bin/env python3
# Writes a small OLMoE GGUF with random F32 weights and no tokenizer, for tests of the MoE experts callback.
# usage: make_tiny_olmoe.py out.gguf

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "gguf-py"))
import gguf  # noqa: E402

n_vocab, n_embd, n_ff, n_head, n_layer, n_expert, n_expert_used, n_ctx = 512, 128, 96, 4, 3, 8, 2, 256

rng = np.random.default_rng(0)


def rand(*shape, scale=None):
    scale = scale if scale is not None else 1.0 / np.sqrt(shape[-1])
    return (rng.standard_normal(shape) * scale).astype(np.float32)


w = gguf.GGUFWriter(sys.argv[1], "olmoe")
w.add_block_count(n_layer)
w.add_context_length(n_ctx)
w.add_embedding_length(n_embd)
w.add_feed_forward_length(n_ff)
w.add_head_count(n_head)
w.add_head_count_kv(n_head)
w.add_layer_norm_rms_eps(1e-5)
w.add_rope_freq_base(10000.0)
w.add_expert_count(n_expert)
w.add_expert_used_count(n_expert_used)
w.add_vocab_size(n_vocab)
w.add_tokenizer_model("none")
w.add_file_type(gguf.LlamaFileType.ALL_F32)

w.add_tensor("token_embd.weight", rand(n_vocab, n_embd, scale=1.0))
w.add_tensor("output_norm.weight", np.ones(n_embd, dtype=np.float32))
w.add_tensor("output.weight", rand(n_vocab, n_embd))
for i in range(n_layer):
    p = f"blk.{i}."
    w.add_tensor(p + "attn_norm.weight", np.ones(n_embd, dtype=np.float32))
    for t in ("attn_q", "attn_k", "attn_v", "attn_output"):
        w.add_tensor(p + t + ".weight", rand(n_embd, n_embd))
    w.add_tensor(p + "attn_q_norm.weight", np.ones(n_embd, dtype=np.float32))
    w.add_tensor(p + "attn_k_norm.weight", np.ones(n_embd, dtype=np.float32))
    w.add_tensor(p + "ffn_norm.weight", np.ones(n_embd, dtype=np.float32))
    w.add_tensor(p + "ffn_gate_inp.weight", rand(n_expert, n_embd, scale=1.0))
    w.add_tensor(p + "ffn_gate_exps.weight", rand(n_expert, n_ff, n_embd))
    w.add_tensor(p + "ffn_up_exps.weight", rand(n_expert, n_ff, n_embd))
    w.add_tensor(p + "ffn_down_exps.weight", rand(n_expert, n_embd, n_ff))

w.write_header_to_file()
w.write_kv_data_to_file()
w.write_tensors_to_file()
w.close()
