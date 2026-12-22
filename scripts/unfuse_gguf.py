"""Rewrite a new-layout Qwen3.5 GGUF into the older layout PocketPal's llama.cpp reads:
split fused attn_qkv_gate -> attn_qkv + attn_gate, ssm_beta_alpha -> ssm_beta + ssm_alpha,
drop the extra next-token-prediction block. Quantized rows are sliced as raw bytes (no requantizing)."""
import sys
import numpy as np
from gguf import GGUFReader, GGUFWriter, GGUFValueType

src, dst, swap_qkv, swap_ba = sys.argv[1], sys.argv[2], sys.argv[3] == "1", sys.argv[4] == "1"
r = GGUFReader(src)
arch = "qwen35"
n_main = int(r.fields[f"{arch}.nextn_predict_layers"].parts[-1][0])
blocks = int(r.fields[f"{arch}.block_count"].parts[-1][0]) - n_main
w = GGUFWriter(dst, arch)
skip = {f"{arch}.nextn_predict_layers", f"{arch}.attention.recurrent_layers", "general.architecture"}
for f in r.fields.values():
    if f.name.startswith("GGUF.") or f.name in skip:
        continue
    if f.name == f"{arch}.block_count":
        w.add_uint32(f.name, blocks); continue
    vt = f.types[0]
    sub = f.types[-1] if vt == GGUFValueType.ARRAY else None
    w.add_key_value(f.name, f.contents(), vt, sub_type=sub)

out = []
for t in r.tensors:
    p = t.name.split(".")
    if p[0] == "blk" and int(p[1]) >= blocks:
        continue
    d = t.data
    if t.name.endswith("attn_qkv_gate.weight"):
        qkv, gate = (d[2048:], d[:2048]) if swap_qkv else (d[:-2048], d[-2048:])
        out += [(t.name.replace("qkv_gate", "qkv"), qkv, t.tensor_type), (t.name.replace("qkv_gate", "gate"), gate, t.tensor_type)]
    elif t.name.endswith("ssm_beta_alpha.weight"):
        a, b = d[:16], d[16:]
        beta, alpha = (b, a) if swap_ba else (a, b)
        out += [(t.name.replace("beta_alpha", "beta"), beta, t.tensor_type), (t.name.replace("beta_alpha", "alpha"), alpha, t.tensor_type)]
    else:
        out.append((t.name, d, t.tensor_type))
for name, d, tt in out:
    d = np.ascontiguousarray(d)
    w.add_tensor_info(name, d.shape, d.dtype, d.nbytes, tt)
w.write_header_to_file(); w.write_kv_data_to_file(); w.write_ti_data_to_file()
for _, d, _ in out:
    w.write_tensor_data(np.ascontiguousarray(d))
w.close()
print("blocks", blocks, "tensors", len(out))
