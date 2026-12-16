# SPDX-License-Identifier: Apache-2.0
"""Pack NVIDIA Nemotron 3.5 Decision 8B with native mixed precision or W4A4."""
import argparse
import json
import shutil
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer

from pack_sparkscore import (DTYPE_BF16, DTYPE_F32, DTYPE_FP8_E4M3, DTYPE_NVFP4_E2M1,
                             FP8_E4M3_LUT, MODEL_KIND_SCORER, SafetensorsDir, StreamingGlitWriter,
                             swizzle_sf_128x4)

H, I, V = 4096, 14336, 131072


def fp8_to_fp4(data):
    """Convert E4M3 to E2M1 using a 16-element block maximum, in FP8 units.

    With global scale weight/6, the local scale is exactly the unsigned
    FP8 block maximum. Index by the maximum and original byte, avoiding a
    full FP32 copy of the projection. Break midpoint ties toward even.
    """
    levels = np.array([0, .5, 1, 1.5, 2, 3, 4, 6])
    ratios = FP8_E4M3_LUT[None, :] * 6 / np.maximum(FP8_E4M3_LUT[:128, None], 1e-10)
    distance = np.abs(np.abs(ratios[:, :, None]) - levels)
    distance[:, :, 1::2] += 1e-9
    lut = distance.argmin(axis=2).astype(np.uint8) | ((ratios < 0).astype(np.uint8) << 3)
    n, k = data.shape
    blocks = data.reshape(n, k // 16, 16)
    scales = np.max(blocks & 127, axis=2)
    if scales.max() == 127:
        raise ValueError("non-finite E4M3 weight")
    q = lut[scales[:, :, None], blocks].reshape(n, k)
    return q[:, ::2] | (q[:, 1::2] << 4), swizzle_sf_128x4(scales)


def projection(st, writer, name, paths, widths, k, all_fp4=False):
    """Q/K/V and gate/up share scales in NVIDIA's export. Never assume it."""
    def scalar(key):
        x = float(st.as_f32(key).reshape(()))
        if not np.isfinite(x) or x <= 0:
            raise ValueError(f"bad scale for {key}")
        return x

    def scales(path):
        fp4 = st.has(path + '.weight_scale_2')
        return fp4, scalar(path + '.input_scale'), scalar(path + ('.weight_scale_2' if fp4 else '.weight_scale'))

    fp4, act, weight = scales(paths[0])
    for path, n in zip(paths, widths, strict=True):
        if scales(path) != (fp4, act, weight):
            raise ValueError(f"incompatible scales for {name}")
        if st.index[path + '.weight'][1]['shape'] != [n, k // 2 if fp4 else k]:
            raise ValueError(f"incorrect shape for {path}")
    data = np.concatenate([st.as_u8(p + '.weight') for p in paths])
    if fp4:
        sf = swizzle_sf_128x4(np.concatenate([st.as_u8(p + '.weight_scale') for p in paths]))
    elif all_fp4:
        data, sf = fp8_to_fp4(data)
        fp4, act, weight = True, act / 6, weight / 6
    else:
        sf = np.array([1.0], dtype=np.float32)  # scalar scale pointer, alpha carries both scales
    writer.add(name, DTYPE_NVFP4_E2M1 if fp4 else DTYPE_FP8_E4M3, data.shape, data, weight)
    writer.add(name + '.sf', DTYPE_FP8_E4M3 if fp4 else DTYPE_F32, sf.shape, sf, act)


def pack(src, out, all_fp4=False):
    cfg = json.loads((src / 'config.json').read_text())
    dec = json.loads((src / 'decision.json').read_text())
    if (cfg['architectures'] != ['NemotronForDecision'] or cfg['num_hidden_layers'] != 34
            or cfg['hidden_size'] != H or cfg['intermediate_size'] != I or cfg['head_dim'] != 128
            or cfg['num_attention_heads'] != 32 or cfg['num_key_value_heads'] != 8
            or cfg['vocab_size'] != V or cfg['rms_norm_eps'] != 1e-5):
        raise ValueError("expected NVIDIA Nemotron 3.5 Decision 8B")
    tokenizer = Tokenizer.from_file(str(src / 'tokenizer.json'))
    labels = dec['labels']['choice']
    ids = [tokenizer.encode(s, add_special_tokens=False).ids for s in labels]
    if (len(labels) != 256 or labels != dec['labels']['score'] or labels[:2] != dec['labels']['noul']
            or any(len(r) != 1 for r in ids) or len(set(r[0] for r in ids)) != 256):
        raise ValueError('expected 256 distinct single-token decision codes')
    out.mkdir(parents=True, exist_ok=True)
    st = SafetensorsDir(src)
    writer = StreamingGlitWriter(out / 'nemotron.glit', MODEL_KIND_SCORER,
                                 {'arch': 'nemotron_decision_8b', 'layout': 'w4a4-v1' if all_fp4 else 'mixed-v1'}, 512)
    try:
        def bf16(key, name, shape):
            raw, dims, dtype = st.raw_bytes(key + '.weight')
            if dtype != 'BF16' or tuple(dims) != shape:
                raise ValueError(f"incorrect shape or dtype for {key}")
            writer.add(name, DTYPE_BF16, shape, raw)

        bf16('model.embed_tokens', 'embed', (V, H))
        bf16('model.norm', 'norm', (H,))
        # Read only the label rows, leaving the rest of the 1 GiB head on disk.
        fid, meta = st.index['lm_head.weight']
        if meta['shape'] != [V, H] or meta['dtype'] != 'BF16':
            raise ValueError('unexpected lm_head')
        _, mm, base = st.files[fid]
        selected = np.ndarray((V, H), np.uint16, buffer=mm,
                              offset=base + meta['data_offsets'][0])[[r[0] for r in ids]]
        writer.add('codes', DTYPE_F32, selected.shape, (selected.astype(np.uint32) << 16).view(np.float32))
        for i in range(34):
            p, dst = f'model.layers.{i}.', f'l{i}.'
            bf16(p + 'input_layernorm', dst + 'in', (H,))
            bf16(p + 'post_attention_layernorm', dst + 'post', (H,))
            projection(st, writer, dst + 'qkv', [p + f'self_attn.{x}_proj' for x in 'qkv'], [H, 1024, 1024], H, all_fp4)
            projection(st, writer, dst + 'o', [p + 'self_attn.o_proj'], [H], H, all_fp4)
            projection(st, writer, dst + 'gu', [p + 'mlp.gate_proj', p + 'mlp.up_proj'], [I, I], H, all_fp4)
            projection(st, writer, dst + 'down', [p + 'mlp.down_proj'], [H], I, all_fp4)
        size = writer.finish()
    finally:
        st.close()
        writer.f.close()
    for file in ('tokenizer.json', 'decision.json', 'decision_template.jinja'):
        shutil.copyfile(src / file, out / file)
    (out / 'sparkle.json').write_text(json.dumps(dict(arch='nemotron_decision_8b', weights='nemotron.glit',
                                                        precision='w4a4' if all_fp4 else 'mixed')))
    print(f"Packed {size:,} bytes, {len(writer.descs)} tensors", flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--model-dir', required=True, type=Path)
    parser.add_argument('--out-dir', required=True, type=Path)
    parser.add_argument('--all-fp4', action='store_true')
    args = parser.parse_args()
    pack(args.model_dir, args.out_dir, args.all_fp4)
