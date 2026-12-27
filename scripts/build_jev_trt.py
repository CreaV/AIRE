"""Build a native NVIDIA TensorRT 11.5 INT4/FP16 engine for social-jev-1.7B-preview.

Compiles the 28-layer Qwen3 backbone + linear DecisionHead directly via TensorRT
strongly-typed INetworkDefinition (blockwise-128 INT4 W4A16 weight-only quantization
+ native add_attention_v2 GQA with arbitrary boolean packed visibility masks).
Keeps embed_tokens on CPU so the GPU only stores the ~850MB INT4 engine.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import time
from pathlib import Path

import ml_dtypes
import numpy as np
import tensorrt as trt
import torch
from safetensors import safe_open


def calibrate_jev_fp8_scales(model_dir: Path) -> dict[str, float]:
    """Run a 2-second PTQ calibration pass over diverse voice-agent scenarios to collect
    per-Linear-layer input activation amax scales (amax / 448.0) for Ada FP8 E4M3."""
    from transformers import AutoModel

    print("[JEV-TRT] Running FP8 activation calibration over 10 voice scenarios...", flush=True)
    m = AutoModel.from_pretrained(str(model_dir), trust_remote_code=True, dtype=torch.bfloat16).to("cuda:0").eval()
    amax_map: dict[str, float] = {}
    hooks = []

    def make_hook(name: str):
        def _hook(_mod, inp, _out):
            x = inp[0]
            val = float(x.detach().abs().amax().item())
            if val > amax_map.get(name, 0.0):
                amax_map[name] = val
        return _hook

    for i, layer in enumerate(m.backbone.layers):
        for sub_name, mod in [
            (f"l{i}.q", layer.self_attn.q_proj),
            (f"l{i}.k", layer.self_attn.k_proj),
            (f"l{i}.v", layer.self_attn.v_proj),
            (f"l{i}.o", layer.self_attn.o_proj),
            (f"l{i}.gate", layer.mlp.gate_proj),
            (f"l{i}.up", layer.mlp.up_proj),
            (f"l{i}.down", layer.mlp.down_proj),
        ]:
            hooks.append(mod.register_forward_hook(make_hook(sub_name)))

    calib_reqs = [
        m.Request(
            state="AI说: 明天晴天22度。\n用户插话: 嗯嗯",
            queries=[m.Query(text="Should AI stop speaking (Yes=real interrupt/command, No=brief backchannel like 嗯/好的)?", options=["Yes", "No"], examples=[
                m.Example(state="AI说: 明天晴天22度。\n用户插话: 嗯嗯好的", choice="No"),
                m.Example(state="AI说: 介绍量子计算原理。\n用户插话: 等一下直接说结论", choice="Yes"),
            ])],
        ),
        m.Request(
            state="AI说: 量子力学是研究微观粒子。\n用户插话: 停一下别说了，直接告诉我结果",
            queries=[m.Query(text="Should AI stop speaking (Yes=real interrupt/command, No=brief backchannel like 嗯/好的)?", options=["Yes", "No"], examples=[
                m.Example(state="AI说: 明天晴天22度。\n用户插话: 嗯嗯好的", choice="No"),
                m.Example(state="AI说: 介绍量子计算原理。\n用户插话: 等一下直接说结论", choice="Yes"),
            ])],
        ),
        m.Request(
            state="用户: 帮我上网搜一下今天最新的AI新闻\n静音: 300ms",
            queries=[
                m.Query(text="Has user finished a complete turn ready for reply (No if paused mid-sentence)?", options=["Yes", "No"], examples=[
                    m.Example(state="用户: 帮我查一下今天上海天气\n静音: 300ms", choice="Yes"),
                    m.Example(state="用户: 我想让你帮我那个就是...\n静音: 300ms", choice="No"),
                ]),
                m.Query(text="Route request to best handler:", options=["Casual Chat", "Knowledge Base Search", "Web Search or Tool"], examples=[
                    m.Example(state="用户: 你好能听到我说话吗？随便聊聊", choice="Casual Chat"),
                    m.Example(state="用户: 查一下我上传的知识库文档", choice="Knowledge Base Search"),
                    m.Example(state="用户: 上网搜一下今天最新科技新闻", choice="Web Search or Tool"),
                ]),
            ],
        ),
        m.Request(
            state="上文: 你好，今天有什么可以帮你？\n用户: 帮我查一下我上传的知识库里的项目架构文档\n静音: 450ms",
            queries=[
                m.Query(text="Has user finished a complete turn ready for reply (No if paused mid-sentence)?", options=["Yes", "No"]),
                m.Query(text="Route request to best handler:", options=["Casual Chat", "Knowledge Base Search", "Web Search or Tool", "Cancel Background Task"]),
            ],
        ),
        m.Request(
            state="用户: 我想让你帮我那个就是...\n静音: 200ms",
            queries=[m.Query(text="Has user finished a complete turn ready for reply (No if paused mid-sentence)?", options=["Yes", "No"])],
        ),
        m.Request(
            state="用户: 确认执行\n静音: 400ms\n待确认: 调用外部接口",
            queries=[m.Query(text="Classify tool approval response:", options=["Approve", "Reject", "Unrelated"])],
        ),
        m.Request(
            state="User: Can you search the web for the latest TensorRT FP8 benchmarks?\nSilence: 350ms",
            queries=[
                m.Query(text="Has user finished a complete turn ready for reply?", options=["Yes", "No"]),
                m.Query(text="Route request to best handler:", options=["Casual Chat", "Knowledge Base Search", "Web Search or Tool"]),
            ],
        ),
    ]
    with torch.inference_mode():
        for req in calib_reqs:
            m.query([req])
    for h in hooks:
        h.remove()
    del m
    torch.cuda.empty_cache()

    # Add small 1.05x headroom so unseen tokens don't clip E4M3 max (448.0)
    scales = {k: max(v * 1.05, 1e-4) / 448.0 for k, v in amax_map.items()}
    print(f"[JEV-TRT] Calibrated {len(scales)} FP8 activation scales (max_amax={max(amax_map.values()):.2f})", flush=True)
    return scales


def quantize_fp8_tensor(w: torch.Tensor) -> tuple[np.ndarray, float]:
    """Per-tensor symmetric FP8 E4M3 quantization for Ada Tensor Core W8A8 GEMM."""
    w_f = w.detach().to(torch.float32)
    max_abs = max(float(w_f.abs().amax().item()), 1e-7)
    scale = max_abs / 448.0
    q_f = (w_f / scale).clamp(-448.0, 448.0).cpu().numpy()
    q_fp8 = np.ascontiguousarray(q_f.astype(ml_dtypes.float8_e4m3fn))
    return q_fp8, scale


def quantize_int4_blockwise(
    w: torch.Tensor, group_size: int = 128, scale_dtype: torch.dtype = torch.bfloat16
) -> tuple[np.ndarray, torch.Tensor]:
    """Symmetric blockwise INT4 quantization for TensorRT IDequantizeLayer (axis=1).

    Input w: [N, K] float/bf16.
    Returns:
      packed_u8: np.ndarray uint8 [N, K // 2], low nibble = even col, high nibble = odd col
      scales: torch.Tensor [N, K // group_size] contiguous in scale_dtype
    """
    w_f = w.detach().to(torch.float32)
    N, K = w_f.shape
    assert K % group_size == 0 and K % 2 == 0, f"Incompatible shape {w_f.shape}"
    w_g = w_f.view(N, K // group_size, group_size)
    max_abs = w_g.abs().amax(dim=-1).clamp(min=1e-7)
    scales = (max_abs / 7.0).to(scale_dtype).contiguous()
    # Quantize using the exact rounded scale_dtype value to minimize quantization drift
    scales_f = scales.to(torch.float32).unsqueeze(-1)
    q = torch.round(w_g / scales_f).clamp(-7, 7).to(torch.int8).view(N, K)
    # Two's complement 4-bit nibble packing: even -> low nibble, odd -> high nibble
    q_np = q.cpu().numpy()
    low = (q_np[:, 0::2] & 0x0F).astype(np.uint8)
    high = ((q_np[:, 1::2] & 0x0F) << 4).astype(np.uint8)
    packed = np.ascontiguousarray(low | high, dtype=np.uint8)
    return packed, scales.cpu().contiguous()


def build_jev_engine(
    model_dir: Path,
    output_path: Path,
    precision: str = "int4_bf16",
    group_size: int = 128,
    min_len: int = 16,
    opt_len: int = 256,
    max_len: int = 1024,
) -> None:
    cfg_json = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
    bcfg = cfg_json["backbone_config"]
    num_layers = int(bcfg["num_hidden_layers"])
    hidden_size = int(bcfg["hidden_size"])
    inter_size = int(bcfg["intermediate_size"])
    num_heads = int(bcfg["num_attention_heads"])
    num_kv_heads = int(bcfg["num_key_value_heads"])
    head_dim = int(bcfg["head_dim"])
    rms_eps = float(bcfg["rms_norm_eps"])

    use_int4 = precision.startswith("int4")
    use_fp8 = precision.startswith("fp8")
    use_half = precision.endswith("fp16")
    act_trt = trt.DataType.HALF if use_half else trt.DataType.BF16
    act_torch = torch.float16 if use_half else torch.bfloat16

    fp8_act_scales: dict[str, float] = {}
    if use_fp8:
        fp8_act_scales = calibrate_jev_fp8_scales(model_dir)

    print(
        f"[JEV-TRT] Building engine: precision={precision} layers={num_layers} "
        f"H={hidden_size} inter={inter_size} heads={num_heads}/{num_kv_heads}x{head_dim} "
        f"L=[{min_len},{opt_len},{max_len}]",
        flush=True,
    )

    logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(logger)
    net = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))

    # Keep all numpy/torch buffers alive until build_serialized_network finishes!
    keep_alive: list[object] = []

    def const_act(tensor: torch.Tensor, shape: tuple[int, ...] | None = None) -> trt.ITensor:
        t = tensor.detach().to(act_torch).cpu().contiguous()
        keep_alive.append(t)
        sh = tuple(t.shape) if shape is None else shape
        return net.add_constant(sh, trt.Weights(act_trt, t.data_ptr(), t.numel())).get_output(0)

    def const_f32(arr: np.ndarray) -> trt.ITensor:
        a = np.ascontiguousarray(arr, dtype=np.float32)
        keep_alive.append(a)
        return net.add_constant(tuple(a.shape), trt.Weights(trt.DataType.FLOAT, a.ctypes.data, a.size)).get_output(0)

    def const_i64(vals: list[int]) -> trt.ITensor:
        a = np.ascontiguousarray(vals, dtype=np.int64)
        keep_alive.append(a)
        return net.add_constant((len(vals),), trt.Weights(trt.DataType.INT64, a.ctypes.data, a.size)).get_output(0)

    def cast(x: trt.ITensor, dt: trt.DataType) -> trt.ITensor:
        return net.add_cast(x, dt).get_output(0)

    def rms_norm(x: trt.ITensor, w_tensor: torch.Tensor, ndim: int) -> trt.ITensor:
        x_f = cast(x, trt.DataType.FLOAT)
        sq = net.add_elementwise(x_f, x_f, trt.ElementWiseOperation.PROD).get_output(0)
        axis_bit = 1 << (ndim - 1)
        mean = net.add_reduce(sq, trt.ReduceOperation.AVG, axis_bit, keep_dims=True).get_output(0)
        eps_shape = (1,) * ndim
        eps_c = const_f32(np.full(eps_shape, rms_eps, dtype=np.float32))
        add_eps = net.add_elementwise(mean, eps_c, trt.ElementWiseOperation.SUM).get_output(0)
        sqrt_v = net.add_unary(add_eps, trt.UnaryOperation.SQRT).get_output(0)
        rsqrt = net.add_unary(sqrt_v, trt.UnaryOperation.RECIP).get_output(0)
        normed_f = net.add_elementwise(x_f, rsqrt, trt.ElementWiseOperation.PROD).get_output(0)
        normed = cast(normed_f, act_trt)
        w_shape = (1,) * (ndim - 1) + (int(w_tensor.shape[0]),)
        w_c = const_act(w_tensor, shape=w_shape)
        return net.add_elementwise(normed, w_c, trt.ElementWiseOperation.PROD).get_output(0)

    def linear_proj(x: trt.ITensor, w_tensor: torch.Tensor, name: str) -> trt.ITensor:
        N, K = int(w_tensor.shape[0]), int(w_tensor.shape[1])
        lhs = x
        if use_int4:
            packed, scales = quantize_int4_blockwise(w_tensor, group_size=group_size, scale_dtype=act_torch)
            keep_alive.append(packed)
            keep_alive.append(scales)
            w_c = net.add_constant((N, K), trt.Weights(trt.DataType.INT4, packed.ctypes.data, N * K))
            w_c.name = f"{name}.w_int4"
            s_c = net.add_constant((N, K // group_size), trt.Weights(act_trt, scales.data_ptr(), scales.numel()))
            s_c.name = f"{name}.scale"
            dq = net.add_dequantize(w_c.get_output(0), s_c.get_output(0), act_trt)
            dq.axis = 1
            dq.name = f"{name}.dq"
            w_out = dq.get_output(0)
        elif use_fp8:
            # Hardware Ada sm_89 FP8 E4M3 W8A8 Tensor Core GEMM (Q/DQ on both activation and weight)
            q_fp8, w_scale = quantize_fp8_tensor(w_tensor)
            keep_alive.append(q_fp8)
            ws_t = torch.tensor(w_scale, dtype=act_torch)
            keep_alive.append(ws_t)
            w_c = net.add_constant((N, K), trt.Weights(trt.DataType.FP8, q_fp8.ctypes.data, N * K))
            w_c.name = f"{name}.w_fp8"
            ws_c = net.add_constant((), trt.Weights(act_trt, ws_t.data_ptr(), 1))
            dq_w = net.add_dequantize(w_c.get_output(0), ws_c.get_output(0), act_trt)
            dq_w.name = f"{name}.dq_w"
            w_out = dq_w.get_output(0)

            a_scale = fp8_act_scales.get(name, 1.0 / 448.0)
            as_t = torch.tensor(a_scale, dtype=act_torch)
            keep_alive.append(as_t)
            as_c = net.add_constant((), trt.Weights(act_trt, as_t.data_ptr(), 1))
            q_x = net.add_quantize(x, as_c.get_output(0), trt.DataType.FP8)
            dq_x = net.add_dequantize(q_x.get_output(0), as_c.get_output(0), act_trt)
            lhs = dq_x.get_output(0)
        else:
            w_out = const_act(w_tensor, shape=(N, K))
        mm = net.add_matrix_multiply(lhs, trt.MatrixOperation.NONE, w_out, trt.MatrixOperation.TRANSPOSE)
        mm.name = f"{name}.mm"
        return mm.get_output(0)

    # Network inputs (batch=1 squeezed on hidden_states for fast 2D GEMMs)
    hidden_in = net.add_input("hidden_states", act_trt, (-1, hidden_size))
    cos_in = net.add_input("cos", act_trt, (1, 1, -1, head_dim))
    sin_in = net.add_input("sin", act_trt, (1, 1, -1, head_dim))
    mask_in = net.add_input("attn_mask", trt.DataType.BOOL, (1, 1, -1, -1))

    # Dynamic shape tensors derived from hidden_states shape [L, H]
    h_shape = net.add_shape(hidden_in).get_output(0)  # [2]: (L, H)
    L_1d = net.add_slice(h_shape, (0,), (1,), (1,)).get_output(0)  # [1]: (L,)

    def concat_shape(parts: list[trt.ITensor]) -> trt.ITensor:
        c = net.add_concatenation(parts)
        c.axis = 0
        return c.get_output(0)

    c_1 = const_i64([1])
    c_q_hd = const_i64([num_heads, head_dim])
    c_kv_hd = const_i64([num_kv_heads, head_dim])
    c_h = const_i64([hidden_size])
    c_1_qh = const_i64([1, num_heads])
    c_1_kvh = const_i64([1, num_kv_heads])
    c_qh = const_i64([num_heads])
    c_kvh = const_i64([num_kv_heads])
    c_hd = const_i64([head_dim])
    c_half_d = const_i64([head_dim // 2])

    sh_L_qh_hd = concat_shape([L_1d, c_q_hd])
    sh_L_kvh_hd = concat_shape([L_1d, c_kv_hd])
    sh_1_qh_L_hd = concat_shape([c_1_qh, L_1d, c_hd])
    sh_1_kvh_L_hd = concat_shape([c_1_kvh, L_1d, c_hd])
    sh_qh_L_hd = concat_shape([c_qh, L_1d, c_hd])
    sh_L_H = concat_shape([L_1d, c_h])
    sh_q_half = concat_shape([c_1_qh, L_1d, c_half_d])
    sh_k_half = concat_shape([c_1_kvh, L_1d, c_half_d])

    inv_sqrt_d = const_act(torch.full((1, 1, 1, 1), 1.0 / math.sqrt(head_dim), dtype=act_torch))
    neg_one = const_act(torch.full((1, 1, 1, 1), -1.0, dtype=act_torch))

    def reshape_dyn(x: trt.ITensor, sh: trt.ITensor) -> trt.ITensor:
        shuf = net.add_shuffle(x)
        shuf.set_input(1, sh)
        return shuf.get_output(0)

    def transpose_102(x: trt.ITensor) -> trt.ITensor:
        shuf = net.add_shuffle(x)
        shuf.first_transpose = (1, 0, 2)
        return shuf.get_output(0)

    def apply_rope(x: trt.ITensor, half_sz: trt.ITensor) -> trt.ITensor:
        s1 = net.add_slice(x, (0, 0, 0, 0), (1, 1, 1, head_dim // 2), (1, 1, 1, 1))
        s1.set_input(2, half_sz)
        x1 = s1.get_output(0)
        s2 = net.add_slice(x, (0, 0, 0, head_dim // 2), (1, 1, 1, head_dim // 2), (1, 1, 1, 1))
        s2.set_input(2, half_sz)
        x2 = s2.get_output(0)
        neg_x2 = net.add_elementwise(x2, neg_one, trt.ElementWiseOperation.PROD).get_output(0)
        rot = net.add_concatenation([neg_x2, x1])
        rot.axis = 3
        p1 = net.add_elementwise(x, cos_in, trt.ElementWiseOperation.PROD).get_output(0)
        p2 = net.add_elementwise(rot.get_output(0), sin_in, trt.ElementWiseOperation.PROD).get_output(0)
        return net.add_elementwise(p1, p2, trt.ElementWiseOperation.SUM).get_output(0)

    t0 = time.perf_counter()
    with safe_open(str(model_dir / "model.safetensors"), framework="pt", device="cpu") as sf:
        h = hidden_in
        for i in range(num_layers):
            p = f"backbone.layers.{i}"
            h_norm = rms_norm(h, sf.get_tensor(f"{p}.input_layernorm.weight"), ndim=2)

            q = linear_proj(h_norm, sf.get_tensor(f"{p}.self_attn.q_proj.weight"), f"l{i}.q")
            k = linear_proj(h_norm, sf.get_tensor(f"{p}.self_attn.k_proj.weight"), f"l{i}.k")
            v = linear_proj(h_norm, sf.get_tensor(f"{p}.self_attn.v_proj.weight"), f"l{i}.v")

            q = reshape_dyn(q, sh_L_qh_hd)
            k = reshape_dyn(k, sh_L_kvh_hd)
            v = reshape_dyn(v, sh_L_kvh_hd)

            # Qwen3 per-head QK RMSNorm (in 3D [L, H, D] to keep Myelin FC fusion <= 3D)
            q = rms_norm(q, sf.get_tensor(f"{p}.self_attn.q_norm.weight"), ndim=3)
            k = rms_norm(k, sf.get_tensor(f"{p}.self_attn.k_norm.weight"), ndim=3)

            # Transpose [L, H, D] -> [H, L, D] -> [1, H, L, D]
            q = reshape_dyn(transpose_102(q), sh_1_qh_L_hd)
            k = reshape_dyn(transpose_102(k), sh_1_kvh_L_hd)
            v = reshape_dyn(transpose_102(v), sh_1_kvh_L_hd)

            q = apply_rope(q, sh_q_half)
            k = apply_rope(k, sh_k_half)

            # Scale Q by 1/sqrt(head_dim) for add_attention_v2
            q = net.add_elementwise(q, inv_sqrt_d, trt.ElementWiseOperation.PROD).get_output(0)

            attn = net.add_attention_v2(
                q, k, v, trt.AttentionNormalizationOp.SOFTMAX, trt.CausalMaskKind.NONE
            )
            attn.mask = mask_in
            attn.decomposable = True
            # [1, 16, L, 128] -> [16, L, 128] -> [L, 16, 128] -> [L, 2048]
            attn_out = reshape_dyn(attn.get_output(0), sh_qh_L_hd)
            attn_out = transpose_102(attn_out)
            attn_out = reshape_dyn(attn_out, sh_L_H)
            if use_fp8:
                # Prevent Myelin from propagating FP8 Q/DQ backward into Attention Softmax
                attn_out = cast(cast(attn_out, trt.DataType.FLOAT), act_trt)

            o = linear_proj(attn_out, sf.get_tensor(f"{p}.self_attn.o_proj.weight"), f"l{i}.o")
            h = net.add_elementwise(h, o, trt.ElementWiseOperation.SUM).get_output(0)

            m_norm = rms_norm(h, sf.get_tensor(f"{p}.post_attention_layernorm.weight"), ndim=2)
            gate = linear_proj(m_norm, sf.get_tensor(f"{p}.mlp.gate_proj.weight"), f"l{i}.gate")
            up = linear_proj(m_norm, sf.get_tensor(f"{p}.mlp.up_proj.weight"), f"l{i}.up")
            sig = net.add_activation(gate, trt.ActivationType.SIGMOID).get_output(0)
            silu = net.add_elementwise(gate, sig, trt.ElementWiseOperation.PROD).get_output(0)
            gated = net.add_elementwise(silu, up, trt.ElementWiseOperation.PROD).get_output(0)
            down = linear_proj(gated, sf.get_tensor(f"{p}.mlp.down_proj.weight"), f"l{i}.down")
            h = net.add_elementwise(h, down, trt.ElementWiseOperation.SUM).get_output(0)

        h = rms_norm(h, sf.get_tensor("backbone.norm.weight"), ndim=2)

        # Fuse DecisionHead linear (2048 -> 1) right into the engine in FP32/act precision!
        dh_w = const_act(sf.get_tensor("decision_head.network.0.weight"), shape=(1, hidden_size))
        dh_b = const_act(sf.get_tensor("decision_head.network.0.bias"), shape=(1, 1))
        logits_act = net.add_matrix_multiply(h, trt.MatrixOperation.NONE, dh_w, trt.MatrixOperation.TRANSPOSE).get_output(0)
        logits_act = net.add_elementwise(logits_act, dh_b, trt.ElementWiseOperation.SUM).get_output(0)
        logits_f32 = cast(logits_act, trt.DataType.FLOAT)
        logits_f32.name = "logits"
        net.mark_output(logits_f32)

    print(f"[JEV-TRT] Network graph constructed in {time.perf_counter() - t0:.2f}s. Compiling TensorRT engine...", flush=True)
    t1 = time.perf_counter()

    config = builder.create_builder_config()
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 2 * 1024 * 1024 * 1024)
    profile = builder.create_optimization_profile()
    profile.set_shape("hidden_states", (min_len, hidden_size), (opt_len, hidden_size), (max_len, hidden_size))
    profile.set_shape("cos", (1, 1, min_len, head_dim), (1, 1, opt_len, head_dim), (1, 1, max_len, head_dim))
    profile.set_shape("sin", (1, 1, min_len, head_dim), (1, 1, opt_len, head_dim), (1, 1, max_len, head_dim))
    profile.set_shape("attn_mask", (1, 1, min_len, min_len), (1, 1, opt_len, opt_len), (1, 1, max_len, max_len))
    config.add_optimization_profile(profile)

    serialized = builder.build_serialized_network(net, config)
    if serialized is None:
        raise RuntimeError("TensorRT build_serialized_network returned None")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "wb") as f:
        f.write(memoryview(serialized))
    size_mb = output_path.stat().st_size / 1024 / 1024
    print(f"[JEV-TRT] Saved {output_path} ({size_mb:.1f} MB) in {time.perf_counter() - t1:.1f}s!", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--model-dir",
        default=str(Path(os.getenv("AIRE_MODELS_ROOT", "./models")) / "social-jev-1.7B-preview"),
    )
    parser.add_argument(
        "--precision",
        default="fp8_bf16",
        choices=["fp8_bf16", "fp8_fp16", "int4_bf16", "int4_fp16", "bf16", "fp16"],
    )
    parser.add_argument("--output", default="")
    parser.add_argument("--group-size", type=int, default=128)
    args = parser.parse_args()
    model_dir = Path(args.model_dir)
    out = Path(args.output) if args.output else model_dir / f"jev_backbone_{args.precision}.engine"
    build_jev_engine(model_dir, out, precision=args.precision, group_size=args.group_size)


if __name__ == "__main__":
    main()
