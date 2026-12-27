"""Native TensorRT 11.5 runtime for social-jev-1.7B-preview (INT4-BF16 / INT4-FP16).

Provides a drop-in `.Request`, `.Query`, `.Example`, `.Result`, `.query([req])` interface
matching SocialJevModel while running the 28-layer Qwen3 backbone + DecisionHead
inside a compiled TensorRT engine with CPU-resident embed_tokens (~0.04ms lookup, saves 622MB VRAM).
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from types import ModuleType
from typing import Any

import numpy as np
import tensorrt as trt
import torch
from safetensors import safe_open
from transformers import AutoConfig, AutoTokenizer

ROLES = ("state", "query", "example", "option", "answer")
ROLE_TO_IDX = {r: i for i, r in enumerate(ROLES)}


def _load_model_module(model_dir: Path, mod_name: str, pkg_name: str = "_social_jev_pkg") -> ModuleType:
    if pkg_name not in sys.modules:
        pkg = ModuleType(pkg_name)
        pkg.__path__ = [str(model_dir)]
        sys.modules[pkg_name] = pkg
    full_name = f"{pkg_name}.{mod_name}"
    if full_name in sys.modules:
        return sys.modules[full_name]
    spec = importlib.util.spec_from_file_location(full_name, str(model_dir / f"{mod_name}.py"))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[full_name] = mod
    spec.loader.exec_module(mod)
    return mod


class JevTrtModel:
    """Drop-in TensorRT replacement for SocialJevModel."""

    def __init__(
        self,
        model_dir: str | Path,
        engine_path: str | Path,
        device: str = "cuda:0",
    ) -> None:
        self.model_dir = Path(model_dir)
        self.engine_path = Path(engine_path)
        self.device = torch.device(device)

        # Load SocialJev types & Processor directly from model_dir without loading PyTorch weights
        types_mod = _load_model_module(self.model_dir, "types")
        data_mod = _load_model_module(self.model_dir, "data")
        attn_mod = _load_model_module(self.model_dir, "attention")

        self.Request = types_mod.Request
        self.Query = types_mod.Query
        self.Example = types_mod.Example
        self.Result = types_mod.Result
        self._Positions = attn_mod.Positions
        self._attention_metadata = attn_mod.attention_metadata
        self._AttentionConfig = attn_mod.AttentionConfig

        cfg_raw = json.loads((self.model_dir / "config.json").read_text(encoding="utf-8"))
        bcfg = cfg_raw["backbone_config"]
        self.hidden_size = int(bcfg["hidden_size"])
        self.head_dim = int(bcfg["head_dim"])
        rope_theta = float(bcfg.get("rope_parameters", {}).get("rope_theta", 1_000_000.0))

        self.config = AutoConfig.from_pretrained(str(self.model_dir), trust_remote_code=True)
        tokenizer = AutoTokenizer.from_pretrained(str(self.model_dir), config=self.config.backbone_config)
        self.processor = data_mod.Processor(tokenizer, self.config)

        attn_cfg = self._AttentionConfig(**cfg_raw.get("attention", {}))
        self.bidirectional = attn_cfg.mask == "bidirectional"
        self.visibility = attn_cfg.visibility(self.device)

        # Load TensorRT engine
        self.trt_logger = trt.Logger(trt.Logger.WARNING)
        self.trt_runtime = trt.Runtime(self.trt_logger)
        with open(self.engine_path, "rb") as f:
            self.engine = self.trt_runtime.deserialize_cuda_engine(f.read())
        if self.engine is None:
            raise RuntimeError(f"Failed to deserialize TensorRT engine: {self.engine_path}")
        self.context = self.engine.create_execution_context()

        # Infer engine activation dtype and sequence bounds from optimization profile
        in_dt = self.engine.get_tensor_dtype("hidden_states")
        self.act_dtype = torch.float16 if in_dt == trt.DataType.HALF else torch.bfloat16
        min_sh, _opt_sh, max_sh = self.engine.get_tensor_profile_shape("hidden_states", 0)
        self.min_len = int(min_sh[0])
        self.max_len = int(max_sh[0])

        # Load embed_tokens onto CPU RAM only (saves 622 MB GPU VRAM; 200-token lookup is ~0.04ms!)
        with safe_open(str(self.model_dir / "model.safetensors"), framework="pt", device="cpu") as sf:
            self.embed_cpu = sf.get_tensor("backbone.embed_tokens.weight").to(self.act_dtype).contiguous()

        # Precompute RoPE cos/sin table on GPU [max_pos, head_dim]
        max_pos = max(4096, self.max_len + 64)
        inv_freq = 1.0 / (
            rope_theta ** (torch.arange(0, self.head_dim, 2, dtype=torch.float32) / self.head_dim)
        )
        t = torch.arange(max_pos, dtype=torch.float32)
        freqs = torch.outer(t, inv_freq)
        emb = torch.cat([freqs, freqs], dim=-1)
        self.cos_table = emb.cos().to(self.device, dtype=self.act_dtype).contiguous()
        self.sin_table = emb.sin().to(self.device, dtype=self.act_dtype).contiguous()

        # Dedicated non-default CUDA stream for optimal TensorRT enqueueV3 performance
        self.stream = torch.cuda.Stream(device=self.device)
        # Pre-allocate output logits buffer up to max_len
        self._logits_buf = torch.empty((self.max_len, 1), device=self.device, dtype=torch.float32)

    def _build_bool_mask(self, batch: Any, padded_len: int) -> torch.Tensor:
        # Fast NumPy metadata construction (avoids per-span torch.tensor allocation overhead)
        meta_np = np.full((padded_len, 4), -1, dtype=np.int64)
        boundaries = batch.message_boundaries[0]
        roles = batch.roles[0]
        start = 0
        problem = -1
        query = -1
        for msg_idx, (boundary, role) in enumerate(zip(boundaries, roles, strict=True)):
            end = boundary + 1
            if role == "state":
                problem += 1
                query = -1
            elif role == "query":
                query += 1
            meta_np[start:end, 0] = ROLE_TO_IDX[role]
            meta_np[start:end, 1] = msg_idx
            meta_np[start:end, 2] = problem
            meta_np[start:end, 3] = query
            start = end

        meta = torch.from_numpy(meta_np).to(self.device, non_blocking=True)  # [L, 4]
        r, m, p, q = meta.unbind(-1)
        idx = torch.arange(padded_len, device=self.device)

        valid = (r[:, None] >= 0) & (r[None, :] >= 0)
        same_msg = m[:, None] == m[None, :]
        within = same_msg & (self.bidirectional | (idx[None, :] <= idx[:, None]))
        scope = (p[:, None] == p[None, :]) & (
            (r[None, :] == 0) | ((r[:, None] != 0) & (q[:, None] == q[None, :]))
        )
        r_clamped = r.clamp(min=0)
        between = (~same_msg) & scope & self.visibility[r_clamped[:, None], r_clamped[None, :]]
        pad_self = (r[:, None] < 0) & (idx[:, None] == idx[None, :])
        return ((valid & (within | between)) | pad_self).view(1, 1, padded_len, padded_len).contiguous()

    @torch.inference_mode()
    def query(self, requests: Any) -> list[list[Any]]:
        req_list = requests if isinstance(requests, list) else [requests]
        # Execute one request at a time (all production calls pass batch=1)
        all_results: list[list[Any]] = []
        for single_req in req_list:
            encoded = self.processor.encode([single_req])
            batch = encoded.batch
            orig_len = int(batch.input_ids.shape[1])
            if orig_len > self.max_len:
                raise ValueError(f"JEV sequence length {orig_len} exceeds TRT max_len {self.max_len}")
            L = max(orig_len, self.min_len)

            ids_cpu = batch.input_ids[0]
            if L > orig_len:
                pad_ids = torch.full((L - orig_len,), self.processor.end_id, dtype=torch.long)
                ids_cpu = torch.cat([ids_cpu, pad_ids], dim=0)

            # Fast CPU embedding lookup (~0.04ms) -> async H2D transfer
            hidden = self.embed_cpu[ids_cpu].to(self.device, non_blocking=True).contiguous()

            pos_ids = self._Positions(batch).value[0]
            if L > orig_len:
                pos_ids = torch.cat([pos_ids, torch.zeros(L - orig_len, dtype=torch.long)], dim=0)
            pos_gpu = pos_ids.to(self.device, non_blocking=True)
            cos = self.cos_table[pos_gpu].view(1, 1, L, self.head_dim).contiguous()
            sin = self.sin_table[pos_gpu].view(1, 1, L, self.head_dim).contiguous()

            mask = self._build_bool_mask(batch, L)
            logits_view = self._logits_buf[:L]

            with torch.cuda.stream(self.stream):
                self.context.set_input_shape("hidden_states", (L, self.hidden_size))
                self.context.set_input_shape("cos", (1, 1, L, self.head_dim))
                self.context.set_input_shape("sin", (1, 1, L, self.head_dim))
                self.context.set_input_shape("attn_mask", (1, 1, L, L))
                self.context.set_tensor_address("hidden_states", hidden.data_ptr())
                self.context.set_tensor_address("cos", cos.data_ptr())
                self.context.set_tensor_address("sin", sin.data_ptr())
                self.context.set_tensor_address("attn_mask", mask.data_ptr())
                self.context.set_tensor_address("logits", logits_view.data_ptr())
                ok = self.context.execute_async_v3(self.stream.cuda_stream)
                if not ok:
                    raise RuntimeError("TensorRT execute_async_v3 failed")
            self.stream.synchronize()

            opt_pos = batch.option_positions.to(self.device)
            opt_logits = logits_view[opt_pos[:, 1], 0]
            opt_indices = batch.option_indices.to(self.device)
            scores = opt_logits[opt_indices.clamp(min=0)].masked_fill(opt_indices < 0, -torch.inf)
            all_results.extend(self.processor.decode(scores, encoded))
        return all_results
