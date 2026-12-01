"""Plain-PyTorch Qwen3 trainer whose forward reproduces vLLM's bits.

Every op runs the same kernel vLLM runs under VLLM_BATCH_INVARIANT=1, with the
same shapes where the kernel config depends on them. Backward passes use plain
PyTorch math: they only need to be correct, not bitwise equal to anything.

`naive` swaps one op at a time for the textbook (HF-style) version, which is how
each mismatch source is measured.
"""

import torch
import torch.nn.functional as F

import vllm._custom_ops as ops  # noqa: F401  (loads _C)
from vllm.model_executor.determinism import batch_invariant as bi
from vllm.vllm_flash_attn import flash_attn_varlen_func

# ----------------------------------------------------------------------------
# exact-forward / reference-backward ops


class _Linear(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, w):
        ctx.save_for_backward(x, w)
        return bi.linear_batch_invariant(x, w)

    @staticmethod
    def backward(ctx, g):
        x, w = ctx.saved_tensors
        gx = gw = None
        g2 = g.reshape(-1, g.shape[-1])
        if ctx.needs_input_grad[0]:
            gx = (g2 @ w).view(x.shape)
        if ctx.needs_input_grad[1]:
            gw = g2.t() @ x.reshape(-1, x.shape[-1])
        return gx, gw


def _rms_ref(x, w, eps):
    xf = x.float()
    y = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps)
    return (y * w.float()).to(x.dtype)


class _RMSNorm(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, w, eps):
        ctx.save_for_backward(x, w)
        ctx.eps = eps
        return bi.rms_norm_batch_invariant(x, w, eps)

    @staticmethod
    def backward(ctx, g):
        x, w = ctx.saved_tensors
        with torch.enable_grad():
            xd, wd = x.detach().requires_grad_(), w.detach().requires_grad_()
            y = _rms_ref(xd, wd, ctx.eps)
            gx, gw = torch.autograd.grad(y, (xd, wd), g)
        return gx, gw, None


class _AddRMSNorm(torch.autograd.Function):
    """(x, residual) -> (rmsnorm(x + residual), x + residual), vLLM's fused op."""

    @staticmethod
    def forward(ctx, x, r, w, eps):
        out, s = x.clone(), r.clone()
        torch.ops._C.fused_add_rms_norm(out, s, w, eps)
        ctx.save_for_backward(s, w)
        ctx.eps = eps
        return out, s

    @staticmethod
    def backward(ctx, g_out, g_s):
        s, w = ctx.saved_tensors
        with torch.enable_grad():
            sd, wd = s.detach().requires_grad_(), w.detach().requires_grad_()
            y = _rms_ref(sd, wd, ctx.eps)
            gs, gw = torch.autograd.grad(y, (sd, wd), g_out)
        gs = gs + g_s
        return gs, gs, gw, None


class _SiluAndMul(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        ctx.save_for_backward(x)
        d = x.shape[-1] // 2
        out = torch.empty(x.shape[:-1] + (d,), dtype=x.dtype, device=x.device)
        torch.ops._C.silu_and_mul(out, x)
        return out

    @staticmethod
    def backward(ctx, g):
        (x,) = ctx.saved_tensors
        with torch.enable_grad():
            xd = x.detach().requires_grad_()
            d = x.shape[-1] // 2
            y = (F.silu(xd[..., :d].float()) * xd[..., d:].float()).to(x.dtype)
            (gx,) = torch.autograd.grad(y, (xd,), g)
        return gx


def _rope_ref(pos, x, cache, head_size):
    cos, sin = cache.index_select(0, pos).float().chunk(2, dim=-1)
    xs = x.float().view(x.shape[0], -1, head_size)
    x1, x2 = xs.chunk(2, dim=-1)
    c, s = cos.unsqueeze(1), sin.unsqueeze(1)
    o = torch.cat((x1 * c - x2 * s, x2 * c + x1 * s), dim=-1)
    return o.view(x.shape).to(x.dtype)


class _Rope(torch.autograd.Function):
    @staticmethod
    def forward(ctx, pos, q, k, cache, head_size):
        ctx.save_for_backward(pos, cache)
        ctx.head_size = head_size
        qo, ko = q.clone(), k.clone()
        torch.ops._C.rotary_embedding(pos, qo, ko, head_size, cache, True)
        return qo, ko

    @staticmethod
    def backward(ctx, gq, gk):
        pos, cache = ctx.saved_tensors
        # The rotation is orthogonal: the gradient is the inverse rotation.
        neg = cache.clone()
        half = cache.shape[-1] // 2
        neg[:, half:] = -neg[:, half:]
        return (
            None,
            _rope_ref(pos, gq, neg, ctx.head_size),
            _rope_ref(pos, gk, neg, ctx.head_size),
            None,
            None,
        )


class _Attention(torch.autograd.Function):
    """FA3 varlen forward as vLLM calls it (num_splits=1); SDPA backward."""

    @staticmethod
    def forward(ctx, q, k, v, cu, max_len, scale, lens):
        ctx.save_for_backward(q, k, v)
        ctx.lens, ctx.scale = lens, scale
        return flash_attn_varlen_func(
            q, k, v, max_len, cu, max_len, cu_seqlens_k=cu,
            softmax_scale=scale, causal=True, num_splits=1, fa_version=3,
        )

    @staticmethod
    def backward(ctx, g):
        q, k, v = ctx.saved_tensors
        gq, gk, gv = torch.zeros_like(q), torch.zeros_like(k), torch.zeros_like(v)
        start = 0
        with torch.enable_grad():
            for n in ctx.lens:
                sl = slice(start, start + n)
                qs = q[sl].detach().transpose(0, 1).requires_grad_()
                ks = k[sl].detach().transpose(0, 1).requires_grad_()
                vs = v[sl].detach().transpose(0, 1).requires_grad_()
                o = F.scaled_dot_product_attention(
                    qs, ks, vs, is_causal=True, scale=ctx.scale, enable_gqa=True
                )
                a, b, c = torch.autograd.grad(o, (qs, ks, vs), g[sl].transpose(0, 1))
                gq[sl], gk[sl], gv[sl] = a.transpose(0, 1), b.transpose(0, 1), c.transpose(0, 1)
                start += n
        return gq, gk, gv, None, None, None, None


class _TokenLogprob(torch.autograd.Function):
    """vLLM v2 sampler's logprob kernel; softmax backward."""

    @staticmethod
    def forward(ctx, logits, ids):
        from vllm.v1.worker.gpu.sample.logprob import compute_token_logprobs

        lp = compute_token_logprobs(logits, ids[:, None])[:, 0]
        ctx.save_for_backward(logits, ids)
        return lp

    @staticmethod
    def backward(ctx, g):
        logits, ids = ctx.saved_tensors
        p = torch.softmax(logits.float(), dim=-1)
        grad = -p * g[:, None]
        grad.scatter_add_(1, ids[:, None], g[:, None])
        return grad.to(logits.dtype), None


class _BILogprob(_TokenLogprob):
    """What a trainer writes: log_softmax(logits.float()) with batch-invariant ops."""

    @staticmethod
    def forward(ctx, logits, ids):
        ctx.save_for_backward(logits, ids)
        return bi.log_softmax(logits.float(), -1).gather(1, ids[:, None])[:, 0]


# ----------------------------------------------------------------------------
# model


class ExactQwen3(torch.nn.Module):
    def __init__(self, sd, cfg, cos_sin_cache, naive=()):
        super().__init__()
        self.cfg = cfg
        self.naive = set(naive)
        p = lambda t: torch.nn.Parameter(t.cuda().contiguous())  # noqa: E731
        self.embed = p(sd["model.embed_tokens.weight"])
        self.norm = p(sd["model.norm.weight"])
        self.layers = torch.nn.ModuleList()
        for i in range(cfg["num_hidden_layers"]):
            pre = f"model.layers.{i}."
            m = torch.nn.Module()
            for name, key in [
                ("qkv", "self_attn.qkv_proj.weight"),
                ("o", "self_attn.o_proj.weight"),
                ("qn", "self_attn.q_norm.weight"),
                ("kn", "self_attn.k_norm.weight"),
                ("gu", "mlp.gate_up_proj.weight"),
                ("down", "mlp.down_proj.weight"),
                ("ln1", "input_layernorm.weight"),
                ("ln2", "post_attention_layernorm.weight"),
            ]:
                setattr(m, name, p(sd[pre + key]))
            self.layers.append(m)
        self.register_buffer("cos_sin_cache", cos_sin_cache.cuda())
        self.hd = cfg["head_dim"]
        self.nh = cfg["num_attention_heads"]
        self.nkv = cfg["num_key_value_heads"]
        self.eps = cfg["rms_norm_eps"]
        self._li = None

    # -- ops with naive switches ------------------------------------------------
    def linear(self, x, w, tag=""):
        if "linear" in self.naive or tag in self.naive:
            return F.linear(x, w)
        return _Linear.apply(x, w)

    def rms(self, x, w):
        if "rmsnorm" in self.naive:
            # HF Qwen3RMSNorm: rounds to bf16 before the weight multiply
            xf = x.float()
            y = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + self.eps)
            return w * y.to(x.dtype)
        shape = x.shape
        return _RMSNorm.apply(x.reshape(-1, shape[-1]), w, self.eps).view(shape)

    def add_rms(self, x, r, w):
        if "rmsnorm" in self.naive:
            s = x + r
            return self.rms(s, w), s
        return _AddRMSNorm.apply(x, r, w, self.eps)

    def rope(self, pos, q, k):
        if "rope" in self.naive:
            # HF: bf16 cos/sin, bf16 math (three roundings per output)
            cos, sin = self.cos_sin_cache.index_select(0, pos).chunk(2, dim=-1)
            def rot(x):
                xs = x.view(x.shape[0], -1, self.hd)
                x1, x2 = xs.chunk(2, dim=-1)
                c, s = cos.unsqueeze(1), sin.unsqueeze(1)
                return torch.cat((x1 * c - x2 * s, x2 * c + x1 * s), -1).view(x.shape)
            return rot(q), rot(k)
        return _Rope.apply(pos, q, k, self.cos_sin_cache, self.hd)

    def act(self, x):
        if "silu" in self.naive:
            d = x.shape[-1] // 2
            return F.silu(x[..., :d]) * x[..., d:]
        return _SiluAndMul.apply(x)

    def attn(self, q, k, v, cu, max_len, lens):
        scale = self.hd**-0.5
        if "attn" in self.naive:
            out, start = [], 0
            for n in lens:
                sl = slice(start, start + n)
                o = F.scaled_dot_product_attention(
                    q[sl].transpose(0, 1), k[sl].transpose(0, 1), v[sl].transpose(0, 1),
                    is_causal=True, scale=scale, enable_gqa=True,
                )
                out.append(o.transpose(0, 1))
                start += n
            return torch.cat(out)
        return _Attention.apply(q, k, v, cu, max_len, scale, lens)

    # -- forward ----------------------------------------------------------------
    def forward(self, seqs, targets_from):
        """seqs: list of token-id lists. targets_from[i]: first index of seq i
        whose token is scored. Returns a flat fp32 tensor of logprobs, in order."""
        dev = self.embed.device
        lens = [len(s) for s in seqs]
        ids = torch.tensor([t for s in seqs for t in s], device=dev)
        pos = torch.cat([torch.arange(n, device=dev) for n in lens])
        cu = torch.tensor([0] + lens, device=dev).cumsum(0).to(torch.int32)
        max_len = max(lens)
        T = ids.shape[0]

        h = F.embedding(ids, self.embed)
        residual = None
        for li, m in enumerate(self.layers):
            self._li = li
            if residual is None:
                residual = h
                x = self.rms(h, m.ln1)
            else:
                x, residual = self.add_rms(h, residual, m.ln1)
            if "qkv_unfused" in self.naive:
                qs, ks = self.nh * self.hd, self.nkv * self.hd
                wq, wk, wv = m.qkv.split([qs, ks, ks], dim=0)
                q, k, v = self.linear(x, wq), self.linear(x, wk), self.linear(x, wv)
            else:
                qkv = self.linear(x, m.qkv, tag="qkv")
                q, k, v = qkv.split(
                    [self.nh * self.hd, self.nkv * self.hd, self.nkv * self.hd], -1
                )
            q = self.rms(q.reshape(T, self.nh, self.hd), m.qn).reshape(T, -1)
            k = self.rms(k.reshape(T, self.nkv, self.hd), m.kn).reshape(T, -1)
            q, k = self.rope(pos, q, k)
            a = self.attn(
                q.view(T, self.nh, self.hd), k.view(T, self.nkv, self.hd),
                v.reshape(T, self.nkv, self.hd), cu, max_len, lens,
            )
            h = self.linear(a.reshape(T, -1), m.o, tag="o")
            x, residual = self.add_rms(h, residual, m.ln2)
            h = self.linear(self.act(self.linear(x, m.gu, tag="gu")), m.down, tag="down")
        self._li = None
        x, _ = self.add_rms(h, residual, self.norm)

        # positions whose next token is scored
        sel, tgt, start = [], [], 0
        for s, n, t0 in zip(seqs, lens, targets_from):
            sel.extend(range(start + t0 - 1, start + n - 1))
            tgt.extend(s[t0:])
            start += n
        sel = torch.tensor(sel, device=dev)
        tgt = torch.tensor(tgt, device=dev)
        logits = self.linear(x[sel], self.embed, tag="lm_head")
        if "logprob" in self.naive:
            return torch.log_softmax(logits.float(), -1).gather(1, tgt[:, None])[:, 0]
        if "logprob_fp32" in self.naive:
            return _TokenLogprob.apply(logits.float(), tgt)
        if "logprob_bi" in self.naive:
            return _BILogprob.apply(logits, tgt)
        # vLLM's raw-logprob path feeds the model's bf16 logits to the kernel.
        return _TokenLogprob.apply(logits, tgt)


# ----------------------------------------------------------------------------
# LoRA (Tinker-style: every linear layer), exact forward through vLLM's punica
# Triton kernels, reference backward.

_LORA_META = {}


def _lora_meta(T, device):
    from vllm.lora.ops.triton_ops.lora_kernel_metadata import LoRAKernelMeta

    key = (T, str(device))
    if key not in _LORA_META:
        meta = LoRAKernelMeta.make(max_loras=1, max_num_tokens=T, device=device)
        meta.prepare_tensors(torch.zeros(T, dtype=torch.int32, device=device))
        _LORA_META.clear()
        _LORA_META[key] = meta
    return _LORA_META[key].meta_args(T, False)


class _LoRA(torch.autograd.Function):
    """y_base + sum_i expand(shrink(x, A_i), B_i) per slice, as vLLM's
    add_lora_linear computes it. A_i: [1, 1, r, in], B_i: [1, 1, out_i, r]."""

    @staticmethod
    def forward(ctx, x, y_base, n, *ab):
        from vllm.lora.ops.triton_ops import lora_expand, lora_shrink

        As, Bs = ab[:n], ab[n:]
        T, r = x.shape[0], As[0].shape[2]
        meta = _lora_meta(T, x.device)
        buf = torch.empty((n, T, r), dtype=torch.float32, device=x.device)
        lora_shrink(x, tuple(As), buf, *meta, 1.0)
        y = y_base.clone()
        lora_expand(buf, tuple(Bs), y, *meta, offset_start=0, add_inputs=True)
        ctx.save_for_backward(x, *ab)
        ctx.n = n
        return y

    @staticmethod
    def backward(ctx, g):
        x, *ab = ctx.saved_tensors
        n = ctx.n
        As, Bs = ab[:n], ab[n:]
        xf, gf = x.float(), g.float()
        gx = torch.zeros_like(xf)
        gAs, gBs, off = [], [], 0
        for A, B in zip(As, Bs):
            a, b = A[0, 0].float(), B[0, 0].float()
            gi = gf[:, off: off + b.shape[0]]
            s = xf @ a.t()
            gs = gi @ b
            gBs.append((gi.t() @ s).to(B.dtype).view_as(B))
            gAs.append((gs.t() @ xf).to(A.dtype).view_as(A))
            gx += gs @ a
            off += b.shape[0]
        return (gx.to(x.dtype), g, None, *gAs, *gBs)


LORA_TARGETS = {"qkv": 3, "o": 1, "gu": 2, "down": 1}


class ExactQwen3LoRA(ExactQwen3):
    def __init__(self, sd, cfg, cos_sin_cache, rank, naive=(), seed=0, b_std=0.0):
        super().__init__(sd, cfg, cos_sin_cache, naive=naive)
        for p in self.parameters():
            p.requires_grad_(False)
        g = torch.Generator(device="cpu").manual_seed(seed)
        self.rank = rank
        self.lora = torch.nn.ParameterDict()
        hd, nh, nkv = self.hd, self.nh, self.nkv
        I = cfg["intermediate_size"]
        H = cfg["hidden_size"]
        outs = {"qkv": [nh * hd, nkv * hd, nkv * hd], "o": [H], "gu": [I, I], "down": [H]}
        ins = {"qkv": H, "o": nh * hd, "gu": H, "down": I}
        for li in range(len(self.layers)):
            for t, n in LORA_TARGETS.items():
                for s in range(n):
                    a = torch.empty(1, 1, rank, ins[t]).uniform_(
                        -1 / ins[t] ** 0.5, 1 / ins[t] ** 0.5, generator=g)
                    b = torch.randn(1, 1, outs[t][s], rank, generator=g) * b_std
                    self.lora[f"{li}_{t}_{s}_A"] = torch.nn.Parameter(a.bfloat16().cuda())
                    self.lora[f"{li}_{t}_{s}_B"] = torch.nn.Parameter(b.bfloat16().cuda())
        self._li = None

    def lora_ab(self, li, t):
        n = LORA_TARGETS[t]
        return n, [self.lora[f"{li}_{t}_{s}_A"] for s in range(n)] + [
            self.lora[f"{li}_{t}_{s}_B"] for s in range(n)]

    def linear(self, x, w, tag=""):
        y = super().linear(x, w, tag)
        if tag in LORA_TARGETS and self._li is not None:
            n, ab = self.lora_ab(self._li, tag)
            if "lora" in self.naive:
                # PEFT: (x @ A^T) @ B^T in the module dtype, added to the base output
                outs = [(x @ A[0, 0].t()) @ B[0, 0].t() for A, B in zip(ab[:n], ab[n:])]
                y = y + torch.cat(outs, dim=-1)
            else:
                y = _LoRA.apply(x, y, n, *ab)
        return y
