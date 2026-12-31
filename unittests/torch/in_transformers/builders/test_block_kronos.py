"""
Checks the ``block`` strategy on tiny random models mirroring the architecture of
`Kronos <https://github.com/shiyu-coder/Kronos>`_ (``Kronos`` and ``KronosTokenizer``),
evaluated with onnx-light.
"""

import math
import unittest

import numpy as np

from yobx.ext_test_case import ExtTestCase, requires_onnx_light


def _make_modules():
    import torch
    from torch import nn
    from torch.nn import functional as F

    class RMSNorm(nn.Module):
        def __init__(self, dim, eps=1e-5):
            super().__init__()
            self.eps = eps
            self.weight = nn.Parameter(torch.ones(dim))

        def forward(self, x):
            normed = x.float() * torch.rsqrt(
                torch.mean(x.float() ** 2, -1, keepdim=True) + self.eps
            )
            return normed.type_as(x) * self.weight

    class FeedForward(nn.Module):
        def __init__(self, d_model, ff_dim):
            super().__init__()
            self.w1 = nn.Linear(d_model, ff_dim, bias=False)
            self.w3 = nn.Linear(d_model, ff_dim, bias=False)
            self.w2 = nn.Linear(ff_dim, d_model, bias=False)

        def forward(self, x):
            return self.w2(F.silu(self.w1(x)) * self.w3(x))

    class RotaryPositionalEmbedding(nn.Module):
        def __init__(self, dim):
            super().__init__()
            self.register_buffer(
                "inv_freq", 1.0 / (10000 ** (torch.arange(0, dim, 2).float() / dim))
            )

        def forward(self, q, k):
            t = torch.arange(q.shape[-2]).type_as(self.inv_freq)
            freqs = torch.einsum("i,j->ij", t, self.inv_freq)
            emb = torch.cat((freqs, freqs), dim=-1)
            cos, sin = emb.cos()[None, None], emb.sin()[None, None]

            def rotate_half(x):
                x1, x2 = x.chunk(2, dim=-1)
                return torch.cat((-x2, x1), dim=-1)

            return q * cos + rotate_half(q) * sin, k * cos + rotate_half(k) * sin

    class Attention(nn.Module):
        def __init__(self, d_model, n_heads, causal):
            super().__init__()
            self.n_heads = n_heads
            self.head_dim = d_model // n_heads
            self.causal = causal
            self.q_proj = nn.Linear(d_model, d_model)
            self.k_proj = nn.Linear(d_model, d_model)
            self.v_proj = nn.Linear(d_model, d_model)
            self.out_proj = nn.Linear(d_model, d_model)
            self.rotary = RotaryPositionalEmbedding(self.head_dim)

        def forward(self, query, key, value, key_padding_mask=None):
            b, n, d = query.shape

            def heads(x):
                return x.view(b, -1, self.n_heads, self.head_dim).transpose(1, 2)

            q, k, v = (
                heads(self.q_proj(query)),
                heads(self.k_proj(key)),
                heads(self.v_proj(value)),
            )
            q, k = self.rotary(q, k)
            mask = None
            if key_padding_mask is not None:
                mask = key_padding_mask[:, None, None, :].expand(-1, self.n_heads, n, -1)
            out = F.scaled_dot_product_attention(
                q, k, v, attn_mask=mask, is_causal=self.causal and mask is None
            )
            return self.out_proj(out.transpose(1, 2).reshape(b, n, d))

    class MultiHeadAttentionWithRoPE(Attention):
        def __init__(self, d_model, n_heads):
            super().__init__(d_model, n_heads, True)

        def forward(self, x):
            return super().forward(x, x, x)

    class MultiHeadCrossAttentionWithRoPE(Attention):
        def __init__(self, d_model, n_heads):
            super().__init__(d_model, n_heads, False)

    class TransformerBlock(nn.Module):
        def __init__(self, d_model, n_heads, ff_dim):
            super().__init__()
            self.norm1 = RMSNorm(d_model)
            self.self_attn = MultiHeadAttentionWithRoPE(d_model, n_heads)
            self.norm2 = RMSNorm(d_model)
            self.ffn = FeedForward(d_model, ff_dim)

        def forward(self, x):
            x = x + self.self_attn(self.norm1(x))
            return x + self.ffn(self.norm2(x))

    class HierarchicalEmbedding(nn.Module):
        def __init__(self, s1_bits, s2_bits, d_model):
            super().__init__()
            self.emb_s1 = nn.Embedding(2**s1_bits, d_model)
            self.emb_s2 = nn.Embedding(2**s2_bits, d_model)
            self.d_model = d_model
            self.fusion_proj = nn.Linear(d_model * 2, d_model)

        def forward(self, s1_ids, s2_ids):
            s1 = self.emb_s1(s1_ids) * math.sqrt(self.d_model)
            s2 = self.emb_s2(s2_ids) * math.sqrt(self.d_model)
            return self.fusion_proj(torch.cat([s1, s2], dim=-1))

    class DependencyAwareLayer(nn.Module):
        def __init__(self, d_model, n_heads=4):
            super().__init__()
            self.cross_attn = MultiHeadCrossAttentionWithRoPE(d_model, n_heads)
            self.norm = RMSNorm(d_model)

        def forward(self, hidden_states, sibling_embed, key_padding_mask=None):
            return self.norm(
                hidden_states
                + self.cross_attn(sibling_embed, hidden_states, hidden_states, key_padding_mask)
            )

    class DualHead(nn.Module):
        def __init__(self, s1_bits, s2_bits, d_model):
            super().__init__()
            self.vocab_s1 = 2**s1_bits
            self.vocab_s2 = 2**s2_bits
            self.proj_s1 = nn.Linear(d_model, self.vocab_s1)
            self.proj_s2 = nn.Linear(d_model, self.vocab_s2)

    class FixedEmbedding(nn.Module):
        def __init__(self, c_in, d_model):
            super().__init__()
            w = torch.zeros(c_in, d_model)
            position = torch.arange(0, c_in).float().unsqueeze(1)
            div = (torch.arange(0, d_model, 2).float() * -(math.log(10000.0) / d_model)).exp()
            w[:, 0::2] = torch.sin(position * div)
            w[:, 1::2] = torch.cos(position * div)
            self.emb = nn.Embedding(c_in, d_model)
            self.emb.weight = nn.Parameter(w, requires_grad=False)

        def forward(self, x):
            return self.emb(x).detach()

    class TemporalEmbedding(nn.Module):
        def __init__(self, d_model, learn_pe):
            super().__init__()
            embed = nn.Embedding if learn_pe else FixedEmbedding
            self.minute_embed = embed(60, d_model)
            self.hour_embed = embed(24, d_model)
            self.weekday_embed = embed(7, d_model)
            self.day_embed = embed(32, d_model)
            self.month_embed = embed(13, d_model)

        def forward(self, x):
            x = x.long()
            return (
                self.hour_embed(x[:, :, 1])
                + self.weekday_embed(x[:, :, 2])
                + self.day_embed(x[:, :, 3])
                + self.month_embed(x[:, :, 4])
                + self.minute_embed(x[:, :, 0])
            )

    class Kronos(nn.Module):
        def __init__(self, s1_bits, s2_bits, n_layers, d_model, n_heads, ff_dim, learn_te):
            super().__init__()
            self.d_model = d_model
            self.embedding = HierarchicalEmbedding(s1_bits, s2_bits, d_model)
            self.time_emb = TemporalEmbedding(d_model, learn_te)
            self.transformer = nn.ModuleList(
                [TransformerBlock(d_model, n_heads, ff_dim) for _ in range(n_layers)]
            )
            self.norm = RMSNorm(d_model)
            self.dep_layer = DependencyAwareLayer(d_model)
            self.head = DualHead(s1_bits, s2_bits, d_model)

        def decode_s1(self, s1_ids, s2_ids, stamp):
            x = self.embedding(s1_ids, s2_ids) + self.time_emb(stamp)
            for layer in self.transformer:
                x = layer(x)
            x = self.norm(x)
            return self.head.proj_s1(x), x

        def decode_s2(self, context, s1_ids, padding_mask=None):
            x = self.dep_layer(context, self.embedding.emb_s1(s1_ids), padding_mask)
            return self.head.proj_s2(x)

    class KronosTokenizer(nn.Module):
        def __init__(self, d_in, d_model, n_heads, ff_dim, n_enc, n_dec, s1_bits, s2_bits):
            super().__init__()
            self.d_in = d_in
            self.s1_bits = s1_bits
            self.s2_bits = s2_bits
            self.codebook_dim = s1_bits + s2_bits
            self.embed = nn.Linear(d_in, d_model)
            self.head = nn.Linear(d_model, d_in)
            self.encoder = nn.ModuleList(
                [TransformerBlock(d_model, n_heads, ff_dim) for _ in range(n_enc - 1)]
            )
            self.decoder = nn.ModuleList(
                [TransformerBlock(d_model, n_heads, ff_dim) for _ in range(n_dec - 1)]
            )
            self.quant_embed = nn.Linear(d_model, self.codebook_dim)
            self.post_quant_embed = nn.Linear(self.codebook_dim, d_model)

        def encode(self, x):
            z = self.embed(x)
            for layer in self.encoder:
                z = layer(z)
            z = F.normalize(self.quant_embed(z), dim=-1)
            bits = (z > 0).long()
            weights = 2 ** torch.arange(self.codebook_dim)
            return [
                (bits[..., : self.s1_bits] * weights[: self.s1_bits]).sum(-1),
                (bits[..., self.s1_bits :] * weights[: self.s2_bits]).sum(-1),
            ]

        def decode(self, indices):
            # KronosTokenizer.indices_to_bits(half=True) expands both ids on codebook_dim // 2.
            mask = 2 ** torch.arange(self.codebook_dim // 2, dtype=torch.long)
            parts = [((ids.unsqueeze(-1) & mask) != 0).float() * 2 - 1 for ids in indices]
            z = self.post_quant_embed(torch.cat(parts, dim=-1) * self.codebook_dim**-0.5)
            for layer in self.decoder:
                z = layer(z)
            return self.head(z)

    return Kronos, KronosTokenizer


def _make_kronos(learn_te=True):
    import torch

    Kronos, _ = _make_modules()
    torch.manual_seed(0)
    return Kronos(4, 4, 2, 32, 4, 64, learn_te).eval()


def _make_tokenizer(s1_bits=4, s2_bits=4):
    import torch

    _, KronosTokenizer = _make_modules()
    torch.manual_seed(0)
    return KronosTokenizer(5, 32, 4, 64, 2, 2, s1_bits, s2_bits).eval()


@requires_onnx_light("0.2.14")
class TestBlockKronos(ExtTestCase):
    def export(self, model, component, **options):
        from yobx.torch import ExportOptions, to_onnx

        return to_onnx(
            model,
            target_opset=options.pop("target_opset", None),
            export_options=ExportOptions(strategy="block", block_component=component, **options),
        ).get_proto()

    def run_model(self, proto, feeds):
        from onnx_light.onnx.reference import ReferenceEvaluator

        sess = ReferenceEvaluator(proto)
        return dict(zip(sess.output_names, sess.run(None, feeds)))

    def kronos_inputs(self, batch=2, sequence=7):
        import torch

        generator = torch.Generator().manual_seed(1)
        s1 = torch.randint(0, 16, (batch, sequence), generator=generator)
        s2 = torch.randint(0, 16, (batch, sequence), generator=generator)
        stamp = torch.stack(
            [
                torch.randint(0, n, (batch, sequence), generator=generator)
                for n in (60, 24, 7, 32, 13)
            ],
            -1,
        )
        return s1, s2, stamp

    def common_decode_s1(self, learn_te, **options):
        import torch

        model = _make_kronos(learn_te)
        s1, s2, stamp = self.kronos_inputs()
        with torch.no_grad():
            logits, context = model.decode_s1(s1, s2, stamp)
        got = self.run_model(
            self.export(model, "decode_s1", **options),
            {"s1_ids": s1.numpy(), "s2_ids": s2.numpy(), "stamp": stamp.numpy()},
        )
        self.assertEqual(list(got), ["s1_logits", "context"])
        self.assertEqualArray(logits.numpy(), got["s1_logits"], atol=1e-4)
        self.assertEqualArray(context.numpy(), got["context"], atol=1e-4)

    def test_decode_s1(self):
        self.common_decode_s1(True)

    def test_decode_s1_fixed_temporal_embedding(self):
        self.common_decode_s1(False)

    def test_decode_s1_attention_operator(self):
        self.common_decode_s1(True, target_opset=23)

    def test_decode_s1_dynamic_shapes(self):
        import torch

        model = _make_kronos()
        proto = self.export(model, "decode_s1")
        for batch, sequence in ((1, 1), (1, 3), (3, 11)):
            with self.subTest(batch=batch, sequence=sequence):
                s1, s2, stamp = self.kronos_inputs(batch, sequence)
                with torch.no_grad():
                    logits, context = model.decode_s1(s1, s2, stamp)
                got = self.run_model(
                    proto, {"s1_ids": s1.numpy(), "s2_ids": s2.numpy(), "stamp": stamp.numpy()}
                )
                self.assertEqualArray(logits.numpy(), got["s1_logits"], atol=1e-4)
                self.assertEqualArray(context.numpy(), got["context"], atol=1e-4)

    def cached_feeds(self, s1, s2, stamp, past):
        feeds = {"s1_ids": s1.numpy(), "s2_ids": s2.numpy(), "stamp": stamp.numpy()}
        for i, (key, value) in enumerate(past):
            feeds[f"past_key_{i}"] = key
            feeds[f"past_value_{i}"] = value
        return feeds

    def empty_past(self, batch, layers=2, heads=4, head_dim=8):
        import numpy as np

        empty = np.zeros((batch, heads, 0, head_dim), dtype=np.float32)
        return [(empty, empty) for _ in range(layers)]

    def test_decode_s1_cached_multi_step(self):
        # Prefill with 4 tokens, then decodes one token at a time with the cache.
        import torch

        model = _make_kronos()
        cached = self.export(model, "decode_s1_cached", target_opset=18)
        s1, s2, stamp = self.kronos_inputs(2, 9)
        with torch.no_grad():
            logits, context = model.decode_s1(s1, s2, stamp)
        past = self.empty_past(2)
        collected = []
        for begin, end in ((0, 4), (4, 5), (5, 6), (6, 9)):
            got = self.run_model(
                cached,
                self.cached_feeds(s1[:, begin:end], s2[:, begin:end], stamp[:, begin:end], past),
            )
            self.assertEqual(
                list(got),
                ["s1_logits", "context"]
                + [f"present_{k}_{i}" for i in range(2) for k in ("key", "value")],
            )
            collected.append((got["s1_logits"], got["context"]))
            past = [(got[f"present_key_{i}"], got[f"present_value_{i}"]) for i in range(2)]
            self.assertEqual(past[0][0].shape[2], end)
        import numpy as np

        self.assertEqualArray(
            logits.numpy(), np.concatenate([c[0] for c in collected], axis=1), atol=1e-4
        )
        accumulated_context = np.concatenate([c[1] for c in collected], axis=1)
        self.assertEqualArray(context.numpy(), accumulated_context, atol=1e-4)
        decode_s2 = self.export(model, "decode_s2")
        with torch.no_grad():
            expected_s2 = model.decode_s2(context, s1[:, -1:])
        got_s2 = self.run_model(
            decode_s2, {"context": accumulated_context, "s1_ids": s1[:, -1:].numpy()}
        )
        self.assertEqualArray(expected_s2.numpy(), got_s2["s2_logits"], atol=1e-4)

    def test_decode_s1_cached_attention_operator(self):
        import torch

        model = _make_kronos()
        cached = self.export(model, "decode_s1_cached", target_opset=23)
        s1, s2, stamp = self.kronos_inputs(1, 6)
        with torch.no_grad():
            logits, _ = model.decode_s1(s1, s2, stamp)
        got = self.run_model(
            cached, self.cached_feeds(s1[:, :5], s2[:, :5], stamp[:, :5], self.empty_past(1))
        )
        past = [(got[f"present_key_{i}"], got[f"present_value_{i}"]) for i in range(2)]
        got = self.run_model(cached, self.cached_feeds(s1[:, 5:], s2[:, 5:], stamp[:, 5:], past))
        self.assertEqualArray(logits.numpy()[:, 5:], got["s1_logits"], atol=1e-4)

    def test_decode_s1_cached_sliding_window(self):
        # Once the window of max_context tokens is full, the whole window is fed again
        # with an empty cache, like the uncached graph.
        model = _make_kronos()
        cached = self.export(model, "decode_s1_cached")
        decode_s1 = self.export(model, "decode_s1")
        s1, s2, stamp = self.kronos_inputs(1, 8)
        window = 5
        past = self.empty_past(1)
        for end in range(1, 9):
            begin = max(0, end - window)
            if end - begin == window and end > window:
                past = self.empty_past(1)
                new = slice(begin, end)
            else:
                new = slice(end - 1, end)
            got = self.run_model(
                cached, self.cached_feeds(s1[:, new], s2[:, new], stamp[:, new], past)
            )
            past = [(got[f"present_key_{i}"], got[f"present_value_{i}"]) for i in range(2)]
            expected = self.run_model(
                decode_s1,
                {
                    "s1_ids": s1[:, begin:end].numpy(),
                    "s2_ids": s2[:, begin:end].numpy(),
                    "stamp": stamp[:, begin:end].numpy(),
                },
            )
            self.assertEqualArray(
                expected["s1_logits"][:, -1], got["s1_logits"][:, -1], atol=1e-4
            )

    def common_decode_s2(self, last_token, **options):
        import torch

        model = _make_kronos()
        s1, s2, stamp = self.kronos_inputs()
        with torch.no_grad():
            _, context = model.decode_s1(s1, s2, stamp)
            if last_token:
                s1 = s1[:, -1:]
            expected = model.decode_s2(context, s1)
        got = self.run_model(
            self.export(model, "decode_s2", **options),
            {"context": context.numpy(), "s1_ids": s1.numpy()},
        )
        self.assertEqual(list(got), ["s2_logits"])
        self.assertEqualArray(expected.numpy(), got["s2_logits"], atol=1e-4)

    def test_decode_s2(self):
        self.common_decode_s2(False)

    def test_decode_s2_padded(self):
        import torch

        model = _make_kronos()
        s1, s2, stamp = self.kronos_inputs()
        with torch.no_grad():
            _, context = model.decode_s1(s1, s2, stamp)
            padding_mask = torch.ones(s1.shape, dtype=torch.bool)
            padding_mask[0, -3:] = False
            padding_mask[1, :2] = False
            expected = model.decode_s2(context, s1, padding_mask)
            unmasked = model.decode_s2(context, s1)
        self.assertGreater(float((expected - unmasked).abs().max()), 1e-3)
        for opset in (18, None, 23):
            with self.subTest(target_opset=opset):
                got = self.run_model(
                    self.export(model, "decode_s2_padded", target_opset=opset),
                    {
                        "context": context.numpy(),
                        "s1_ids": s1.numpy(),
                        "padding_mask": padding_mask.numpy(),
                    },
                )
                self.assertEqual(list(got), ["s2_logits"])
                self.assertEqualArray(expected.numpy(), got["s2_logits"], atol=1e-4)

    def test_decode_s2_last_token(self):
        self.common_decode_s2(True)

    def test_decode_s2_attention_operator(self):
        self.common_decode_s2(True, target_opset=23)

    def test_forecasting_step(self):
        # Mirrors one step of KronosPredictor: decode_s1, choose s1 at the last position,
        # then decode_s2 with this single token.
        import torch

        model = _make_kronos()
        s1, s2, stamp = self.kronos_inputs(1, 5)
        decode_s1 = self.export(model, "decode_s1")
        decode_s2 = self.export(model, "decode_s2")
        with torch.no_grad():
            logits, context = model.decode_s1(s1, s2, stamp)
            next_s1 = logits[:, -1, :].argmax(-1, keepdim=True)
            expected = model.decode_s2(context, next_s1)[:, -1, :]
        got = self.run_model(
            decode_s1, {"s1_ids": s1.numpy(), "s2_ids": s2.numpy(), "stamp": stamp.numpy()}
        )
        got_s1 = got["s1_logits"][:, -1, :].argmax(-1)[:, None]
        self.assertEqual(next_s1.numpy().tolist(), got_s1.tolist())
        got_s2 = self.run_model(decode_s2, {"context": got["context"], "s1_ids": got_s1})
        self.assertEqualArray(expected.numpy(), got_s2["s2_logits"][:, -1, :], atol=1e-4)

    def test_predictor_greedy(self):
        # KronosOnnxPredictor against the loop of KronosPredictor (greedy: top_k=1),
        # with a window smaller than the series to exercise the sliding window.
        import torch
        from yobx.torch.in_transformers.builders.kronos_predictor import (
            KronosOnnxPredictor,
            calc_time_stamps,
        )

        model, tokenizer = _make_kronos(), _make_tokenizer()
        max_context, pred_len, clip = 6, 4, 5
        generator = np.random.default_rng(3)
        x = generator.normal(size=(8, 5)).astype(np.float32) * 3 + 10
        xt = np.datetime64("2024-03-05T13:00") + np.arange(8) * np.timedelta64(5, "m")
        yt = xt[-1] + (np.arange(pred_len) + 1) * np.timedelta64(5, "m")

        mean, std = x.mean(axis=0), x.std(axis=0)
        normalized = np.clip((x - mean) / (std + 1e-5), -clip, clip)
        stamps = np.concatenate([calc_time_stamps(xt), calc_time_stamps(yt)])
        stamp = torch.from_numpy(stamps)[None]
        with torch.no_grad():
            pre, post = tokenizer.encode(torch.from_numpy(normalized)[None])
            for i in range(pred_len):
                current = 8 + i
                start = max(0, current - max_context)
                logits, context = model.decode_s1(
                    pre[:, start:], post[:, start:], stamp[:, start:current]
                )
                next_s1 = logits[:, -1, :].argmax(-1, keepdim=True)
                next_s2 = model.decode_s2(context, next_s1)[:, -1, :].argmax(-1, keepdim=True)
                pre, post = torch.cat([pre, next_s1], 1), torch.cat([post, next_s2], 1)
            z = tokenizer.decode([pre[:, -max_context:], post[:, -max_context:]])
        expected = z[0, -pred_len:].numpy() * (std + 1e-5) + mean

        predictor = KronosOnnxPredictor(
            self.export(tokenizer, "encode"),
            self.export(tokenizer, "decode"),
            self.export(model, "decode_s1"),
            self.export(model, "decode_s2"),
            max_context=max_context,
            clip=clip,
        )
        got = predictor.predict(x, xt, yt, pred_len, top_k=1, sample_count=2, seed=0)
        self.assertEqualArray(expected, got, atol=1e-3)

    def test_decode_s1_int8(self):
        import torch

        model = _make_kronos()
        s1, s2, stamp = self.kronos_inputs()
        with torch.no_grad():
            expected, _ = model.decode_s1(s1, s2, stamp)
        got = self.run_model(
            self.export(model, "decode_s1", block_quantization="int8", block_contrib_ops=False),
            {"s1_ids": s1.numpy(), "s2_ids": s2.numpy(), "stamp": stamp.numpy()},
        )
        self.assertEqualArray(expected.numpy(), got["s1_logits"], atol=0.5)

    def test_kronos_requires_component(self):
        with self.assertRaises(ValueError):
            self.export(_make_kronos(), None)

    def common_tokenizer(self, s1_bits=4, s2_bits=4, shapes=((2, 7),), atol=1e-4, **options):
        import torch

        model = _make_tokenizer(s1_bits, s2_bits)
        encode = self.export(model, "encode", **options)
        decode = self.export(model, "decode", **options)
        torch.manual_seed(2)
        for shape in shapes:
            with self.subTest(shape=shape):
                x = torch.randn(*shape, 5)
                with torch.no_grad():
                    indices = model.encode(x)
                    expected = model.decode(indices)
                encoded = self.run_model(encode, {"x": x.numpy()})
                self.assertEqual(list(encoded), ["s1_ids", "s2_ids"])
                if "block_quantization" not in options:
                    for name, ids in zip(("s1_ids", "s2_ids"), indices):
                        self.assertEqual(ids.numpy().tolist(), encoded[name].tolist())
                got = self.run_model(
                    decode, {"s1_ids": indices[0].numpy(), "s2_ids": indices[1].numpy()}
                )
                self.assertEqual(list(got), ["reconstruction"])
                self.assertEqualArray(expected.numpy(), got["reconstruction"], atol=atol)

    def test_tokenizer_encode_decode(self):
        self.common_tokenizer()

    def test_tokenizer_dynamic_shapes(self):
        self.common_tokenizer(shapes=((1, 1), (1, 4), (3, 9)))

    def test_tokenizer_unequal_bits(self):
        self.common_tokenizer(s1_bits=4, s2_bits=6)

    def test_tokenizer_attention_operator(self):
        self.common_tokenizer(target_opset=23)

    def test_tokenizer_decode_int8(self):
        self.common_tokenizer(atol=0.1, block_quantization="int8", block_contrib_ops=False)

    def test_missing_attribute_kronos(self):
        model = _make_kronos()
        del model.embedding.fusion_proj
        with self.assertRaises(AttributeError) as cm:
            self.export(model, "decode_s1")
        self.assertIn("embedding.fusion_proj", str(cm.exception))

    def test_missing_attribute_transformer_block(self):
        model = _make_kronos()
        del model.transformer[1].self_attn.q_proj
        for component in ("decode_s1", "decode_s1_cached"):
            with self.subTest(component=component):
                with self.assertRaises(AttributeError) as cm:
                    self.export(model, component)
                self.assertIn("transformer[1].self_attn.q_proj.weight", str(cm.exception))
                self.assertIn("'q_proj' is missing", str(cm.exception))

    def test_missing_attribute_dep_layer(self):
        model = _make_kronos()
        model.dep_layer.cross_attn = None
        with self.assertRaises(AttributeError) as cm:
            self.export(model, "decode_s2")
        self.assertIn("dep_layer.cross_attn.rotary.inv_freq", str(cm.exception))

    def test_missing_attribute_cross_attention(self):
        model = _make_kronos()
        attention = model.dep_layer.cross_attn
        heads = attention.n_heads
        del attention.n_heads
        with self.assertRaises(AttributeError) as cm:
            self.export(model, "decode_s2")
        self.assertIn("dep_layer.cross_attn.n_heads", str(cm.exception))

        attention.n_heads = heads
        del attention.out_proj.bias
        with self.assertRaises(AttributeError) as cm:
            self.export(model, "decode_s2_padded")
        self.assertIn("dep_layer.cross_attn.out_proj.bias", str(cm.exception))

    def test_missing_attribute_tokenizer(self):
        model = _make_tokenizer()
        del model.quant_embed
        with self.assertRaises(AttributeError) as cm:
            self.export(model, "encode")
        self.assertIn("quant_embed", str(cm.exception))
        model = _make_tokenizer()
        del model.post_quant_embed
        with self.assertRaises(AttributeError) as cm:
            self.export(model, "decode")
        self.assertIn("post_quant_embed", str(cm.exception))

    def test_missing_attribute_tokenizer_block(self):
        model = _make_tokenizer()
        del model.encoder[0].norm2.eps
        del model.decoder[0].ffn.w3.bias
        for component, path in (
            ("encode", "encoder[0].norm2.eps"),
            ("decode", "decoder[0].ffn.w3.bias"),
        ):
            with self.subTest(component=component):
                with self.assertRaises(AttributeError) as cm:
                    self.export(model, component)
                self.assertIn(path, str(cm.exception))


@requires_onnx_light("0.2.14")
class TestBlockKronosUpstream(ExtTestCase):
    """
    Compares the graphs with the upstream package ``model.kronos`` of
    https://github.com/shiyu-coder/Kronos and its pretrained checkpoints.
    Skipped if the package or the checkpoints are not available.
    """

    kronos_repo = "NeoQuasar/Kronos-small"
    tokenizer_repo = "NeoQuasar/Kronos-Tokenizer-base"

    def load(self, class_name, repo):
        import importlib.util

        if importlib.util.find_spec("model") is None:
            raise unittest.SkipTest("upstream package 'model.kronos' is not available")
        try:
            module = importlib.import_module("model.kronos")
        except ImportError as e:
            raise unittest.SkipTest(f"upstream package 'model.kronos' cannot be imported: {e}")
        if not hasattr(module, class_name):
            raise unittest.SkipTest(f"model.kronos has no {class_name}")
        try:
            return getattr(module, class_name).from_pretrained(repo).eval()
        except OSError as e:
            raise unittest.SkipTest(f"checkpoint {repo!r} is not available: {e}")

    def export(self, model, component, **options):
        from yobx.torch import ExportOptions, to_onnx

        return to_onnx(
            model,
            export_options=ExportOptions(strategy="block", block_component=component, **options),
        ).get_proto()

    def run_model(self, proto, feeds):
        from onnx_light.onnx.reference import ReferenceEvaluator

        sess = ReferenceEvaluator(proto)
        return dict(zip(sess.output_names, sess.run(None, feeds)))

    def test_kronos_graphs(self):
        import torch

        model = self.load("Kronos", self.kronos_repo)
        generator = torch.Generator().manual_seed(1)
        batch, sequence = 2, 9
        s1 = torch.randint(0, 2**model.s1_bits, (batch, sequence), generator=generator)
        s2 = torch.randint(0, 2**model.s2_bits, (batch, sequence), generator=generator)
        stamp = torch.stack(
            [
                torch.randint(0, n, (batch, sequence), generator=generator)
                for n in (60, 24, 7, 32, 13)
            ],
            -1,
        )
        with torch.no_grad():
            logits, context = model.decode_s1(s1, s2, stamp)
            logits_s2 = model.decode_s2(context, s1)
        got = self.run_model(
            self.export(model, "decode_s1"),
            {"s1_ids": s1.numpy(), "s2_ids": s2.numpy(), "stamp": stamp.numpy()},
        )
        self.assertEqualArray(logits.numpy(), got["s1_logits"], atol=1e-3)
        self.assertEqualArray(context.numpy(), got["context"], atol=1e-3)
        got_s2 = self.run_model(
            self.export(model, "decode_s2"), {"context": context.numpy(), "s1_ids": s1.numpy()}
        )
        self.assertEqualArray(logits_s2.numpy(), got_s2["s2_logits"], atol=1e-3)

    def test_kronos_int8_int4(self):
        import torch

        model = self.load("Kronos", self.kronos_repo)
        generator = torch.Generator().manual_seed(1)
        s1 = torch.randint(0, 2**model.s1_bits, (1, 8), generator=generator)
        s2 = torch.randint(0, 2**model.s2_bits, (1, 8), generator=generator)
        stamp = torch.zeros((1, 8, 5), dtype=torch.int64)
        with torch.no_grad():
            expected, _ = model.decode_s1(s1, s2, stamp)
        feeds = {"s1_ids": s1.numpy(), "s2_ids": s2.numpy(), "stamp": stamp.numpy()}
        for quantization, tolerance in (("int8", 0.1), ("int4", 0.5)):
            with self.subTest(quantization=quantization):
                got = self.run_model(
                    self.export(
                        model,
                        "decode_s1",
                        block_quantization=quantization,
                        block_contrib_ops=False,
                    ),
                    feeds,
                )
                error = float(np.abs(expected.numpy() - got["s1_logits"]).max())
                scale = float(np.abs(expected.numpy()).max())
                self.assertLess(error, tolerance * scale)

    def test_tokenizer_graphs(self):
        import torch

        model = self.load("KronosTokenizer", self.tokenizer_repo)
        torch.manual_seed(2)
        x = torch.randn(2, 9, model.d_in)
        with torch.no_grad():
            indices = model.encode(x, half=True)
            expected = model.decode(indices, half=True)
        encoded = self.run_model(self.export(model, "encode"), {"x": x.numpy()})
        for name, ids in zip(("s1_ids", "s2_ids"), indices):
            self.assertEqual(ids.numpy().tolist(), encoded[name].tolist())
        got = self.run_model(
            self.export(model, "decode"),
            {"s1_ids": indices[0].numpy(), "s2_ids": indices[1].numpy()},
        )
        self.assertEqualArray(expected.numpy(), got["reconstruction"], atol=1e-3)


if __name__ == "__main__":
    unittest.main(verbosity=2)
