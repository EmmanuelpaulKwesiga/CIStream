"""Export the trained causal Conv-TasNet to a streaming Core ML model.

    python tools/export_coreml.py --checkpoint best.pt --out ConvTasNetStream.mlpackage

The Core ML model processes one chunk per call and carries the model's
memory in a flat state vector:

    inputs:  audio      [1, CHUNK]      16 kHz samples
             state_in   [1, STATE]      zeros at the start of a stream
             max_frames [1]             cLN history cap in encoder frames
    outputs: enhanced   [1, CHUNK]      cleaned samples, delayed by one hop (1 ms)
             state_out  [1, STATE]      pass to the next call as state_in

cLN statistics are stored as running means (mean, mean of squares, frame
count) instead of running sums, so they stay accurate in float32. With
max_frames >= the stream length this is exactly the trained cumulative cLN;
a smaller value caps how much history the statistics keep (1000 frames = 1 s).
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from cistream.checkpoint import load_model  # noqa: E402


class StreamExport(nn.Module):
    def __init__(self, model, chunk: int):
        super().__init__()
        self.m = model
        cfg = model.cfg
        self.S, self.L, self.N = cfg.stride, cfg.L, cfg.N
        if chunk % self.S:
            raise ValueError("chunk must be a multiple of the hop")
        self.chunk = chunk
        self.T = chunk // self.S
        self.register_buffer("steps", torch.arange(1, self.T + 1, dtype=torch.float32).view(1, 1, self.T))
        # state layout: (name, shape without batch)
        layout = [("enc", (1, self.L - self.S)), ("norm_in", (3,))]
        for i, blk in enumerate(model.separator.blocks):
            layout += [(f"n1_{i}", (3,)), (f"dc_{i}", (cfg.H, blk.dconv.context)), (f"n2_{i}", (3,))]
        layout.append(("dec", (1, self.S)))
        self.layout = layout
        self.sizes = [int(np.prod(s)) for _, s in layout]
        self.state_size = sum(self.sizes)

    def cln(self, norm, x, st, cap):
        # x [1, C, T]; st [1, 3] = mean, mean of squares, frames
        m, q, f = st[:, 0:1].unsqueeze(-1), st[:, 1:2].unsqueeze(-1), st[:, 2:3].unsqueeze(-1)
        f0 = torch.minimum(f, cap)
        s = x.mean(dim=1, keepdim=True)
        s2 = (x * x).mean(dim=1, keepdim=True)
        denom = f0 + self.steps
        mean = (f0 * m + torch.cumsum(s, dim=2)) / denom
        msq = (f0 * q + torch.cumsum(s2, dim=2)) / denom
        var = torch.clamp(msq - mean * mean, min=0.0)
        y = (x - mean) * torch.rsqrt(var + norm.eps) * norm.gamma + norm.beta
        new = torch.cat([mean[..., -1], msq[..., -1], (f0 + float(self.T)).view(1, 1)], dim=1)
        return y, new

    def forward(self, audio, state_in, max_frames):
        cap = max_frames.view(1, 1, 1)
        parts, off = {}, 0
        for (name, shape), n in zip(self.layout, self.sizes):
            parts[name] = state_in[:, off:off + n].reshape((1,) + tuple(shape))
            off += n
        out = {}
        S = self.S
        xx = torch.cat([parts["enc"], audio.unsqueeze(1)], dim=2)
        w = self.m.encoder(xx)
        out["enc"] = xx[..., self.chunk:]

        sep = self.m.separator
        h, out["norm_in"] = self.cln(sep.input_norm, w, parts["norm_in"], cap)
        h = sep.bottleneck(h)
        skip_sum = None
        for i, blk in enumerate(sep.blocks):
            g, out[f"n1_{i}"] = self.cln(blk.norm1, blk.act1(blk.in_conv(h)), parts[f"n1_{i}"], cap)
            gg = torch.cat([parts[f"dc_{i}"], g], dim=2)
            g = blk.dconv.conv(gg)
            out[f"dc_{i}"] = gg[..., self.T:]
            g, out[f"n2_{i}"] = self.cln(blk.norm2, blk.act2(g), parts[f"n2_{i}"], cap)
            h = h + blk.res_conv(g)
            sk = blk.skip_conv(g)
            skip_sum = sk if skip_sum is None else skip_sum + sk
        mask = torch.sigmoid(sep.mask_conv(sep.out_act(skip_sum)))
        y = self.m.decoder(w * mask)                          # [1, 1, T*S + S]
        y = torch.cat([y[..., :S] + parts["dec"], y[..., S:]], dim=2)
        enhanced = y[..., : self.chunk].reshape(1, self.chunk)
        out["dec"] = y[..., self.chunk:]
        state_out = torch.cat([out[name].reshape(1, -1) for name, _ in self.layout], dim=1)
        return enhanced, state_out


def stream_torch(wrapper, x, cap):
    state = torch.zeros(1, wrapper.state_size)
    outs = []
    for i in range(0, len(x) - wrapper.chunk + 1, wrapper.chunk):
        y, state = wrapper(torch.from_numpy(x[i:i + wrapper.chunk]).view(1, -1).float(), state,
                           torch.tensor([cap], dtype=torch.float32))
        outs.append(y[0].numpy())
    return np.concatenate(outs)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--out", default="ConvTasNetStream.mlpackage")
    p.add_argument("--chunk", type=int, default=256, help="samples per call at 16 kHz (256 = 16 ms)")
    p.add_argument("--test-wav", default=None, help="optional 16 kHz wav for the torch check")
    a = p.parse_args()

    model = load_model(Path(a.checkpoint), device="cpu").eval()
    wrap = StreamExport(model, a.chunk).eval()
    print(f"chunk {a.chunk} samples, state {wrap.state_size} floats")

    # check: streaming wrapper (no cap) == offline model
    if a.test_wav:
        import soundfile as sf
        x, sr = sf.read(a.test_wav, dtype="float32")
        x = x if x.ndim == 1 else x.mean(1)
        assert sr == 16000, "test wav must be 16 kHz"
    else:
        rng = np.random.default_rng(0)
        x = (0.05 * rng.standard_normal(16000 * 3)).astype(np.float32)
    x = x[: len(x) // a.chunk * a.chunk]
    with torch.no_grad():
        ref = model(torch.from_numpy(x).view(1, -1))[0, 0].numpy()
        got = stream_torch(wrap, x, 1e9)
    S = model.cfg.stride
    err = np.abs(got[S:] - ref[:-S]).max() / (np.abs(ref).max() + 1e-12)
    print(f"streaming wrapper vs. offline model: max relative difference {err:.2e}")
    if err > 1e-3:
        sys.exit("mismatch - not exporting")

    import coremltools as ct
    ex = (torch.zeros(1, a.chunk), torch.zeros(1, wrap.state_size), torch.tensor([4000.0]))
    with torch.no_grad():
        traced = torch.jit.trace(wrap, ex)
    mlmodel = ct.convert(
        traced,
        inputs=[ct.TensorType(name="audio", shape=(1, a.chunk)),
                ct.TensorType(name="state_in", shape=(1, wrap.state_size)),
                ct.TensorType(name="max_frames", shape=(1,))],
        outputs=[ct.TensorType(name="enhanced"), ct.TensorType(name="state_out")],
        convert_to="mlprogram",
        compute_precision=ct.precision.FLOAT32,
        minimum_deployment_target=ct.target.iOS17,
    )
    mlmodel.short_description = (f"Causal Conv-TasNet speech enhancement, 16 kHz, {a.chunk} samples per call, "
                                 f"state {wrap.state_size} floats")
    mlmodel.save(a.out)
    print("saved", a.out)


if __name__ == "__main__":
    main()
