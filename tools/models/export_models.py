"""Export Real-ESRGAN general x4v3 and GFPGAN v1.4 to ONNX, then verify against PyTorch."""
import sys, os
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
import onnx, onnxruntime as ort
from onnxconverter_common import float16

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "stub"))
sys.path.insert(0, os.path.join(HERE, "garch"))
OUT = os.path.join(HERE, "out")
os.makedirs(OUT, exist_ok=True)


class SRVGGNetCompact(nn.Module):
    """Real-ESRGAN compact architecture (realesr-general-x4v3)."""

    def __init__(self, num_in_ch=3, num_out_ch=3, num_feat=64, num_conv=32, upscale=4):
        super().__init__()
        self.upscale = upscale
        self.body = nn.ModuleList()
        self.body.append(nn.Conv2d(num_in_ch, num_feat, 3, 1, 1))
        self.body.append(nn.PReLU(num_parameters=num_feat))
        for _ in range(num_conv):
            self.body.append(nn.Conv2d(num_feat, num_feat, 3, 1, 1))
            self.body.append(nn.PReLU(num_parameters=num_feat))
        self.body.append(nn.Conv2d(num_feat, num_out_ch * upscale * upscale, 3, 1, 1))
        self.upsampler = nn.PixelShuffle(upscale)

    def forward(self, x):
        out = x
        for layer in self.body:
            out = layer(out)
        out = self.upsampler(out)
        base = F.interpolate(x, scale_factor=self.upscale, mode="nearest")
        return out + base


def check(path, model_fn, x, tol, name):
    with torch.no_grad():
        ref = model_fn(torch.from_numpy(x)).numpy()
    sess = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
    inp = sess.get_inputs()[0].name
    got = sess.run(None, {inp: x})[0]
    err = float(np.abs(ref - got).max())
    print(f"{name}: in={[i.name for i in sess.get_inputs()]} out={[o.name for o in sess.get_outputs()]} "
          f"shape={got.shape} max_abs_err={err:.5f} size={os.path.getsize(path)/1e6:.1f}MB")
    assert err < tol, f"{name} mismatch {err}"


def export_sr():
    m = SRVGGNetCompact()
    sd = torch.load(os.path.join(HERE, "x4v3.pth"), map_location="cpu")
    m.load_state_dict(sd["params"] if "params" in sd else sd, strict=True)
    m.eval()
    path = os.path.join(OUT, "realesr_general_x4v3.onnx")
    dummy = torch.rand(1, 3, 64, 64)
    torch.onnx.export(m, dummy, path, input_names=["input"], output_names=["output"], opset_version=17,
                      dynamic_axes={"input": {2: "h", 3: "w"}, "output": {2: "h4", 3: "w4"}}, dynamo=False)
    x = np.random.rand(1, 3, 96, 80).astype(np.float32)
    check(path, m, x, 1e-3, "realesr")


def export_gfpgan():
    from gfpganv1_clean_arch import GFPGANv1Clean
    m = GFPGANv1Clean(out_size=512, num_style_feat=512, channel_multiplier=2, decoder_load_path=None,
                      fix_decoder=False, num_mlp=8, input_is_latent=True, different_w=True, narrow=1, sft_half=True)
    sd = torch.load(os.path.join(HERE, "GFPGANv1.4.pth"), map_location="cpu")
    m.load_state_dict(sd["params_ema"], strict=True)
    m.eval()

    class Wrap(nn.Module):
        def __init__(self, g):
            super().__init__()
            self.g = g

        def forward(self, x):
            return self.g(x, return_rgb=False, randomize_noise=False)[0]

    w = Wrap(m).eval()
    path32 = os.path.join(OUT, "gfpgan_v14_fp32.onnx")
    torch.onnx.export(w, torch.rand(1, 3, 512, 512) * 2 - 1, path32, input_names=["input"], output_names=["output"],
                      opset_version=17, dynamo=False)
    x = (np.random.rand(1, 3, 512, 512).astype(np.float32) * 2 - 1)
    check(path32, w, x, 2e-3, "gfpgan fp32")
    m16 = float16.convert_float_to_float16(onnx.load(path32), keep_io_types=True)
    path16 = os.path.join(OUT, "gfpgan_v14_fp16.onnx")
    onnx.save(m16, path16)
    check(path16, w, x, 0.08, "gfpgan fp16")


if __name__ == "__main__":
    which = sys.argv[1:] or ["sr", "gfpgan"]
    if "sr" in which:
        export_sr()
    if "gfpgan" in which:
        export_gfpgan()
