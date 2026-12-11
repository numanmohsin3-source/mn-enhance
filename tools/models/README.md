# AI model export

`publish-models.yml` (GitHub Actions → *Publish AI models* → Run workflow) builds the on-device
models and uploads them to the `models-v1` release, which the app downloads on first use.

| File | Model | Source | License |
|---|---|---|---|
| `realesr_general_x4v3.onnx` | Real-ESRGAN general x4v3 (4x HD) | xinntao/Real-ESRGAN | BSD-3-Clause |
| `gfpgan_v14_fp16.onnx` | GFPGAN v1.4 (face restore, fp16) | TencentARC/GFPGAN | Apache-2.0 (+ StyleGAN2 terms) |
| `ddcolor_tiny_fp16.onnx` | DDColor-tiny (colorize) | piddnad/DDColor via edgetools/ddcolor | Apache-2.0 |

`export_models.py` converts the official PyTorch weights to ONNX and checks the ONNX output
against PyTorch before anything is published.
