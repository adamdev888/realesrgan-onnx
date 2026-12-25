# Real-ESRGAN general x4v3 – ONNX files

Two ONNX files with the small general-purpose Real-ESRGAN upscaling model (`realesr-general-x4v3`, network
SRVGGNetCompact). They enlarge an image 4 times and run on a plain CPU with [ONNX Runtime](https://onnxruntime.ai/).

This repository only changes the file format. Nothing was trained here, and it is not affiliated with the authors of
Real-ESRGAN. The files are attached to the release [`models-1`](../../releases/tag/models-1).

| File | Size | SHA-256 |
|---|---|---|
| `general-x4v3.onnx` | 4,862,560 bytes | `1a353e1a628cc393ae378d27620be1addadbb6cee9cf1e6f3aacc114aa14bbe0` |
| `general-x4v3-dn50.onnx` | 4,862,565 bytes | `fc7995d1251acfcc3401ffabe5871c2e98f0706d903f05bf5cf20c53b862ab63` |

- `general-x4v3.onnx` – the original weights; removes noise and compression artefacts strongly.
- `general-x4v3-dn50.onnx` – 50 % original and 50 % "wdn" weights; weaker denoising, keeps more grain.

To check a download, put the files next to `SHA256SUMS` and run `sha256sum -c SHA256SUMS`.

## Input and output

| | Name | Type | Shape |
|---|---|---|---|
| Input | `input` | float32 | `[1, 3, height, width]` |
| Output | `output` | float32 | `[1, 3, 4 × height, 4 × width]` |

RGB, values 0…1, any height and width. The output is not clipped: limit it to 0…1 before saving. ONNX opset 17, IR version 8.

```python
import numpy as np
import onnxruntime as ort
from PIL import Image

image = np.asarray(Image.open("in.png").convert("RGB"), np.float32) / 255
session = ort.InferenceSession("general-x4v3.onnx", providers=["CPUExecutionProvider"])
result = session.run(None, {"input": image.transpose(2, 0, 1)[None]})[0][0]
Image.fromarray((result.clip(0, 1) * 255).round().astype(np.uint8).transpose(1, 2, 0)).save("out.png")
```

Large images need a lot of memory; split them into overlapping tiles. Like every model of this kind, it invents detail:
small letters and digits can change.

## Source

[Real-ESRGAN](https://github.com/xinntao/Real-ESRGAN) by Xintao Wang, Liangbin Xie, Chao Dong and Ying Shan
([paper](https://arxiv.org/abs/2107.10833)). The weights come from its release
[v0.2.5.0](https://github.com/xinntao/Real-ESRGAN/releases/tag/v0.2.5.0):

| Original file | SHA-256 |
|---|---|
| `realesr-general-x4v3.pth` | `8dc7edb9ac80ccdc30c3a5dca6616509367f05fbc184ad95b731f05bece96292` |
| `realesr-general-wdn-x4v3.pth` | `1641f8c4464b9f097c9fdda5589273713f67cf59f3d909e0bd688f0cee269dca` |

## How the files were converted

1. The SHA-256 of each `.pth` file was checked, and its `params` were loaded with `torch.load(..., weights_only=True)`.
2. For `general-x4v3-dn50.onnx` every weight is `0.5 × x4v3 + 0.5 × wdn-x4v3`, the authors' own way of setting the
   denoising strength (`dni_weight = [0.5, 0.5]`).
3. The graph was written directly with `onnx.helper`, without tracing: 33 × (3×3 convolution with 64 channels + PReLU), one more
   3×3 convolution with 48 channels, `DepthToSpace` ×4 (mode `CRD`), and the input enlarged ×4 with nearest-neighbour `Resize` added to the
   result. This is the same computation as `SRVGGNetCompact(num_feat=64, num_conv=32, upscale=4, act_type="prelu")`.
4. The weights stay float32: no quantisation and no pruning.
5. The result was compared with the original network in PyTorch on three test images. Differences on a 0…255 scale:

| File | Largest | Mean |
|---|---|---|
| `general-x4v3.onnx` | 0.00185 | 0.000065 |
| `general-x4v3-dn50.onnx` | 0.00579 | 0.000075 |

Versions used: torch 2.16.0 (CPU), onnx 1.24.0, onnxruntime 1.28.0, numpy 2.5.5.

## License

Real-ESRGAN is published under the **BSD 3-Clause License**, Copyright (c) 2021, Xintao Wang. The full text is in
[`LICENSE`](LICENSE), an exact copy from the Real-ESRGAN repository.

**The authors did not publish a separate license for the weights themselves.** The weights are part of the releases of a
repository under the BSD 3-Clause License, and these files are shared under the same terms, with the same copyright notice. If
you need certainty for your use, ask the authors of Real-ESRGAN.
