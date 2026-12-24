# Models

## cxr-densenet121

| | |
|---|---|
| Source | TorchXRayVision 1.5.7, weights `densenet121-res224-all` ([model card](https://huggingface.co/torchxrayvision/densenet121-res224-all)) |
| Code licence | Apache-2.0 |
| Weights licence | Apache-2.0, as stated on the model card (read 2026-12-22) |
| Attribution | Cohen et al., "TorchXRayVision: A library of chest X-ray datasets and models", MIDL 2022, arXiv:2111.00595; model arXiv:2002.02497 |
| Trained on | NIH, PadChest, CheXpert, MIMIC-CXR, Google, OpenI, RSNA |
| Export | ONNX opset 17, FP16 weights with FP32 input and output, 18 logits and 18 maps of 7x7 |
| File | 14,207,497 bytes, SHA-256 `226cd98910eb6247b6de7772931aba17be6c0160ad8c2a9fcf3bd522cc8d2a74` |

Limits:

- No tuberculosis output.
- Not evaluated by us on an outside data set. The data sets above must not be used to evaluate it.
- Scores are operating-point normalised: 0.5 is the threshold, not a probability of disease.
- Several training data sets are released for research use only. Check their terms before any use beyond research and learning.

## lobes-totalseg-v2

| | |
|---|---|
| Source | TotalSegmentator v2, task `total` 3 mm (nnU-Net Dataset297), [release `v2.0.0-weights`](https://github.com/wasserth/TotalSegmentator/releases/tag/v2.0.0-weights), zip SHA-256 `0baa2c8de2975600eb31801dd5c1825cd2b356f794498659cf3348714c073394` |
| Weights licence | Apache-2.0: the TotalSegmentator README names the `total` task (read 2026-12-23) |
| Attribution | Wasserthal et al., "TotalSegmentator: robust segmentation of 104 anatomic structures in CT images", Radiology: Artificial Intelligence, 2023 |
| Export | ONNX opset 17, FP16 weights with FP32 input and output, any patch whose sides are multiples of 16; 7 channels: other, LUL, LLL, RUL, RML, RLL, trachea. Conv3d rewritten as Conv2d (same numbers) |
| File | 33,524,527 bytes, SHA-256 `04689eb47ed717b84925d06d879c01dc4c87fb990f4de762b0be1a9869c1a0b8` |
| Input | `[1, 1, d, h, w]`: d runs inferior to superior, h posterior to anterior, w left to right (RAS stored z, y, x). CT in Hounsfield units, 3 mm, clipped to [-1004, 1588], minus -50.387, over 503.392 |

Limits:

- Measured by us on four CTs of the TotalSegmentator dataset, at a 64x96x96 patch: lobe Dice 0.940 to 0.976, trachea
  0.866 to 0.906. The labels are the dataset's own and the cases may be in its training set, so this is not an outside
  evaluation.
- Expected to be worse where the lung is badly diseased. A mask is not a finding.
