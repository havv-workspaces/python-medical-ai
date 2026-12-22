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
