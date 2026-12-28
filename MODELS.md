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

## airway-totalseg-117

| | |
|---|---|
| Source | TotalSegmentator, task `lung_vessels` (nnU-Net Dataset117), [release `v2.5.0-weights`](https://github.com/wasserth/TotalSegmentator/releases/tag/v2.5.0-weights), zip SHA-256 `bdd71e8cf8c38351cf82ead0f854b93b92ea39406633f5a9e85cc72a902fa56e` |
| Weights licence | Apache-2.0: the TotalSegmentator README names the `lung_vessels` task (read 2026-12-24) |
| Attribution | Wasserthal et al., "TotalSegmentator: robust segmentation of 104 anatomic structures in CT images", Radiology: Artificial Intelligence, 2023 |
| Export | ONNX opset 17, FP16 weights with FP32 input and output, Conv3d rewritten as Conv2d; one output, `margin`: airway logit minus the best other logit; patch sides multiples of 16 x 32 x 32 |
| File | 62,027,118 bytes, SHA-256 `f28aad5ecd6f7889febbdc7db8cb831ae624e7f66d3516f68674b5f9691af158` |
| Input | `[1, 1, d, h, w]`, RAS z, y, x at 1.0 x 0.703125 x 0.703125 mm. CT in Hounsfield units, clipped to [-1024, 499], minus -302.0950927734375, over 412.8112487792969 |

Limits:

- FP16 rounds: up to 0.19 from PyTorch on margins of -54 to 7. No voxel changed side on one patch of a real CT
  (AeroPath case 10, 2026-12-24, by hand). The check at export uses noise, which holds no airway: it bounds the
  rounding only.
- Measured by us on four AeroPath CTs (CC BY 4.0) at a 48x96x96 patch; see the app's benchmarks. Not an outside
  evaluation, and whether AeroPath is in the training data is not known.
- Thick slices lose much of the tree (50 of 103 branches at 5 mm on one case). Thin branches may be missing or wrong.

## brain-brats18

| | |
|---|---|
| Source | MONAI model zoo, `brats_mri_segmentation` (SegResNet, 16 filters), [model card](https://huggingface.co/MONAI/brats_mri_segmentation), `models/model.pt` SHA-256 `860ccb3f1c21c99d0410ad8a1ac4ef6b8fab60cec0a503b0ba42675741a750ae` |
| Licence | Apache-2.0 (the bundle's `LICENSE`, read 2026-12-25) |
| Training data | BraTS 2018, 285 cases. Its terms: "free to use and/or refer to the BraTS datasets in your own research", with two citations |
| Authors' statement | "This is an example, not to be used for diagnostic purposes" |
| Export | ONNX opset 17, FP16 weights with FP32 input and output, Conv3d and trilinear upsampling rewritten as 2D work; three logits: tumour core, whole tumour, enhancing |
| File | 9,911,647 bytes, SHA-256 `212ee02b20d8e48bb60a07a1675b4a6f35dd35a2d18de2cdc573706eb642b88c` |
| Input | `[1, 4, x, y, z]`: T1c, T1, T2, FLAIR in that order, RAS, 1 mm, skull-stripped and aligned, each minus its mean over its spread over the voxels that are not 0 |

Limits:

- Gliomas only. Not metastases, meningiomas or strokes.
- Measured by us on 10 cases of the Medical Segmentation Decathlon Task01 (most likely in the training data) with a
  128x96x96 window: mean Dice 0.886 core, 0.874 whole, 0.830 enhancing; with the trained 224x224x144 window 0.923,
  0.911, 0.858. Two cases lost 14 to 15 points with the small window. No tumour of 1 mL or more was missed entirely.
- Without T1c the enhancing part is all but gone (Dice 0.00 to 0.02 on 3 cases); T1c shifted 3 mm: 0.60 to 0.66.
- Not tried on scans with the skull in, or on brains without a glioma.

The approved publication of the sample case and the model on the public site is the owner's decision (2026-12-27).

## brain-tumour-t1

Tumour type from one T1 MRI slice: glioma, meningioma, pituitary, or none of these. DenseNet121 (torchvision ImageNet weights,
BSD-3-Clause) trained on BRISC 2025 (CC BY 4.0, https://zenodo.org/records/17524350) on Kaggle: `training/tumour/train.py`.

- Input `[1, 1, 224, 224]`: grey, padded to a square, `(v/255 - 0.449) / 0.226`. Output `[1, 788]`: 4 logits, then a 14x14 map per class.
- 28,239,173 bytes, sha256 `f4ba5498b6e4408c7fff640b33c2e64159ddda0430ae36f77d2bfcc28eab2c2a`.
- Test (1,000 slices): accuracy 0.956, macro F1 0.955; recall glioma .94, meningioma .91, pituitary .99, none 1.0; 16 tumours called none.
- Map peak on the radiologists' mask: 80% / 98% / 90% (glioma, meningioma, pituitary). The page outlines the map at 0.7 of its peak
  (bicubic): mean Dice 0.51 / 0.69 / 0.50. It shows where the model looked; it is not a segmentation.

Limits: the test set had been seen (v1) when this design was chosen, and the cut was compared on it. No patient ids, so slices of one
patient may be on both sides. Some slices are not T1 (T2, FLAIR, CT); the no-tumour images are of unclear origin. Not tried on
hospital images or skull-stripped scans. Any picture gets an answer. For research only, not for diagnosis.

## bone-fracture

Signs of a fracture on a film of the hand, leg, hip or shoulder. DenseNet121 (torchvision ImageNet weights, BSD-3-Clause; ImageNet's
own terms allow non-commercial research and education) trained on FracAtlas (Abedeen et al., CC BY 4.0,
https://doi.org/10.6084/m9.figshare.22363012, `FracAtlas.zip` sha256 `b67ec2d290a022b3dcf47f78e9a37f7edcc80592c0571f439355bf00bd9f0e23`)
on Kaggle: `training/bone/train.py`. Threshold, FP16 export and test: `training/bone/evaluate.py`. Weights: Apache-2.0.

- Input `[1, 1, 224, 224]`: grey, padded to a square, scaled to 256 and then 224 (PIL bilinear), `(v/255 - 0.449) / 0.226`.
  Output `[1, 197]`: 1 logit, then a 14x14 map.
- 14,230,469 bytes, sha256 `7ebae612c85f2272e18a646d6dc4f16835cf9cadf4332c56593e1af74c92b414`.
- Split by near-duplicate group (thumbnail correlation of 0.97 or more), 70/15/15: train 2,857 (506 fractured), validation 619 (103),
  test 607 (110). Epoch and threshold (0.0759, nine fractures in ten) come from validation.
- Test, scored once: AUROC 0.907 (95% interval 0.869 to 0.941); sensitivity 94/110 = 0.85 (0.78 to 0.91); specificity 367/497 = 0.74
  (0.70 to 0.78).
- Map peak inside the radiologists' box on 57 of 110 fractured test films; the outline drawn on the page (0.7 of the peak, bicubic)
  touches a box on 100 of 110. It shows where the model looked, not the fracture.

Limits: no patient ids, so films of one patient may be on both sides. Not for the spine, skull or ribs. Not tried on films from
Vietnam or from another source. For research only, not for diagnosis.

## film-kind

Chest film, bone film, or neither: asked before the chest and the bone model, so that a wrong picture gets no score. MobileNetV2
(torchvision ImageNet weights, BSD-3-Clause), first 7 blocks frozen, trained here on the processor: `training/gate/`. Weights: Apache-2.0.

- Input as for `bone-fracture`, for either section. Output `[1, 3]`: chest, bone, other; the highest must be the section's own.
- 4,470,234 bytes, sha256 `684e150f2f1b35ecb2e5e7a45e726179b40cd37637a690a53e37e4a6e1d058a9`.
- Pictures: NIH ChestX-ray14, one film per patient (https://nihcc.app.box.com/v/ChestXray-NIHCC, "unrestricted" by its FAQ, by courtesy of
  the NIH Clinical Center; Wang et al., CVPR 2017), FracAtlas (CC BY 4.0, the fracture model's split), Open Images V7 validation
  images listed as CC BY 2.0 and BRISC 2025 slices (CC BY 4.0) as "other". All grey: colour is refused before.
- Every training picture is cut to a random shape and padded again, because NIH's films are square and FracAtlas's tall.
- Test, once: chest 270/270, bone 607/607, Open Images 449/450 and brain slices 90/90 recognised. Chest films cut tall: 270/270.

Limits: chest films from one hospital and bone films from one data set. Side views, films of other parts (abdomen, spine, skull), CT slices
and phone photos of films were not tested. No patient ids in BRISC and FracAtlas.
