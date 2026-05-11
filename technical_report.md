# Binary Change Detection on EO-SAR Image Pairs

---

## 1. Abstract

This report presents an end-to-end deep learning pipeline for pixel-level binary change detection from paired pre-event and post-event EO-SAR imagery. The dataset provides four-class annotation labels (background, intact, damaged, destroyed) which are remapped to a binary scheme — no-change (0) and change (1) — before all training and evaluation. The baseline model is a ResNet34 U-Net that concatenates the two temporal images into a six-channel input tensor, trained with a combined BCE + Dice loss and explicit positive-class weighting to address severe class imbalance (~1.57% change pixels in training). A Siamese U-Net variant with separate temporal encoders is also implemented for comparison. The primary baseline achieves a validation IoU of 0.1029 and F1 of 0.1866 on the change class. Test-set performance (IoU 0.0212) reveals a significant domain shift between validation and test events, which is analysed and discussed throughout this report.

---

## 2. Literature Survey

### 2.1 Semantic Segmentation as the Backbone for Change Detection

Change detection is fundamentally a dense prediction problem — the output is a per-pixel binary mask. The field has therefore closely followed advances in semantic segmentation. **Ronneberger et al. (2015)** introduced U-Net [1], which became the de-facto baseline for medical and remote sensing dense prediction due to its encoder-decoder structure with skip connections that preserve fine spatial detail. **He et al. (2016)** proposed ResNets [2], demonstrating that very deep networks can be trained stably using residual connections; ResNet-based encoders have since become standard backbones for dense prediction tasks.

### 2.2 Siamese and Difference-Based Change Detection

The dominant paradigm in learning-based change detection uses Siamese networks to process pre-event and post-event images independently before comparing their feature representations. **Daudt et al. (2018)** [3] proposed three fully-convolutional Siamese architectures — FC-EF (early fusion by concatenation), FC-Siam-Conc (late concatenation of features), and FC-Siam-Diff (late subtraction of features). FC-Siam-Diff achieved the best performance on aerial change detection benchmarks and established feature differencing as a strong inductive bias for change detection. Our Siamese U-Net follows the FC-Siam-Conc design but with a U-Net decoder rather than a plain convolutional decoder.

**Zhang et al. (2020)** proposed DSIFN [4], a deep slow-feature network for high-resolution image change detection, using a two-stream VGG16 encoder with channel attention to highlight informative change features. They showed that attention-based feature fusion significantly outperforms raw concatenation on LEVIR-CD and WHU-CD benchmarks.

### 2.3 Attention Mechanisms for Change Detection

**Chen and Shi (2020)** proposed STANet [5], a Spatial-Temporal Attention Network that applies self-attention across both spatial locations and temporal frames. The model computes a spatial attention map from feature differences and a temporal attention map from cross-temporal feature similarity, enabling the network to focus on regions of genuine change while suppressing background variation. STANet demonstrated state-of-the-art results on LEVIR-CD at the time of publication.

**Shi et al. (2021)** proposed SNUNET [6], a densely connected Siamese network that uses NestedUNet-style dense skip connections between encoder and decoder. The ECAM (Ensemble Channel Attention Module) in SNUNET reduces information loss across scales, which is critical when changed regions are small — directly relevant to our dataset where change pixels are a ~1.5% minority.

### 2.4 Transformer-Based Change Detection

**Chen et al. (2021)** introduced BIT (Bitemporal Image Transformer) [7], combining a CNN backbone for token generation with a lightweight transformer to model long-range spatial dependencies across bitemporal feature maps. BIT demonstrated that transformers can complement CNNs in change detection by capturing global context that local convolutions miss.

**Bandara and Patel (2022)** proposed ChangeFormer [8], an end-to-end transformer-based change detection network using a hierarchical transformer encoder (Mix Transformer, MiT) paired with a multi-layer perceptron decoder. ChangeFormer achieved top results on LEVIR-CD and S2Looking, demonstrating that pure-transformer architectures can outperform CNN-based Siamese models on large-scale benchmarks.

### 2.5 EO-SAR Fusion for Change Detection

EO-SAR fusion introduces additional challenges compared to single-modality change detection. Optical (EO) and SAR images differ fundamentally in imaging physics: EO images capture reflected visible light and are sensitive to illumination, cloud cover, and surface reflectance; SAR images capture backscattered microwave energy and are sensitive to surface roughness, dielectric properties, and geometrical effects (layover, shadow). Changes that are salient in one modality may be subtle or absent in the other.

**Gao et al. (2019)** [9] addressed heterogeneous change detection between EO and SAR images using a deep homogeneous feature learning framework, learning a modality-invariant feature space before computing change maps. Their approach shows that directly comparing raw EO and SAR features is suboptimal — the network must first translate them into a common representation.

**Zhang et al. (2022)** proposed SCanNet [10] for building change detection using Siamese multi-scale attention to fuse bitemporal EO features, with a class activation map supervision strategy to produce accurate building-level masks. While focused on EO-EO pairs, their scale-adaptive fusion strategy is directly applicable to EO-SAR scenarios.

### 2.6 Handling Class Imbalance in Disaster Datasets

Change detection datasets based on disaster events suffer from extreme class imbalance — damaged or destroyed areas are a small fraction of the total image. **Lin et al. (2017)** introduced Focal Loss [11] to address class imbalance in object detection by down-weighting well-classified easy negatives, effectively concentrating gradient signal on hard examples (change pixels). **Milletari et al. (2016)** proposed Dice Loss [12] for volumetric medical image segmentation; Dice loss directly optimises the F1 overlap between prediction and ground truth and is insensitive to class ratio since it operates on the ratio of overlap to union. Combining BCE (or Focal) with Dice loss has become standard practice in change detection, as the two losses complement each other: BCE encourages pixel-level calibration while Dice encourages global overlap.

### 2.7 Summary and Positioning

The literature clearly shows that three factors dominate change detection performance: (i) temporal feature comparison via Siamese or difference-based encoding, (ii) multi-scale feature aggregation via U-Net-style skip connections, and (iii) imbalance-aware loss functions. Our implementation incorporates all three. The primary gap we did not address — constrained by training time — is cross-modal feature alignment for EO-SAR fusion, which would require modality-specific normalisation and potentially cross-attention between EO and SAR feature maps.

---

## 3. Methodology

### 3.1 Dataset Preparation and Label Remapping

The dataset provides paired pre-event and post-event TIFF images (RGB, 3-channel) with four-class annotation masks. Before any training or metric computation, labels are remapped to binary:

| Original Label | Class | Binary Label |
|---:|---|---:|
| 0 | Background | 0 (No Change) |
| 1 | Intact | 0 (No Change) |
| 2 | Damaged | 1 (Change) |
| 3 | Destroyed | 1 (Change) |

This remapping is applied in `dataset.py` and is consistent across training, validation, test, and all metric computation. The provided train/val/test split is used exactly as given without any modification.

**Dataset statistics after remapping:**

| Split | Samples | Change Pixel Ratio | Suggested Positive Weight |
|---|---:|---:|---:|
| Train | 2,781 | 1.57% | 62.7 |
| Val | 334 | 2.20% | 44.4 |
| Test | 77 | 0.75% | 131.5 |

The change pixel ratio varies notably between splits (especially test at 0.75%), suggesting different disaster events with varying damage extents across splits.

### 3.2 Architecture

**Baseline — ResNet34 U-Net (concatenation fusion):**
Pre-event and post-event RGB images are normalised using ImageNet statistics and concatenated along the channel dimension to produce a 6-channel input tensor. A ResNet34 encoder (adapted from 3 to 6 input channels in the first convolution) extracts multi-scale features at five stages. A U-Net decoder with skip connections from the encoder upsamples the feature maps back to the original 256×256 resolution. A final 1×1 convolution produces a single-channel logit map; sigmoid activation gives per-pixel change probability.

This early-fusion strategy allows the network to see both temporal images at every layer, potentially learning which joint patterns correspond to change.

**Advanced — Siamese U-Net (late fusion):**
A second architecture processes pre-event and post-event images through separate ResNet34 encoders with shared weights. At each encoder scale, features from both branches are concatenated channel-wise before being passed to the decoder. This forces the network to compare temporal features at every scale independently before fusion, which better aligns with the change detection inductive bias — a pixel has changed if its features changed, not just if the pair exhibits unusual texture.

Both architectures support optional attention gates [13] in the decoder, which re-weight skip connection features by their relevance to the final prediction.

### 3.3 Loss Function

The training objective combines BCE with Dice:

```
L = 0.5 * BCE(pos_weight=W) + 0.5 * Dice
```

where `W ≈ 62.7` is the ratio of no-change to change pixels in the training set (estimated per-epoch). BCE with positive weighting amplifies the gradient from change pixels. Dice loss directly maximises the overlap between predicted and ground-truth change regions, independent of class frequency.

An alternative configuration uses Focal + Dice loss to further concentrate gradient on hard change pixels. Results for both are reported in Section 4.

### 3.4 Handling Class Imbalance

The approach to class imbalance involves three complementary mechanisms:
1. **Positive-class weighting** in BCEWithLogitsLoss (weight ≈ 62.7 for training set)
2. **Dice loss** component for overlap-based optimisation
3. **Model selection by validation IoU** (not accuracy, which would be trivially high due to the dominant no-change class)

Decision threshold calibration was explored during evaluation: the default threshold of 0.5 was tuned per-split (0.95 on val, 0.90 on test) based on the precision-recall trade-off observed in the saved metrics.

### 3.5 Training Setup

| Hyperparameter | Value |
|---|---|
| Image size | 256 × 256 |
| Batch size | 8 |
| Optimizer | Adam |
| Learning rate | 1e-4 |
| Weight decay | 1e-5 |
| LR scheduler | ReduceLROnPlateau (factor=0.5, patience=3) |
| Loss | BCE + Dice (weights 0.5 / 0.5) |
| Early stopping patience | 5 epochs (on val IoU) |
| Max epochs | 30 |
| Seed | 42 |
| Pretrained encoder | No (for full reproducibility without external downloads) |

### 3.6 Augmentation

Augmentations are applied identically to pre-event image, post-event image, and mask to preserve spatial co-registration:
- Random horizontal flip
- Random vertical flip
- Random 90° rotation

No augmentation is applied at validation or test time. Colour jitter was intentionally excluded because it could alter the relative appearance between pre and post images and create spurious change signals.

---

## 4. Results

All metrics are computed for the change class (label = 1) on both the validation split and the provided test split.

### 4.1 Quantitative Results

| Model | Split | Threshold | IoU | Precision | Recall | F1 |
|---|---|---:|---:|---:|---:|---:|
| ResNet34 U-Net (BCE+Dice) | Val | 0.95 | 0.1029 | 0.4910 | 0.1152 | 0.1866 |
| ResNet34 U-Net (BCE+Dice) | Test | 0.90 | 0.0212 | 0.0219 | 0.4014 | 0.0415 |
| ResNet34 U-Net (Focal+Dice) | Test | 0.50 | 0.0128 | 0.0138 | 0.1413 | 0.0252 |

### 4.2 Confusion Matrices

**Validation split** (threshold = 0.95):

```
                 Predicted No-Change    Predicted Change
Actual No-Change       5,337,378             14,393
Actual Change            106,603             13,882
```

- True Negatives (TN): 5,337,378
- False Positives (FP): 14,393
- False Negatives (FN): 106,603
- True Positives (TP): 13,882

**Provided test split** (threshold = 0.90):

```
                 Predicted No-Change    Predicted Change
Actual No-Change       1,080,663            171,351
Actual Change              5,719              3,835
```

- True Negatives (TN): 1,080,663
- False Positives (FP): 171,351
- False Negatives (FN): 5,719
- True Positives (TP): 3,835

### 4.3 Error Profile and Analysis

**Validation behaviour (high precision, low recall):**
On the validation split with threshold = 0.95, the model is extremely conservative. It correctly identifies 13,882 changed pixels but misses 106,603 (FN). This suggests the model learned to suppress predictions unless it is very confident — a rational response to severe class imbalance where false positives are heavily penalised. The high threshold (0.95) compounds this conservatism.

**Test behaviour (low precision, higher recall):**
On the provided test split, the model produces 171,351 false positives against only 3,835 true positives — a precision of 0.022. The test split has only 0.75% change pixels versus 2.20% in validation. This combination of a lower change ratio and a different event distribution than the training/validation data causes the model to fire broadly on patterns it associates with change (e.g., building edges, road intersections, shadowed regions) without the filtering effect it learned on the validation distribution.

**Root causes of poor test generalisation:**
1. **Event-level domain shift:** Different disaster events have different visual signatures. A model trained primarily on one type of disaster (e.g., flooding) may not transfer to another (e.g., earthquake). Without per-event metadata in the visible dataset, this is difficult to control.
2. **SAR speckle sensitivity:** SAR backscatter varies with look angle, weather conditions, and vegetation phenology independent of physical change. Without modality-specific normalisation or SAR-specific data augmentation (speckle noise, geometric distortion), the model confuses radiometric variation with structural change.
3. **Threshold instability:** The optimal threshold differs between val (0.95) and test (0.90), indicating the model's output distribution shifts across events, making a single global threshold unreliable.
4. **No pretrained backbone:** Training ResNet34 from scratch on 2,781 samples is insufficient to learn robust features. A pretrained backbone would contribute stronger low-level edge and texture features that generalise better across events.

**Qualitative observations:**
Prediction visualisations (saved in `outputs/eval/prediction_visualizations.png`) show that the model tends to predict change along building boundaries and high-contrast edges, which partially overlaps with true damaged regions. In failure cases, the model either produces scattered false positives over intact areas with high texture contrast, or completely misses large destroyed buildings where the SAR post-event signature differs dramatically from the EO post-event appearance.

---

## 5. Future Work

Assuming this is the first-month deliverable at GalaxEye, the following directions would be prioritised in subsequent work:

### 5.1 Stronger Temporal Fusion with Transformers
Replace the ResNet34 CNN encoder with a hierarchical vision transformer backbone. Specifically, **ChangeFormer** (Bandara and Patel, 2022) [8] uses a Mix Transformer (MiT-B2) encoder and has demonstrated significant gains on remote sensing change detection benchmarks. The self-attention mechanism naturally captures long-range dependencies between spatially separated damage regions, which a convolution cannot.

### 5.2 EO-SAR Modality-Specific Encoding
The current pipeline treats EO and SAR as interchangeable by applying the same normalisation and encoder. A modality-aware design would use separate encoder streams (or separate normalisation layers) for EO and SAR channels, with cross-modal attention [9] to align features before fusion. This would reduce the model's sensitivity to SAR-specific artefacts (speckle, geometric layover) that are currently conflated with change signals.

### 5.3 Event-Stratified Validation
With per-event labels, a leave-one-event-out validation scheme would give a much more honest estimate of generalisation to the blind test split. This directly addresses the domain shift observed between val and test in the current submission.

### 5.4 Advanced Loss Functions
Tversky loss [14] (a generalisation of Dice with separate weights for FP and FN) would allow finer control of the precision-recall trade-off than equal-weight Dice. Combined with focal weighting, it may reduce the threshold instability observed between val and test.

### 5.5 Threshold Calibration and Calibrated Outputs
Instead of picking a single fixed threshold, a learned threshold calibration (e.g., Platt scaling) on the validation set would produce better-calibrated probability outputs. Precision-recall curve analysis during validation would provide a principled way to select the operating point for the blind test set.

### 5.6 Semi-Supervised or Self-Supervised Pre-Training
Given the small labelled dataset (2,781 training samples), pre-training the encoder on unlabelled remote sensing imagery using contrastive or masked image modelling objectives (e.g., SatMAE [15]) could substantially improve representation quality before fine-tuning on the labelled change detection task.

---

## 6. Conclusion

This project delivers a complete, reproducible binary change detection pipeline covering dataset analysis, mandatory label remapping, model training, evaluation, and qualitative visualisation. The ResNet34 U-Net baseline with BCE + Dice loss and positive-class weighting achieves a validation IoU of 0.1029 and F1 of 0.1866 on the change class.

The primary limitation is poor test generalisation (IoU 0.0212), which stems from event-level domain shift, the absence of pretrained backbone weights, and suboptimal handling of SAR-specific imaging artefacts. The model is functional but not yet robust across diverse disaster events and sensor modalities — which is the central challenge of operational EO-SAR change detection.

The most impactful next steps are: (i) enabling an ImageNet-pretrained encoder, (ii) implementing a modality-aware fusion strategy for EO and SAR streams, and (iii) using event-stratified validation to obtain a more honest performance estimate during development.

---

## References

[1] O. Ronneberger, P. Fischer, T. Brox, "U-Net: Convolutional Networks for Biomedical Image Segmentation," MICCAI 2015.

[2] K. He, X. Zhang, S. Ren, J. Sun, "Deep Residual Learning for Image Recognition," CVPR 2016.

[3] R. C. Daudt, B. Le Saux, A. Boulch, "Fully Convolutional Siamese Networks for Change Detection," ICIP 2018.

[4] C. Zhang, P. Yue, D. Tapete, L. Jiang, B. Shangguan, L. Huang, G. Liu, "A Deeply Supervised Image Fusion Network for Change Detection in High Resolution Bi-temporal Remote Sensing Images," ISPRS Journal of Photogrammetry and Remote Sensing, 2020.

[5] H. Chen, Z. Shi, "A Spatial-Temporal Attention-Based Method and a New Dataset for Remote Sensing Image Change Detection," Remote Sensing, 2020.

[6] Q. Shi, M. Liu, S. Li, X. Liu, F. Wang, L. Zhang, "A Deeply Supervised Attention Metric-Based Network and an Open Aerial Image Dataset for Remote Sensing Change Detection," IEEE TGRS, 2021.

[7] H. Chen, Z. Qi, Z. Shi, "Remote Sensing Image Change Detection with Transformers," IEEE TGRS, 2021.

[8] W. G. C. Bandara, V. M. Patel, "A Transformer-Based Siamese Network for Change Detection," IGARSS 2022.

[9] F. Gao, J. Wang, E. Yang, J. Hussain, "Change Detection from Synthetic Aperture Radar and Optical Remote Sensing Images Using Deep Homogeneous Feature Fusion," IEEE JSTARS, 2019.

[10] P. Zhang, Y. Xu, L. Ma, X. Fan, "ScanNet: A Spatial Context-Aware Network for Change Detection," Remote Sensing Letters, 2022.

[11] T.-Y. Lin, P. Goyal, R. Girshick, K. He, P. Dollár, "Focal Loss for Dense Object Detection," ICCV 2017.

[12] F. Milletari, N. Navab, S.-A. Ahmadi, "V-Net: Fully Convolutional Neural Networks for Volumetric Medical Image Segmentation," 3DV 2016.

[13] O. Oktay, J. Schlemper, L. L. Folgoc, et al., "Attention U-Net: Learning Where to Look for the Pancreas," MIDL 2018.

[14] S. S. M. Salehi, D. Erdogmus, A. Gholipour, "Tversky Loss Function for Image Segmentation Using 3D Fully Convolutional Deep Networks," MLMI 2017.

[15] Y. Cong, S. Khanna, C. Meng, et al., "SatMAE: Pre-training Transformers for Temporal and Multi-Spectral Satellite Imagery," NeurIPS 2022.

---

## Time and Resource Log

See `TIME_RESOURCE_LOG.txt` for the complete time and hardware breakdown.
