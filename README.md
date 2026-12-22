# Robust Road Scene Understanding for Driver Assistance

**COE 547 — Deep Learning Course Project**  
**Task:** Three-class pixel-wise drivable-area segmentation and synthetic adverse-weather robustness  
**Framework:** PyTorch / `segmentation_models_pytorch`  
**Dataset:** BDD100K (Berkeley DeepDrive 100K), drivable-area images and masks  
**Primary experiment environment:** Google Colab (Tesla T4 GPU for training; CPU also used for evaluation)


## 1. Project overview

The project predicts a three-class drivable-area mask for each driving image:

| Class ID | Class name | Meaning |
| --- | --- | --- |
| 0 | Background | Pixels outside annotated drivable areas |
| 1 | Direct Road | Directly drivable region associated with the current driving path |
| 2 | Alternative Road | Other drivable region, e.g., accessible by changing lanes |

This is **semantic segmentation**, not image-level classification: every output pixel receives a class label.

The project compares lightweight and stronger U-Net backbones, standard multiclass segmentation and hierarchical two-head segmentation, inference thresholds, model ensembles, and synthetic-weather fine-tuning. The original BDD100K dataset includes naturally varying weather, but the selected 8,000-image training subset was **not explicitly balanced or quantified by weather category**; controlled fog/rain augmentation was therefore evaluated separately. The central research question is whether fog/rain augmentation improves robustness while preserving performance on unmodified images.

### Main evaluation focus

Because **all three classes are predictions of interest**, the main reported metric in this README is **three-class mean Dice (macro-averaged class F1)**. We also report **three-class mean Intersection over Union (mIoU)**, which gives equal weight to Background, Direct Road, and Alternative Road. Overall pixel accuracy and precision/recall provide additional context. **Road-only mIoU is retained as a supplementary foreground diagnostic**, not the headline score. A high overall pixel accuracy can be influenced strongly by the prevalence of Background, so it should never be reported in isolation.

**Model-selection criteria:** Earlier training and threshold experiments selected checkpoints using **road-only mIoU**. V10 checkpoint selection used average synthetic-weather road-only mIoU subject to a clean-performance guardrail. The three-class metrics are the primary reported outcomes, while the original selection criteria are documented separately for methodological transparency.

## 2. Dataset and split

**Dataset:** [BDD100K: A Diverse Driving Dataset for Heterogeneous Multitask Learning](https://arxiv.org/abs/1805.04687) (Yu et al., CVPR 2020). The dataset supplies driving images and drivable-area annotations and includes varied times of day and environments. Project data were accessed in part through the `dronefreak/BDD100K-Drivable-Area-Segmentation` Hugging Face mirror; credit belongs to the BDD100K dataset authors.

**Working project splits used in the documented primary experiments:**

| Partition | Image–mask pairs | Purpose |
| --- | ---: | --- |
| Training | 8,000 | Model training and weather fine-tuning |
| Original validation | 50 | Early comparisons |
| Additional validation | 600 | Expanded analysis and checkpoint/threshold selection |
| **Total validation** | **650** | Hyperparameter and model comparison |
| **Project-reserved test** | **400** | Final evaluation, separate from the working validation images |

The **400-image project-reserved test set is not the official BDD100K benchmark test split**. It was selected through the project's manifest, `data/splits/expanded_validation_split_seed2028.json`. Split checks established non-overlapping image filenames, but did not establish full independence at the recording or scene level. The 400-image set was also used in the earlier V2/V7/ensemble evaluation.

The documented V8–V10 training runs use the 8,000-image training partition. Separate archived images were retained for possible future dataset expansion but were not included in those reported training runs.

**Data processing used by the shared evaluation code:** RGB loading, resizing to **384 × 224** pixels, nearest-neighbor resizing of masks, scaling RGB intensities to `[0,1]`, and ImageNet mean/std normalization. Mask IDs are kept as discrete integer labels (`0`, `1`, `2`). Training-specific augmentations, loss formulations, and optimizer settings are recorded in the associated notebook cells.

**Access and licensing:** Images and annotations originate from [BDD100K](https://bdd-data.berkeley.edu/) and are subject to the [BDD100K dataset license](https://github.com/bdd100k/bdd100k/blob/master/doc/source/license.rst). Dataset redistribution must follow the applicable licensing terms.

## 3. Model history

| Model / experiment | Main approach | Purpose / result |
| --- | --- | --- |
| Initial baseline | MobileNetV2 encoder + U-Net | Lightweight initial drivable-area segmentation baseline; a separate binary-road experiment was also conducted |
| V1 | ResNet34 U-Net, direct multiclass output | Road-focused fine-tuning with an additional Dice term |
| V2 | ResNet34 U-Net, direct three-class output | Class weighting to emphasize Alternative Road; conventional reference model |
| V3 | ResNet34 U-Net, direct three-class output | Artificial shadow/dark-image augmentation and focal/Dice loss; did not improve broadly over V2 |
| V4 | ResNet34 U-Net, direct three-class output | Longer, lower-learning-rate fine-tuning; did not improve broadly over V2 |
| V5 | Hierarchical ResNet34 U-Net | Two heads: road/background and Direct/Alternative road-type prediction |
| V6 | Hierarchical ResNet34 U-Net | Joint three-class likelihood with auxiliary hierarchical losses; did not surpass V5 on the comparable early validation set |
| V7 | Hierarchical ResNet34 U-Net | Emphasized the hardest road-type pixels; principal clean-scene hierarchical reference |
| V8 | Hierarchical ResNet34 U-Net (initialized from V5) | Targeted sampling of difficult images; did not beat the V5 starting benchmark |
| V9 | Hierarchical EfficientNet-B3 U-Net | Tested an alternative encoder; below V7 on expanded validation |
| V2 + V7 | Probability ensemble | Equal weights `0.5/0.5`, road threshold `0.55`, type threshold `0.70` |
| V10 | Hierarchical ResNet34 U-Net (fine-tuned from V7) | Synthetic fog/rain during training; selected checkpoint was epoch 20 |
| V7 + V10 | Fixed, exploratory probability blend | Evaluated on the final 400-image test set using weights `0.25/0.75`; did not improve weather-average Dice over V10 alone |

For the hierarchical models, one head predicts road probability and the second predicts road type. The final class is assembled using road and type decisions. The notebook contains the training configurations, including optimization settings, augmentation procedures, and checkpoint loading routines.

## 4. Experimental results

**Primary reporting metric: three-class mean Dice (macro F1)**, supported by **three-class mIoU**. Both average Background, Direct Road, and Alternative Road equally. **Overall pixel accuracy** and binary-road Precision/Recall/F1 are supporting measures. The earlier road-only mIoU is shown only as a supplementary metric, both for transparency and to explain the historical checkpoint-selection decisions. All tabulated values correspond to recorded model evaluations, with validation and test sets identified separately.

### 4.1 Three-class segmentation on clean validation images (650)

| Metric | V7 | V10, epoch 20 |
| --- | ---: | ---: |
| **Three-class mean Dice (primary)** | **89.22%** | **88.66%** |
| **Three-class mIoU (secondary)** | **81.37%** | **80.57%** |
| Overall pixel accuracy | 96.31% | 96.17% |
| Binary-road Precision | 90.94% | 90.74% |
| Binary-road Recall | 93.00% | 92.82% |
| Binary-road F1 | 91.96% | 91.77% |
| Road-only mIoU *(supplementary diagnostic)* | 73.70% | 72.54% |

**Interpretation:** V7 is marginally better than V10 on all these clean-image metrics, while V10 was selected for its much stronger behavior under synthetic weather. The **96% overall accuracy is not a 96% class-balanced segmentation score**, because the Background occupies many pixels. The three-class macro metrics are therefore better suited to the project objective.

### 4.2 Three-class segmentation under synthetic weather (650 validation images)

**Primary metric — three-class mean Dice (macro F1)**

| Condition | V7 | V10, epoch 20 | V10 − V7 (points) |
| --- | ---: | ---: | ---: |
| Original | 89.22% | 88.66% | −0.56 |
| Mild fog | 76.46% | **86.61%** | +10.15 |
| Dense fog | 45.16% | **80.59%** | +35.43 |
| Light rain | 76.66% | **86.87%** | +10.21 |
| Heavy rain | 56.02% | **82.30%** | +26.28 |
| **Average of four synthetic-weather conditions** | **63.58%** | **84.09%** | **+20.52** |

**Secondary metric — three-class mIoU**

| Condition | V7 | V10, epoch 20 | V10 − V7 (points) |
| --- | ---: | ---: | ---: |
| Original | 81.37% | 80.57% | −0.80 |
| Mild fog | 65.22% | **77.59%** | +12.37 |
| Dense fog | 37.62% | **69.66%** | +32.04 |
| Light rain | 65.51% | **78.00%** | +12.49 |
| Heavy rain | 46.05% | **71.85%** | +25.80 |
| **Average of four synthetic-weather conditions** | **53.60%** | **74.28%** | **+20.68** |

**Supporting metric — binary-road F1 (Direct and Alternative merged as Road)**

| Condition | V7 | V10, epoch 20 |
| --- | ---: | ---: |
| Original | 91.96% | 91.77% |
| Mild fog | 83.82% | **90.25%** |
| Dense fog | 43.84% | **85.68%** |
| Light rain | 84.18% | **90.91%** |
| Heavy rain | 60.88% | **87.42%** |

**Interpretation:** Fine-tuning improves the class-balanced Dice score substantially in the adverse-weather transformations while reducing the original-condition score by only **0.56 percentage points**. Dense fog and heavy rain show the strongest gains. These are **synthetic-weather** results, not tests on an independent real-fog/rain dataset. Three-class mean Dice and three-class mIoU measure the quality of **all three** predicted classes; binary-road F1 measures a **different**, easier problem where the two road classes are combined.

### 4.3 Completed final comparison on 400 project-reserved images

The notebook **completed** the same-set evaluation of five configurations. The table reports **three-class mean Dice and mIoU** on unmodified images plus the average Dice across **four synthetic-weather conditions** (mild fog, dense fog, light rain, heavy rain). Numbers are rounded from `results/test400_five_models_weather_complete.json`.

| Model | **Clean three-class Dice** | **Clean three-class mIoU** | **Synthetic-weather average Dice** |
| --- | ---: | ---: | ---: |
| V2 | 89.02% | 81.07% | 64.71% |
| V7 | 88.95% | 80.98% | 64.13% |
| **V2 + V7 ensemble** | **89.03%** | **81.10%** | 64.04% |
| **V10, epoch 20** | 88.76% | 80.70% | **84.18%** |
| V7 + V10 ensemble | 88.81% | 80.79% | 83.95% |

**Interpretation:** The V2 + V7 ensemble was best on unmodified images, although its advantage over V2 was marginal. V10 achieved the highest average three-class Dice across the four synthetic-weather conditions: **84.18%**, compared with **64.13%** for V7 (**+20.05 percentage points**). The V7 + V10 exploratory blend did not outperform V10 on that weather average. The project-reserved test partition is not an official or completely untouched BDD100K benchmark.

### 4.4 Supplementary metric and historical selection procedure

The historical clean-scene model and threshold search used **road-only mIoU**. Weather-robust V10 checkpoint selection likewise used **average synthetic-weather road-only mIoU**, requiring clean road-only mIoU to stay above a predefined threshold. For that historical criterion, the recorded V10 epoch-20 score was **63.75% average across four adverse-weather conditions**, versus **35.19%** for the V7 baseline. These numbers remain relevant for reproducibility but are **not the main three-class outcomes** reported above.

Reported scores identify their evaluation split (**650 validation images** or **400 project-reserved test images**) and condition (**original** or **synthetically altered**). Results using different class groupings are displayed as distinct metrics.

## 5. Project files and Google Colab

**Google Colab notebook:**

`Copy of Driver_Assistance_DeepLearning_Project.ipynb`

Notebook URL (permissions must be verified by the submitter):

`https://colab.research.google.com/drive/17e3hEUFAwyzWdji45FHrFOEPV_zLsXDn`

**Important access note:** This is a **Colab notebook link**, not a share link for the entire underlying Google Drive project folder. The notebook code assumes the checkpoints, split manifest, and source archives are present under a Drive folder belonging to the account running Colab. A reviewer who can open the notebook might still be unable to load those private files. Before submission, grant the instructor access to the required Drive assets **or** package the necessary checkpoint and manifest files with the submission, and explain where to place them. The URL and access permissions cannot be verified solely from the notebook or this README.

**Google Drive project root** (the existing notebook code assumes this location):

```text
/content/drive/MyDrive/Colab Notebooks/
  Deep Learning Project: Robust Road Scene Understanding for Driver Assistance/
```

Project-relative locations referenced by the evaluation code:

```text
project/
├── data/
│   ├── splits/
│   │   └── expanded_validation_split_seed2028.json
│   └── training_extra_4000_archives/
│       └── shard_005.tar              # Source for restoring reserved images
├── models/
│   └── checkpoints/
│       ├── resnet34_finetune_v2_best.pth
│       ├── resnet34_hierarchical_v7_best.pth
│       ├── v10_weather_robust_selected_best.pth
│       └── ...                        # Earlier best/latest/recovery checkpoints
└── results/
    ├── figures/
    ├── tables/                      # Created by visualization/export cell
    └── ...                          # JSON metrics and training histories
```

The Colab scripts use this Drive folder structure. When running a copied notebook, update the project-root constant to the corresponding mounted Drive location.

## 6. Environment and installation

Use **Google Colab** with a Python 3 runtime. A CUDA-enabled T4 runtime is recommended for training and faster inference; saved-checkpoint evaluation can run on CPU (more slowly). The project was developed with PyTorch and `segmentation_models_pytorch`.

Core packages used in the evaluation/notebook cells:

```bash
pip install segmentation-models-pytorch==0.5.0 \
    torch torchvision timm opencv-python-headless \
    numpy pandas matplotlib tqdm huggingface_hub
```

The Colab environment may already include some dependencies. For exact reproducibility, export actual package versions from the working notebook rather than assuming the latest packages are identical:

```python
import sys, torch, cv2, numpy, pandas, matplotlib
import segmentation_models_pytorch as smp
print('Python:', sys.version)
print('Torch:', torch.__version__)
print('OpenCV:', cv2.__version__)
print('NumPy:', numpy.__version__)
print('Pandas:', pandas.__version__)
print('Matplotlib:', matplotlib.__version__)
print('SMP:', smp.__version__)
```

A Hugging Face authentication token is optional when all dataset archives and model checkpoints are already available in Drive.

## 7. Reproducing the saved-model evaluation

1. **Open the Colab notebook** linked above, sign into the Google account that holds the Drive files, and select `Runtime > Change runtime type` if a GPU is available. Saved checkpoints are sufficient for evaluation; training is not required.
2. **Mount Google Drive:** `from google.colab import drive; drive.mount('/content/drive')`.
3. **Verify paths** under the project root, especially the three selected `.pth` model checkpoints, the split manifest and the test-image archive or already restored images/masks.
4. **Install/import dependencies**, then execute the notebook setup and model-definition cells. After a Colab restart, Python variables must be recreated; saved checkpoints do **not** automatically restore notebook globals.
5. **Restore the test data** using the recorded manifest and archive procedure. Confirm 400 image–mask pairs and no filename overlap with the selected validation images. The dataset archive and split manifest define the evaluation samples.
6. **Rerun the completed fixed-weight five-configuration comparison cell** in the notebook for `V2`, `V7`, `V2 + V7`, `V10 epoch 20`, and exploratory `V7 + V10`. The final evaluation has already been completed once; rerunning it reproduces the recorded outputs using fixed checkpoints, preprocessing, synthetic-weather transformations, ensemble weights and thresholds.
7. **Inspect the saved result file** `results/test400_five_models_weather_complete.json`. The cell should also create:
   - `results/figures/test400_all_five_models_six_metrics.png`
   - `results/figures/test400_all_five_models_per_class_iou.png`
   Use its **three-class Dice** and **three-class mIoU** columns as the primary report comparison; retain the other recorded metrics in the full outputs.
8. **Run the results-only plotting/export cell** after the evaluation JSON is generated. It produces CSV tables, presentation-ready metric plots and selected normalized confusion matrices in `results/tables/` and `results/figures/`. This postprocessing cell does not need a GPU.
9. **Inspect the resulting masks and metrics**, including successful cases, failure cases, and per-class confusion matrices.

### Interruptions and recovery

The five-configuration test evaluation writes an intermediate progress file:

`results/test400_five_models_weather_partial.json`

If Colab disconnects, reconnect Drive and rerun the same cell with unchanged settings to resume. Use the same data split, checkpoints, ensemble settings and augmentation parameters when resuming. The partial file is removed after successful completion; the resulting full JSON contains the computed metrics and confusion matrices.

For **training** recovery, use the training notebook's own latest/recovery checkpoint protocol rather than a final best checkpoint. Recreating the model with only final weights is not equivalent to resuming optimizer state or the correct batch position.

## 8. Synthetic-weather protocol and limitations

The project investigates **synthetic fog/rain robustness**. In supplied evaluation code:

- **Mild/dense fog:** Gaussian blur plus a light-gray haze blend, at two severities.
- **Light/heavy rain:** Reproducibly seeded streak overlays and image darkening, at two severities.
- Segmentation **masks are unchanged** under synthetic weather transformations.

This is a controlled input-degradation experiment, **not validation on a separate dataset of actual foggy/rainy road captures**. Results under synthetic transformations must be labeled accordingly. For fair comparisons, run all models on identical transformed versions of each image, ideally within the same evaluation cell.

## 9. Metric definitions

| Metric | Meaning |
| --- | --- |
| IoU per class | `TP / (TP + FP + FN)` for that class |
| **Three-class mean Dice (primary)** | Macro average of Dice/F1 across Background, Direct Road, and Alternative Road |
| **Three-class mIoU (secondary)** | Macro average of IoU across Background, Direct Road, and Alternative Road |
| Road-only mIoU (supplementary) | Mean IoU of Direct and Alternative Road, excluding Background; historical checkpoint-selection criterion |
| **Binary-road Precision/Recall/F1** | Merge Direct and Alternative into one Road class before computing |
| Overall pixel accuracy | Fraction of all pixels classified correctly (includes Background) |

**Interpretation:** Three-class Dice and mIoU give equal weight to all three classes, and per-class scores and confusion matrices reveal errors that class averages can obscure. Overall pixel accuracy is influenced by frequent classes, while binary-road F1 merges Direct Road and Alternative Road and therefore does not measure their separation. Checkpoints were selected using the validation criteria described in Section 4.4.

## 10. Related research projects and dataset attribution

The following studies investigate **drivable-area segmentation, autonomous-driving scene understanding, or robustness to adverse conditions**. They are related empirical projects, rather than general introductions to the neural-network backbones used in this implementation. Published research and preprints are identified by their linked sources.

1. **TwinLiteNet+: A Stronger Model for Real-time Drivable Area and Lane Segmentation** (2024). Evaluates an efficient multi-task driving-scene segmentation system on BDD100K, including directly and alternatively drivable areas. [Paper](https://arxiv.org/abs/2403.16958).
2. **WeatherProof: Leveraging Language Guidance for Semantic Segmentation in Adverse Weather** (2024). Investigates weather-induced segmentation degradation and a method for robust segmentation across adverse conditions. [Paper](https://arxiv.org/abs/2403.14874).
3. **IDD-AW: A Benchmark for Safe and Robust Segmentation of Drive Scenes in Unstructured Traffic and Adverse Weather** (WACV 2024). Presents and benchmarks annotated driving scenes captured in rain, fog, low light and snow. [Paper](https://openaccess.thecvf.com/content/WACV2024/html/Shaik_IDD-AW_A_Benchmark_for_Safe_and_Robust_Segmentation_of_Drive_WACV_2024_paper.html).
4. **A-BDD: Leveraging Data Augmentations for Safe Autonomous Driving in Adverse Weather and Lighting** (2024, preprint). Uses synthetically weather-augmented BDD100K imagery to study perception under distribution shift. [Paper](https://arxiv.org/abs/2408.06071).
5. **Enhancing Autonomous Vehicle Perception in Adverse Weather through Image Augmentation during Semantic Segmentation Training** (2024, preprint). Tests fog/rain/brightness augmentation while training road-scene semantic segmentation models. [Paper](https://arxiv.org/abs/2408.07239).
6. **Fog-free Training for Foggy Scene Understanding** (2025). Investigates semantic scene understanding in fog when training data do not include real foggy images. [Article](https://www.sciencedirect.com/science/article/abs/pii/S0167865525000121).
7. **Exploring Weather-aware Aggregation and Adaptation for Semantic Segmentation under Adverse Conditions** (ICCV 2025). Studies segmentation with weather-aware feature aggregation and cross-condition adaptation. [Paper](https://openaccess.thecvf.com/content/ICCV2025/html/Pan_Exploring_Weather-aware_Aggregation_and_Adaptation_for_Semantic_Segmentation_under_Adverse_ICCV_2025_paper.html).
8. **Multimodal RGB–LiDAR Fusion for Robust Drivable Area Segmentation and Mapping** (2025). Evaluates drivable-area recognition using camera and LiDAR signals; provides a multimodal alternative to RGB-only segmentation. [Article](https://www.mdpi.com/1424-8220/25/18/5841).
9. **SafeDrive: Improving Adverse-Weather Robustness in Autonomous Driving via Geometry-Aware Diffusion Augmentation** (CVPR Workshops 2026). Evaluates diffusion-based weather augmentation for driving-scene semantic segmentation. [Paper](https://openaccess.thecvf.com/content/CVPR2026W/WAD/html/Rubab_SafeDrive_Improving_Adverse-Weather_Robustness_in_Autonomous_Driving_via_Geometry-Aware_Diffusion_CVPRW_2026_paper.html).
10. **DAMSeg: Degradation-Aware Modulation Network for Robust Semantic Segmentation of Road Scenes under Adverse Conditions** (2026). Evaluates degradation-aware segmentation under changing weather and lighting, including BDD100K experiments. [Article](https://www.nature.com/articles/s41598-026-73262-8).
11. **A Reliability-Guided Unsupervised Domain Adaptation Framework for Robust Semantic Segmentation Under Adverse Driving Conditions** (2026). Studies reliability-guided adaptation across adverse-weather benchmarks. [Article](https://www.mdpi.com/2076-3417/16/6/3036).
12. **CaRS: A Causal Intervention Segmentation Framework and Benchmark Dataset for Autonomous Driving under Transitional Weather Conditions** (WACV 2026). Studies segmentation and robustness under transitions between driving-weather conditions. [Paper](https://openaccess.thecvf.com/content/WACV2026/papers/Madhavi_CaRS_A_Causal_Intervention_Segmentation_Framework_and_Benchmark_Dataset_for_WACV_2026_paper.pdf).

**Dataset attribution:** F. Yu *et al.*, “BDD100K: A Diverse Driving Dataset for Heterogeneous Multitask Learning,” CVPR 2020. [Dataset paper](https://arxiv.org/abs/1805.04687). Dataset images and annotations are subject to the [BDD100K license](https://github.com/bdd100k/bdd100k/blob/master/doc/source/license.rst).

**Implementation:** PyTorch, `segmentation_models_pytorch`, OpenCV, NumPy, Pandas, Matplotlib, Hugging Face Hub and Google Colab were used for model development, dataset handling, evaluation and visualization.

The project is an academic research prototype for drivable-area segmentation, not a safety-certified autonomous-driving system. It does not perform complete obstacle avoidance, traffic-rule interpretation or trajectory planning.
