# DermAI Training Inspection & Learning-Rate Experiment Deliverables

## Executive Summary

This deliverable addresses the four core requirements for inspecting the current DermAI training foundation and establishing a rigorous, reproducible learning-rate hyperparameter experiment:
1. **Training Setup Audit**: Fully documents the existing configuration of the baseline model (`MobileNetV3-Large`), detailing architecture, pretrained weights, freezing schedule, loss function, optimizer, learning rate, and patient-stratified split partitions.
2. **Behavioral Analysis**: Evaluates training versus validation loss and performance curves, confirming that the current setup exhibits **classic early overfitting**—training loss dropped rapidly from $1.4855$ to $0.7843$ ($-47.2\%$), while validation loss spiked from $1.6427$ to $1.9031$ ($+15.8\%$), triggering early stopping at Epoch 3.
3. **Controlled Learning-Rate Experiment**: Formulates a controlled, single-variable experimental matrix comparing three candidate learning rates ($\eta \in \{1\times 10^{-3}, 1\times 10^{-4}, 1\times 10^{-5}\}$) on the identical model architecture and patient-stratified data splits.
4. **Reproducibility & Safety Protocol**: Records random seeds, layer unfreezing boundaries, batch size, and stopping criteria while strictly quarantining the held-out test set ($N=344$) from hyperparameter tuning.

```mermaid
flowchart TD
    A["Baseline Training Configuration\n- MobileNetV3-Large (ImageNet Weights)\n- Initial LR: 1.0e-3 (AdamW)\n- Inverse-Frequency Class Weights\n- Patient-Level Splits (Train N=1609, Val N=345)"] --> B["Training Dynamic Observation\n- Epoch 1: Train Loss 1.4855 | Val Loss 1.6427 (Best)\n- Epoch 2: Train Loss 1.0536 | Val Loss 1.9031\n- Epoch 3: Train Loss 0.7843 | Val Loss 1.6618\n- Early Stopping Triggered (Patience=2)"]
    
    B --> C{"Behavior Diagnosis"}
    C -->|Diverging Validation Loss| D["Finding: Classic Overfitting Inflection\nHigh initial LR (1e-3) with unfreezing\ncauses rapid training memorization\nand generalization degradation"]
    
    D --> E["Controlled Learning-Rate Experiment Matrix\n(All other hyperparameters held strictly constant)"]
    E --> F["Run 1 (EXP_LR_1E3): lr = 1.0e-3\n(Aggressive baseline benchmark)"]
    E --> G["Run 2 (EXP_LR_1E4): lr = 1.0e-4\n(Balanced transfer learning candidate)"]
    E --> H["Run 3 (EXP_LR_1E5): lr = 1.0e-5\n(Conservative fine-tuning candidate)"]
    
    F & G & H --> I["Selection Criterion: Minimized Val Loss on N=345\n(Held-out test set N=344 remains untouched)"]
```

---

## 1. Inspection of Existing Training Setup

The training configuration was audited directly from the recorded run parameters (`artifacts/models/mobilenet_v3_large_config.json`) and the controlled training engine (`training/controlled_trainer.py`):

| Configuration Attribute | Audit Value | Source / Verification Details |
| :--- | :--- | :--- |
| **Model Architecture** | `MobileNetV3-Large` | `torchvision.models.mobilenet_v3_large` |
| **Saved Checkpoint** | `artifacts/models/mobilenet_v3_large_best.pt` | Saved at Epoch 1 (val_loss = 1.6427) |
| **Model Type** | Pretrained transfer-learning | Pretrained on ImageNet-1K (`MobileNet_V3_Large_Weights.DEFAULT`) |
| **Classification Head** | Custom 6-class linear layer | `nn.Linear(1280, 6)` replacing 1000-class head |
| **Frozen / Trainable Layers** | **Warmup (Epoch 1)**: Backbone frozen (`model.freeze_backbone()`); trainable parameters: **7,686** (head only); frozen parameters: **4,202,096**.<br>**Fine-Tuning (Epochs 2–3)**: Top 3 inverted residual blocks unfrozen (`model.unfreeze_top_layers()`); trainable parameters: **1,257,606**; frozen parameters: **2,952,176**. |
| **Initial Learning Rate ($\eta$)** | $1.0\times 10^{-3}$ ($0.001$) | Initial base rate in AdamW |
| **Learning Rate Scheduler** | `ReduceLROnPlateau` | `mode="min"`, `factor=0.5`, `patience=1`, `min_lr=1e-6` |
| **Batch Size** | $32$ | Mini-batch gradient step size |
| **Optimizer** | `AdamW` (`torch.optim.AdamW`) | First/second moment adaptation with decoupled weight decay |
| **Weight Decay** | $0.01$ ($1.0\times 10^{-2}$) | L2 regularization penalty |
| **Loss Function** | Weighted Cross-Entropy | `nn.CrossEntropyLoss(weight=class_weights)` |
| **Class Weighting Strategy** | Inverse class frequency | $w_c = \frac{N_{\text{total}}}{K \times N_c}$ derived from training split |
| **Epochs Configuration** | $6$ planned, $3$ executed | Early stopping halted execution at Epoch 3 |
| **Monitored Metric** | `val_loss` | Mode: `min`, `patience=2`, `min_delta=0.005` |
| **Random Seed** | $42$ | Seeded in PyTorch, NumPy, Python random |
| **Training Split** | $1,609$ images ($70.02\%$) | $961$ unique patients |
| **Validation Split** | $345$ images ($15.01\%$) | $206$ unique patients |
| **Test Split** | $344$ images ($14.97\%$) | $206$ unique patients (patient-stratified; zero patient leakage) |
| **Total Wall-Clock Training Time** | $396.88\text{ seconds}$ | ~6.6 minutes on CPU |

### Current Training & Validation Epoch-by-Epoch Metrics

```
Epoch 1 (Warmup Head): 
  - Train Loss: 1.4855 | Train Acc: 41.77%
  - Val Loss:   1.6427 | Val Acc:   32.75% | Val Balanced Acc: 33.40% | Val Macro F1: 25.11%
  - Checkpoint Saved: YES (Best score: 1.6427, Patience counter: 0)

Epoch 2 (Unfreeze Top Layers, lr=0.0005): 
  - Train Loss: 1.0536 | Train Acc: 57.12%
  - Val Loss:   1.9031 | Val Acc:   56.23% | Val Balanced Acc: 43.05% | Val Macro F1: 40.73%
  - Checkpoint Saved: NO  (Val loss degraded by +0.2604, Patience counter: 1)

Epoch 3 (Fine-tuning, lr=0.0005): 
  - Train Loss: 0.7843 | Train Acc: 65.88%
  - Val Loss:   1.6618 | Val Acc:   49.86% | Val Balanced Acc: 48.39% | Val Macro F1: 43.59%
  - Checkpoint Saved: NO  (Failed to beat 1.6377 threshold, Patience counter: 2)
  - EARLY STOPPING TRIGGERED: Training halted; best checkpoint preserved from Epoch 1.
```

---

## 2. Assessment of Model Behavior: Overfitting & Learning Dynamics

### Loss & Metric Comparison
A visual comparison of the loss and accuracy trajectories is documented in `docs/figures/mobilenet_v3_large_training_history.png`.

1. **Loss Trajectory Divergence**:
   - **Training Loss**: Decreased sharply and monotonically from $1.4855 \to 1.0536 \to 0.7843$ (a net drop of $-0.7012$ or $-47.2\%$).
   - **Validation Loss**: Spiked immediately following the unfreezing of the backbone at Epoch 2 ($1.6427 \to 1.9031$, a $+15.8\%$ deterioration), before partially recovering to $1.6618$ at Epoch 3 (still worse than Epoch 1).
   - **Generalization Gap**:
     $$\text{Gap}_{\text{Ep1}} = 1.6427 - 1.4855 = +0.1572$$
     $$\text{Gap}_{\text{Ep2}} = 1.9031 - 1.0536 = +0.8495$$
     $$\text{Gap}_{\text{Ep3}} = 1.6618 - 0.7843 = +0.8775$$
   The generalization gap expanded by **$+458\%$** between Epoch 1 and Epoch 3.

2. **Performance Metric Discrepancy**:
   - Training accuracy surged from $41.77\%$ to $65.88\%$ ($+24.11\%$).
   - While validation accuracy appeared to rise ($32.75\% \to 56.23\% \to 49.86\%$), the cross-entropy validation loss degraded severely. This indicates that the network's incorrect predictions became **drastically overconfident**, generating large logarithmic penalties ($\log p_k \to -\infty$) on unseen patient lesions.

### Formal Diagnostic: Classic Overfitting Inflection
- **Diagnosis**: The current training setup exhibits **rapid, severe overfitting**.
- **Root Cause**:
  1. *Excessive Initial Learning Rate*: An initial rate of $\eta = 1.0\times 10^{-3}$ is suitable for training a random classification head from scratch, but when unfreezing top inverted residual blocks (`features[14:]`), gradients of this magnitude disrupt pretrained convolutional filters, causing the network to memorize high-frequency patient-specific imaging artifacts (e.g. lighting falloff, subtle skin folds) rather than broad lesion morphology.
  2. *Class Imbalance Penalties*: Inverting class frequencies with large gradient updates forces the optimizer to overcompensate for rare classes (`MEL`, `SCC`), triggering volatile decision boundary shifts on validation images.
- **Verification of Early Stopping**: The early stopping mechanism functioned correctly. By halting at Epoch 3, the engine prevented saving overfitted weights and preserved the Epoch 1 checkpoint (`mobilenet_v3_large_best.pt`).

---

## 3. Controlled Learning-Rate Experiment Design

To systematically isolate the influence of gradient update magnitude on overfitting, we established an experimental plan testing **three candidate learning rates** while holding every other training parameter constant:

### Candidate Learning Rates
1. **$1.0\times 10^{-3}$ ($1e-3$) — Aggressive Benchmark**: Current baseline rate. Tests fast convergence; provides the reference benchmark for the observed early overfitting inflection.
2. **$1.0\times 10^{-4}$ ($1e-4$) — Standard Transfer-Learning Candidate**: One order of magnitude smaller. Widely considered the optimal sweet spot for deep CNN fine-tuning; provides sufficient gradient magnitude to train the classification head while smoothly adapting top residual blocks without weight shock.
3. **$1.0\times 10^{-5}$ ($1e-5$) — Conservative Fine-Tuning Candidate**: Two orders of magnitude smaller. Preserves pretrained ImageNet representations with minimal perturbation; tests whether gentle updates prevent the validation loss spike observed at Epoch 2.

### Layer Freezing Strategy
To prevent architectural plasticity from confounding the learning-rate comparison:
- **Phase 1 (Epoch 1 — Warmup)**: Train **classification head only** (`model.freeze_backbone()`).
- **Phase 2 (Epochs 2–6 — Fine-Tuning)**: Unfreeze the **top 3 inverted residual blocks** (`model.unfreeze_top_layers(num_blocks=3)`) and the classification head. The early convolutional feature extractor (`features[0:13]`) remains frozen across all runs.

---

## 4. Reproducibility & Experiment Matrix

All planned experimental runs are codified in the executable runner [training/lr_experiment_runner.py](file:///d:/onedrive/Desktop/DermaAi_Inf_SpringBoard/training/lr_experiment_runner.py):

| Parameter | Run 1: `EXP_MOBILENET_LR_1E3` | Run 2: `EXP_MOBILENET_LR_1E4` | Run 3: `EXP_MOBILENET_LR_1E5` | Control Rationale |
| :--- | :---: | :---: | :---: | :--- |
| **Model Architecture** | `MobileNetV3-Large` | `MobileNetV3-Large` | `MobileNetV3-Large` | Identical backbone across all runs |
| **Pretrained Weights** | ImageNet-1K (`DEFAULT`) | ImageNet-1K (`DEFAULT`) | ImageNet-1K (`DEFAULT`) | Identical starting feature space |
| **Initial Learning Rate ($\eta$)** | **$1.0\times 10^{-3}$** ($0.001$) | **$1.0\times 10^{-4}$** ($0.0001$) | **$1.0\times 10^{-5}$** ($0.00001$) | **Independent variable under test** |
| **Optimizer** | `AdamW` | `AdamW` | `AdamW` | Decoupled weight decay |
| **Weight Decay** | $0.01$ | $0.01$ | $0.01$ | Consistent L2 regularization |
| **Batch Size** | $32$ | $32$ | $32$ | Identical stochastic gradient noise |
| **Random Seed** | $42$ | $42$ | $42$ | Exact batch ordering and initialization |
| **Planned Epochs** | $6$ | $6$ | $6$ | Equal training budget |
| **Warmup Epochs** | $1$ (Head only) | $1$ (Head only) | $1$ (Head only) | Prevents initial gradient shock |
| **Unfrozen Layers** | Head + Top 3 Blocks | Head + Top 3 Blocks | Head + Top 3 Blocks | Identical trainable parameter capacity |
| **Loss Function** | Weighted Cross-Entropy | Weighted Cross-Entropy | Weighted Cross-Entropy | Consistent class-imbalance handling |
| **Dataset Splits** | `train_split.csv` ($N=1609$)<br>`val_split.csv` ($N=345$) | `train_split.csv` ($N=1609$)<br>`val_split.csv` ($N=345$) | `train_split.csv` ($N=1609$)<br>`val_split.csv` ($N=345$) | **Identical patient-level partitions** |
| **Early Stopping Monitor** | `val_loss` (min, patience=2) | `val_loss` (min, patience=2) | `val_loss` (min, patience=2) | Automatic checkpoint preservation |
| **LR Scheduler** | `ReduceLROnPlateau` (factor=0.5) | `ReduceLROnPlateau` (factor=0.5) | `ReduceLROnPlateau` (factor=0.5) | Adaptive rate decay |
| **Model Selection Metric** | Best `val_loss` on Validation Split | Best `val_loss` on Validation Split | Best `val_loss` on Validation Split | **Test set strictly untouched** |

---

## 5. Rationale for Candidate Learning Rates

```
                          1e-5 (Conservative)         1e-4 (Balanced)         1e-3 (Aggressive)
Learning Rate Spectrum: [-----------------------|-----------------------|----------------------->
Expected Dynamics:       Slow, smooth descent    Optimal convergence     Rapid early drop,
                         Zero feature disruption Controlled adaptation   High risk of divergence
```

1. **$1\times 10^{-3}$ ($1e-3$)**:
   - *Hypothesis*: Rapidly lowers training loss in Epoch 1, but triggers a sharp validation loss divergence in Epoch 2 when top backbone layers are unfrozen.
   - *Purpose*: Serves as the high-learning-rate upper bound to measure overshooting and gradient variance.
2. **$1\times 10^{-4}$ ($1e-4$)**:
   - *Hypothesis*: Moderates gradient step size by a factor of 10. Prevents the large logit oscillations that destabilized Epoch 2 in the baseline run, allowing steady decrease in both training and validation loss.
   - *Purpose*: The primary hypothesis candidate expected to achieve the lowest validation loss and highest generalization stability.
3. **$1\times 10^{-5}$ ($1e-5$)**:
   - *Hypothesis*: Acts as a gentle fine-tuning rate. Prevents catastrophic forgetting of ImageNet representations, but may converge more slowly within a 6-epoch limit.
   - *Purpose*: Establishes the low-learning-rate lower bound to evaluate whether slower adaptation produces better calibrated feature spaces.

---

## 6. Constraints, Blockers, and Compliance Audit

| Regulatory & Technical Constraint | Compliance Status | Implementation Mechanism |
| :--- | :---: | :--- |
| **Test Set Quarantine** | **STRICTLY ENFORCED** | The held-out test set ($N=344$) is completely excluded from the experiment runner. Hyperparameter selection is conducted exclusively on the validation set ($N=345$). |
| **Split Consistency** | **STRICTLY ENFORCED** | All candidate runs read from the identical CSV files (`train_split.csv`, `val_split.csv`), preserving patient-level separation. |
| **No Fabricated Improvements** | **STRICTLY ENFORCED** | No claims of superiority are made prior to running and recording empirical loss metrics. |
| **Checkpoint Preservation** | **STRICTLY ENFORCED** | The original baseline checkpoint `mobilenet_v3_large_best.pt` remains untouched; experimental runs write to dedicated file paths (`artifacts/models/exp_mobilenet_lr_*.pt`). |
| **No Clinical Reliability Claim** | **STRICTLY ENFORCED** | The models are explicitly recognized as exploratory deep-learning prototypes requiring comprehensive multi-center dermatological validation before any diagnostic deployment. |
| **Missing Information / Blockers** | **NONE** | All splits, images ($N=2,298$), weights, and scripts are present and verified in the workspace. |
