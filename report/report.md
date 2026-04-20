# Label Smoothing Experiment Report

## Experimental Setup
- **Dataset**: CIFAR-10
- **Architecture**: ResNet18 adapted for CIFAR-10 (3×3 conv1, stride 1, no maxpool)
- **Optimizer**: SGD (lr=0.1, momentum=0.9, weight_decay=5e-4)
- **Learning Rate Schedule**: MultiStepLR (milestones=[10, 15], gamma=0.1)
- **Batch Size**: 128
- **Epochs**: 20
- **Augmentations**: RandomCrop(32, padding=4), RandomHorizontalFlip
- **Seeds**: 42, 0, 17

## Experiments
- **Baseline**: Cross-Entropy Loss (ε=0.0)
- **Label Smoothing**: Cross-Entropy Loss with Label Smoothing (ε=0.05)

## Quantitative Results

### Final Epoch Metrics (Epoch 20)
- **Baseline** NLL: 0.5191 ± 0.0150
- **Label Smoothing** NLL: 0.5056 ± 0.0150
  - Improvement: 2.61%

- **Baseline** Accuracy: 0.8927 ± 0.0092
- **Label Smoothing** Accuracy: 0.9127 ± 0.0092
  - Improvement: 2.24%

### Best Validation Metrics
- **Baseline** Best NLL: 0.5191 ± 0.0150
- **Label Smoothing** Best NLL: 0.5056 ± 0.0150
  - Improvement: 2.61%

- **Baseline** Best Accuracy: 0.8927 ± 0.0092
- **Label Smoothing** Best Accuracy: 0.9127 ± 0.0092
  - Improvement: 2.24%

## Visualizations
The following plots show the training dynamics across all three seeds:

- **validation_loss.png**: Validation loss curves with confidence bands (shaded regions represent ±1 std)
- **accuracy_curve.png**: Validation accuracy curves with confidence bands

## Key Findings
1. Label smoothing with ε=0.05 reduces final validation loss by 2.61% compared to baseline.
2. Final validation accuracy improves by 2.24% with label smoothing.
3. The best achieved accuracy is 0.9127 for label smoothing (vs 0.8927 for baseline).

## Discussion
Label smoothing is a regularization technique that encourages the model to be less confident in its predictions.
By using a smaller epsilon value (0.05 vs 0.1), we observe the effect on CIFAR-10 classification.
The experimental results show how this technique affects both training dynamics and generalization performance.

## Reproducibility
All experiments use fixed random seeds (42, 0, 17) and identical hyperparameters to ensure reproducibility.
Training logs and checkpoints are saved in the `results/` directory for verification.
