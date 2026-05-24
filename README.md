# ATMSC-Net

Official implementation of:

> **ATMSC-Net: Deep Unfolding Network for Anchor-based Tensorial Multi-View Subspace Clustering**
> Tianhao Huang, Xiao-Jun Wu, Wenhua Dong, Tianyang Xu
> *IEEE IJCNN 2026*

---

## Method

ATMSC-Net unfolds the ADMM iterative solution of anchor-based tensorial multi-view subspace clustering into four interpretable network modules:

```
for stage in 1..L:
    Z_anc = RepresentModule(X, E, Y, G, W)      # sparse anchor representation (ℓ₁ soft-thresholding)
    E     = NoiseModule(X, Z_anc, A, P, Y)      # cross-view noise separation (ℓ_{2,1} shrinkage)
    G     = TensorModule(Z_anc, W)              # low-rank tensor constraint (learnable t-SVT)
    P, A  = AnchorModule(Z_anc, X, Y, E)        # orthogonal anchor alignment (SVD projection)
    Y, W  = update_multipliers(...)             # ADMM dual updates
```

All hand-crafted hyperparameters (soft-thresholds, singular value thresholds, projection weights) are converted to learnable parameters via end-to-end training.

---

## Repository Structure

```
ATMSC-Net/
├── main_new.py              Main entry (recommended)
├── main.py                  Ablation entry
├── test.py
├── {dataset}.py             Per-dataset scripts (aloi/Animal/CCV/cifar10/NUS/...)
├── cifar10_tsne.py          t-SNE visualization
├── cal.py / check.py        Utilities
├── data/                    Multi-view datasets (.mat)
├── ESTMC/                   Shallow baseline (MATLAB)
└── logs/                    Training logs
```

**Note**: Large datasets (`cifar10.mat`, `Animal.mat`, `NUS.mat`, `Caltech101-all_fea.mat`) and model checkpoints are not included in this repository due to file size limits. Small benchmark datasets (NGs, BBCSport, HW, BDGP-fea, CCV, 100Leaves) are included under `data/`.

---

## Environment

- PyTorch (optional `torch.cuda.amp` for mixed precision)

---

## Citation

```bibtex
@inproceedings{huang2026atmscnet,
  title={ATMSC-Net: Deep Unfolding Network for Anchor-based Tensorial Multi-View Subspace Clustering},
  author={Huang, Tianhao and Wu, Xiao-Jun and Dong, Wenhua and Xu, Tianyang},
  booktitle={International Joint Conference on Neural Networks (IJCNN)},
  year={2026}
}
```
