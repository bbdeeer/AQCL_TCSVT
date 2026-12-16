# AQCL — TCSVT 2026

Official implementation of **[Adaptive Quantization for Stable Knowledge Acquisition in Quantization-Aware Continual Learning](https://doi.org/10.1109/TCSVT.2026.3715272)** (IEEE TCSVT 2026).

De Cheng, Kun Gu, Lingfeng He, Huaijie Wang, Di Xu, Nannan Wang, and Xinbo Gao.

AQCL adapts the bit widths of weights and activations across layers to help low-precision networks learn new tasks while retaining knowledge from previous tasks. This repository includes the core implementation and training scripts for Split CIFAR-100 and Split Tiny ImageNet.

## Environment

The original environment uses Python 3.7 and PyTorch 1.5. Training requires an NVIDIA GPU. The following example uses CUDA 10.2.

```bash
git clone https://github.com/bbdeeer/AQCL.git
cd AQCL

conda create -n aqcl python=3.7 -y
conda activate aqcl
conda install pytorch==1.5.0 torchvision==0.6.0 cudatoolkit=10.2 -c pytorch -y
python -m pip install numpy scipy tensorboardX
```

See the [PyTorch installation archive](https://pytorch.org/get-started/previous-versions/#v150) for other CUDA builds.

## Dataset preparation

**CIFAR-100** is downloaded automatically by torchvision on the first run.

**[Tiny ImageNet](https://cs231n.stanford.edu/tiny-imagenet-200.zip)** uses the following directory structure. Organize the validation images by class using `val_annotations.txt` so that both splits contain the same 200 class folders.

```text
datasets/tiny-imagenet-200/
├── train/
│   └── <class_id>/images/*.JPEG
└── val/
    └── <class_id>/*.JPEG
```

Set `--dataroot` to the directory containing `train/` and `val/`. The scripts use `/dataset/` by default.

## Train: Split Tiny ImageNet (25 tasks)

```bash
python -u main.py --gpuid 0 --dataset TinyImageNet \
  --dataroot ./datasets/tiny-imagenet-200 \
  --first_split_size 8 --other_split_size 8 \
  --model_lr 5e-5 --batch_size 32 --schedule 30 60 80
```

This setting trains a quantized ResNet-20 on 25 tasks with 8 classes per task and a separate classifier for each task. After each task, the model is evaluated on all tasks seen so far. The training summary reports average accuracy and backward transfer (BWT).

The following scripts provide the three experiment configurations. Set `GPUID` in the selected script before running it. Logs are saved under `outputs_svd/rehearsal/`.

| Dataset | Tasks | Classes per task | Script |
| --- | ---: | ---: | --- |
| Split CIFAR-100 | 10 | 10 | [`scripts_svd/adamnscl.sh`](scripts_svd/adamnscl.sh) |
| Split CIFAR-100 | 20 | 5 | [`scripts_svd/cifar-20.sh`](scripts_svd/cifar-20.sh) |
| Split Tiny ImageNet | 25 | 8 | [`scripts_svd/tiny.sh`](scripts_svd/tiny.sh) |

[`svd_agent/svd_agent.py`](svd_agent/svd_agent.py) handles task-wise training and bit-width selection. [`models/quantization.py`](models/quantization.py) implements weight and activation quantization.

## Citation

```bibtex
@article{cheng2026aqcl,
  title   = {Adaptive Quantization for Stable Knowledge Acquisition in Quantization-Aware Continual Learning},
  author  = {Cheng, De and Gu, Kun and He, Lingfeng and Wang, Huaijie and Xu, Di and Wang, Nannan and Gao, Xinbo},
  journal = {IEEE Transactions on Circuits and Systems for Video Technology},
  year    = {2026},
  volume  = {36},
  number  = {11},
  pages   = {16859--16873},
  doi     = {10.1109/TCSVT.2026.3715272}
}
```

## Acknowledgments

We thank the authors of [Adam-NSCL](https://github.com/ShipengWang/Adam-NSCL) for releasing their code.
