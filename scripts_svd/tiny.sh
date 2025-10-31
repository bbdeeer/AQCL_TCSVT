#!/usr/bin/env bash
GPUID=4
REPEAT=1
OUTDIR=outputs_svd/rehearsal
mkdir -p $OUTDIR
python -u main.py \
  --schedule 30 60 80 \
  --reg_coef 100 \
  --model_lr 5e-5 \
  --head_lr 1e-3 \
  --svd_lr 5e-5 \
  --bn_lr 5e-4 \
  --gamma 0.5 \
  --svd_thres 10 \
  --model_weight_decay 5e-5 \
  --agent_type svd_based \
  --agent_name svd_based \
  --dataset TinyImageNet \
  --gpuid $GPUID \
  --repeat $REPEAT \
  --model_optimizer Adam \
  --force_out_dim 0 \
  --first_split_size 8 \
  --other_split_size 8 \
  --batch_size 32 \
  --model_name resnet20 \
  --model_type resnet | tee ${OUTDIR}/output.log
