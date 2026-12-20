@echo off
python training/train_transfer.py --model resnet18 --mode finetune --backbone-lr 1e-4 --head-lr 1e-4 --epochs 12 --patience 4 --aug advanced --dropout 0.0 --out-dir regularization --name reg_dropout0
python training/train_transfer.py --model resnet18 --mode finetune --backbone-lr 1e-4 --head-lr 1e-4 --epochs 12 --patience 4 --aug advanced --dropout 0.5 --out-dir regularization --name reg_dropout05
python training/train_transfer.py --model resnet18 --mode finetune --backbone-lr 1e-4 --head-lr 1e-4 --epochs 12 --patience 4 --aug advanced --weight-decay 1e-2 --out-dir regularization --name reg_wd1e-2
python training/train_transfer.py --model resnet18 --mode finetune --backbone-lr 1e-4 --head-lr 1e-4 --epochs 12 --patience 4 --aug advanced --label-smoothing 0.1 --out-dir regularization --name reg_ls01
python training/train_transfer.py --model resnet18 --mode finetune --backbone-lr 1e-4 --head-lr 1e-4 --epochs 12 --patience 4 --aug advanced --dropout 0.5 --weight-decay 1e-2 --label-smoothing 0.1 --out-dir regularization --name reg_combined
echo ALL DONE