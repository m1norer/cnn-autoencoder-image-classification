@echo off
python training/train_transfer.py --model resnet18 --mode finetune --backbone-lr 1e-4 --head-lr 1e-4 --epochs 12 --patience 4 --aug none --out-dir augmentation --name aug_none
python training/train_transfer.py --model resnet18 --mode finetune --backbone-lr 1e-4 --head-lr 1e-4 --epochs 12 --patience 4 --aug baseline --out-dir augmentation --name aug_baseline
python training/train_transfer.py --model resnet18 --mode finetune --backbone-lr 1e-4 --head-lr 1e-4 --epochs 12 --patience 4 --aug advanced --out-dir augmentation --name aug_advanced
echo ALL DONE