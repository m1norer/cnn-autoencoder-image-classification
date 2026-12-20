@echo off
python training/train_transfer.py --model resnet18 --mode finetune --backbone-lr 1e-4 --head-lr 1e-4 --epochs 12 --patience 4 --aug advanced --label-smoothing 0.1 --out-dir final --name resnet18_best_reg --save-as resnet18_best_reg.pth
python training/train_transfer.py --model mobilenet_v2 --mode finetune --backbone-lr 1e-4 --head-lr 1e-3 --epochs 12 --patience 4 --aug advanced --label-smoothing 0.1 --out-dir final --name mobilenet_best_reg --save-as mobilenet_best_reg.pth
echo ALL DONE