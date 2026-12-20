@echo off
python training/train_transfer.py --model resnet18 --mode feature_extraction --head-lr 1e-3 --name resnet18_fe --save-as resnet18_fe.pth
python training/train_transfer.py --model resnet18 --mode finetune --backbone-lr 1e-4 --head-lr 1e-3 --name resnet18_ft_b1e-4_h1e-3 --save-as resnet18_ft_b1e-4_h1e-3.pth
python training/train_transfer.py --model mobilenet_v2 --mode feature_extraction --head-lr 1e-3 --name mobilenet_fe --save-as mobilenet_fe.pth
python training/train_transfer.py --model mobilenet_v2 --mode finetune --backbone-lr 1e-4 --head-lr 1e-3 --name mobilenet_ft_b1e-4_h1e-3 --save-as mobilenet_ft_b1e-4_h1e-3.pth
python training/train_transfer.py --model resnet18 --mode finetune --backbone-lr 1e-3 --head-lr 1e-3 --name resnet18_ft_b1e-3_h1e-3 --save-as resnet18_ft_b1e-3_h1e-3.pth
python training/train_transfer.py --model resnet18 --mode finetune --backbone-lr 1e-5 --head-lr 1e-3 --name resnet18_ft_b1e-5_h1e-3 --save-as resnet18_ft_b1e-5_h1e-3.pth
python training/train_transfer.py --model resnet18 --mode finetune --backbone-lr 1e-4 --head-lr 1e-4 --name resnet18_ft_b1e-4_h1e-4 --save-as resnet18_ft_b1e-4_h1e-4.pth
echo ВСІ ЕКСПЕРИМЕНТИ ЗАВЕРШЕНО