@echo off
python training/train_autoencoder.py --name ae_plain --noise 0.0
python training/train_autoencoder.py --name ae_denoise --noise 0.2
echo ALL DONE