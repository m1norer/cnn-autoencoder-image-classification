| group | experiment | val_acc | test_acc | size_mb | train_time_min | epochs | params_m |
|---|---|---|---|---|---|---|---|
| Ensemble | resnet18 + mobilenet_v2 | 93.68 | 94.2 | 53.8 | 33.4 |  | 13.41 |
| Ensemble | resnet18 + mobilenet_v2 + custom_cnn | 93.68 | 93.77 | 58.7 | 75.9 |  | 14.62 |
| Regularization | reg_combined | 93.49 | 93.67 | 44.8 | 18.4 | 11 | 11.18 |
| Regularization | reg_ls01 | 93.49 | 94.07 | 44.8 | 20.1 | 12 | 11.18 |
| Regularization | reg_wd1e-2 | 93.3 | 93.2 | 44.8 | 18.5 | 11 | 11.18 |
| Ensemble | resnet18 + custom_cnn | 93.3 | 92.83 | 49.6 | 57.6 |  | 12.39 |
| Final models | resnet18_best_reg | 93.25 | 93.53 | 44.8 | 15.1 | 9 | 11.18 |
| Final models | mobilenet_best_reg | 93.21 | 93.23 | 9.1 | 18.3 | 10 | 2.23 |
| Regularization | reg_dropout05 | 93.21 | 93.2 | 44.8 | 18.5 | 11 | 11.18 |
| Regularization | reg_dropout0 | 93.06 | 92.97 | 44.8 | 15.1 | 9 | 11.18 |
| Ensemble | mobilenet_v2 + custom_cnn | 92.83 | 93.1 | 13.9 | 60.7 |  | 3.44 |
| Augmentation | aug_advanced | 92.83 | 92.67 | 44.8 | 11.8 | 7 | 11.18 |
| Transfer learning | resnet18_ft_b1e-4_h1e-4 | 92.78 | 92.07 | 44.8 | 4.3 | 4 | 11.18 |
| Transfer learning | mobilenet_ft_b1e-4_h1e-3 | 92.45 | 91.77 | 9.1 | 5.0 | 4 | 2.23 |
| Augmentation | aug_baseline | 92.26 | 91.03 | 44.8 | 6.9 | 6 | 11.18 |
| Transfer learning | resnet18_ft_b1e-5_h1e-3 | 92.02 | 92.23 | 44.8 | 6.5 | 6 | 11.18 |
| Augmentation | aug_none | 92.02 | 92.03 | 44.8 | 5.5 | 5 | 11.18 |
| Transfer learning | resnet18_ft_b1e-4_h1e-3 | 91.35 | 91.4 | 44.8 | 4.4 | 4 | 11.18 |
| Transfer learning | resnet18_fe | 91.02 | 90.87 | 44.8 | 4.7 | 8 | 11.18 |
| Transfer learning | mobilenet_fe | 90.93 | 91.03 | 9.1 | 4.6 | 8 | 2.23 |
| Baseline CNN | baseline_cnn | 90.83 | 90.27 | 4.9 | 42.4 | 33 | 1.21 |
| Transfer learning | resnet18_ft_b1e-3_h1e-3 | 89.79 | 89.73 | 44.8 | 6.5 | 6 | 11.18 |