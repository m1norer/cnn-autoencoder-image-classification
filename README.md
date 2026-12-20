# Класифікація зображень: CNN, transfer learning та автоенкодери

Індивідуальний проєкт з Deep Learning (PyTorch). Датасет: [Intel Image Classification](https://www.kaggle.com/datasets/puneet6060/intel-image-classification) (6 класів природи й міст: `buildings`, `forest`, `glacier`, `mountain`, `sea`, `street`; зображення 150×150, у роботі зменшені до 128×128).

Автор: Kinakh_Sviat

## Результати

Найкращий результат: ансамбль ResNet18 + MobileNetV2 (**93.68% val, 94.20% test**).

| Підхід | Val acc, % | Test acc, % | Розмір, МБ | Час навчання, хв |
|---|---|---|---|---|
| Власна CNN з нуля (baseline) | 90.83 | 90.27 | 4.9 | 42.4 |
| ResNet18, feature extraction | 91.02 | 90.87 | 44.8 | 4.7 |
| ResNet18, fine-tuning (LR 1e-4 / 1e-4) | 92.78 | 92.07 | 44.8 | 4.3 |
| MobileNetV2, fine-tuning | 92.45 | 91.77 | 9.1 | 5.0 |
| ResNet18 + advanced augmentation | 92.83 | 92.67 | 44.8 | 11.8 |
| ResNet18 + advanced aug. + label smoothing | 93.49 | 94.07 | 44.8 | 20.1 |
| MobileNetV2 + advanced aug. + label smoothing | 93.21 | 93.23 | 9.1 | 18.3 |
| **Ансамбль ResNet18 + MobileNetV2** | **93.68** | **94.20** | 53.8 | 33.4 |

Повна таблиця з 22 експериментів: [results/final_comparison.md](results/final_comparison.md). Час ансамблю це сума часу навчання його моделей.

![Точність і розмір моделей](results/final_comparison.png)

### Матриця помилок найкращої моделі

![Матриця помилок](results/confusion_matrix_best.png)

Найчастіші помилки: `glacier` ↔ `mountain` (92 із 174 помилок) та `buildings` ↔ `street` (40 помилок). Разом це 76% усіх помилок. Клас `forest` розпізнається майже ідеально (recall 0.996). Звіт по класах: [results/classification_report_best.txt](results/classification_report_best.txt).

## Що зроблено

**Етап 2. Baseline CNN** (`models/custom_cnn.py`, `training/train_baseline.py`). Чотири згорткові блоки з BatchNorm, 1.2 млн параметрів. Early stopping, збереження найкращої моделі, learning curves. Модель перенавчилась (train acc 97.7% проти ~91% на validation), що стало мотивацією для етапу 4.

**Етап 3. Transfer learning** (`models/transfer_models.py`, `experiments/transfer_comparison.ipynb`). Порівняння ResNet18 та MobileNetV2, feature extraction проти fine-tuning, різні learning rate, окремі LR для backbone та нового класифікатора. Висновки: fine-tuning дає +0.5-1.5 в.п. порівняно з feature extraction; LR 1e-3 для всієї моделі руйнує pretrained ваги (89.8%), а 1e-4 і 1e-5 працюють добре.

![Порівняння transfer learning](results/transfer_comparison.png)

**Етап 4. Augmentation і regularization** (`augmentation/advanced_aug.py`, `experiments/augmentation_study.ipynb`). Advanced-аугментація (RandomResizedCrop, поворот, ColorJitter, RandomErasing) зменшила розрив між train і val accuracy з 6.7 до 1.3 в.п. Вертикальне відображення не використовувалось, бо в пейзажах воно нереалістичне. Серед dropout, weight decay та label smoothing переможця статистично не виявлено. Ансамбль двох різних архітектур дав невеликий приріст, а слабка baseline CNN ансамблю не допомагає.

![Аугментація](results/augmentation_study_aug.png)

**Етап 5. Автоенкодер** (`models/autoencoder.py`, `applications/ae_applications.ipynb`). Згортковий автоенкодер стискає зображення в 384 рази до вектора з 128 чисел (test MSE 0.0118, ≈19.3 дБ). Застосування:
- **Детекція аномалій** за помилкою відновлення: метод знаходить «складні за текстурою» кадри (будівлі, вулиці), а не смислові аномалії.
- **Латентний простір** (PCA, t-SNE): часткове групування класів, kNN на латентних векторах дає 48.8% (без міток, для порівняння: випадково 16.7%).
- **Деноїзінг:** виграш 4-8 дБ PSNR при σ=0.2 та σ=0.4; модель, навчена на шумі, краще за звичайну, особливо на сильнішому шумі.

![Латентний простір](results/autoencoder/latent_space.png)

## Структура репозиторію

```
models/          архітектури (custom_cnn.py, transfer_models.py, autoencoder.py)
training/        навчання (train_baseline.py, train_transfer.py, train_autoencoder.py,
                 engine.py, dataset.py, ensemble.py)
augmentation/    advanced_aug.py
experiments/     ноутбуки досліджень та .bat-файли запуску серій експериментів
applications/    ae_applications.ipynb
scripts/         data_check.py, final_report.py
results/         метрики (JSON), таблиці, графіки
checkpoints/     ваги моделей (не зберігаються в репозиторії)
```

## Як відтворити

1. Встановити залежності (у `requirements.txt` вказана збірка PyTorch з CUDA 12.1; її обрано через відеокарту GTX 1050, яку не підтримують найновіші збірки):
   ```
   pip install -r requirements.txt
   ```
2. Завантажити датасет з Kaggle й розпакувати в `data/` (мають бути `data/seg_train/seg_train` і `data/seg_test/seg_test`). Перевірка: `python scripts/data_check.py`.
3. Запуск експериментів (ваги не зберігаються в репозиторії, тому моделі навчаються заново):
   ```
   python training/train_baseline.py
   experiments\run_transfer.bat
   experiments\run_augmentation.bat
   experiments\run_regularization.bat
   experiments\run_final_models.bat
   experiments\run_autoencoders.bat
   python training/ensemble.py
   python scripts/final_report.py
   ```
   Файли `.bat` призначені для Windows; на Linux чи macOS команди з них можна виконувати по черзі в терміналі.

## Обмеження

- Усі експерименти проведено з одним seed. Різниці між топ-моделями (0.2-0.7 в.п.) лежать у межах статистичної похибки тестової вибірки з 3000 зображень (≈±0.5 в.п.), тому порядок усередині групи найкращих моделей ненадійний. Надійно видно загальні тренди: pretrained моделі суттєво краще й швидше за модель з нуля, а аугментація з регуляризацією дають приблизно +1 в.п.
- Найкращу модель обрано за точністю на валідації (при однаковій точності обрано меншу); тестова вибірка використовувалась лише для фінальної оцінки.
- Навчання проводилось на ноутбуці з GTX 1050 (3 ГБ відеопам'яті), тому використано невеликі моделі й батч 32.