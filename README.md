# Fashion Product Image Classifier with Human Review

![tests](https://github.com/s7eddd/fashion-image-classifier/actions/workflows/ci.yml/badge.svg)

A convolutional neural network (TensorFlow/Keras) that tags clothing product images into 10 categories. It also decides **which images it can tag on its own and which should go to a person**. The idea comes from e-commerce catalogues: new products arrive every day, and tagging them by hand is slow, but a wrong tag costs sales.

**Main result:** the CNN reaches **91.1% accuracy** on 10,000 test images. With a confidence threshold chosen on validation data, it tags **73% of images automatically at 98.8% accuracy** and sends the hardest 27% to a reviewer. It also stays accurate when images are shifted or mirrored, which breaks a plain neural network.

## Data

[Fashion-MNIST](https://github.com/zalandoresearch/fashion-mnist) by Zalando: 70,000 greyscale 28x28 product images in 10 classes (T-shirt, trouser, pullover, dress, coat, sandal, shirt, sneaker, bag, ankle boot). It downloads automatically.

The split is 54,000 training images, 6,000 validation images (stratified, 600 per class) and the official 10,000 test images, which were used once at the end.

## Models

| Model | Test accuracy | Macro F1 | Parameters | Training time (laptop CPU) |
|---|---|---|---|---|
| Logistic regression on pixels | 84.6% | 0.845 | 7,850 | 23 s |
| MLP (2 hidden layers) | 89.3% | 0.893 | 235,146 | 41 s |
| **CNN with augmentation** | **91.1%** | **0.911** | **140,714** | 24 min |

The CNN has two convolution blocks (conv, batch norm, ReLU, max pool, dropout), then a 128-filter conv, global average pooling and a dense output. It was trained for 20 epochs with Adam and a cosine learning rate schedule. Augmentation uses random horizontal flips, small shifts and zoom, and the best epoch was picked on validation accuracy. It has fewer parameters than the MLP and is more accurate.

```mermaid
xychart-beta
    title "Test accuracy (%)"
    x-axis ["Logistic regression", "MLP", "CNN"]
    y-axis "Accuracy %" 80 --> 95
    bar [84.6, 89.3, 91.1]
```

### Where it struggles

| Class | F1 |  | Class | F1 |
|---|---|---|---|---|
| Trouser | 0.985 | | Dress | 0.906 |
| Bag | 0.983 | | Pullover | 0.884 |
| Sandal | 0.975 | | Coat | 0.868 |
| Ankle boot | 0.964 | | T-shirt/top | 0.858 |
| Sneaker | 0.955 | | **Shirt** | **0.734** |

The most common mistakes are **shirt vs T-shirt** (107 and 98 images), **shirt vs coat** (87) and **pullover vs shirt** (56). At 28x28 pixels, collars and buttons are only a few pixels wide, so even people find these hard to separate. Full matrix: `reports/confusion_matrix.csv`.

## Auto-tagging with a confidence threshold (main result)

Every prediction comes with a probability. I checked those probabilities first: the model's raw calibration error (ECE) was already low at 0.7%, and temperature scaling on the validation set brought it to 0.6%. Then I found the lowest confidence threshold that gives **99% accuracy on the validation set** and applied it unchanged to the test set:

| | Share of images | Accuracy |
|---|---|---|
| Tagged automatically (confidence ≥ 0.915) | **72.9%** | **98.8%** |
| Sent to human review | 27.1% | 70.4% |

On the test set, the auto-tagged group came in just under the 99% target (98.8%), which is a normal small drop from validation to test. Raising the threshold to 0.95 gives 99.2%.

```mermaid
xychart-beta
    title "Confidence threshold trade-off (test set)"
    x-axis "Confidence threshold" [0.5, 0.7, 0.8, 0.9, 0.95, 0.98, 0.99]
    y-axis "Percent" 40 --> 100
    line [92.7, 95.9, 97.4, 98.7, 99.2, 99.6, 99.8]
    line [96.7, 88.2, 82.5, 74.6, 67.4, 58.4, 52.1]
```
*Top line at the right: accuracy of auto-tagged images. Bottom line at the right: share of images auto-tagged.*

The business picks the trade-off: a stricter threshold means fewer wrong tags but more manual work. Full curve: `reports/auto_tag_curve.csv`.

## Robustness: real photos are not perfectly centred

I tested both neural networks on altered copies of the test set:

| Test images | MLP | CNN |
|---|---|---|
| Original | 89.3% | 91.1% |
| Shifted 3 pixels | **27.2%** | **90.4%** |
| Mirrored left to right | 66.0% | 91.2% |
| Darker (70% brightness) | 88.8% | 89.9% |
| Random noise (sd 0.1) | **87.2%** | **67.2%** |

* **Shifts and mirroring:** the CNN barely notices them, thanks to convolutions and augmentation. The MLP collapses to 27% when items move by 3 pixels.
* **Honest weak spot: noise.** The CNN drops to 67% on noisy images, while the MLP holds at 87%. The training data is very clean and noise was not part of the augmentation. Adding noise augmentation is the obvious next fix before using it on real phone photos.

## Project structure

```
src/vision/
  data.py        download and parse Fashion-MNIST (IDX format), stratified split
  models.py      MLP and CNN (Keras), augmentation, cosine learning rate
  evaluation.py  softmax, temperature scaling, ECE, auto-tag threshold and curve
train.py         trains all models, evaluates and writes reports/
tests/           5 unit tests (GitHub Actions)
reports/         model_comparison, per_class, confusion_matrix, top_confusions,
                 auto_tag_curve, robustness, val_accuracy_by_epoch, metrics.json
```

## Run it

```bash
pip install -r requirements.txt
python train.py     # about 25 minutes on a laptop CPU
pytest -q
```

The trained model is saved as `cnn_fashion.keras` (1.8 MB). It is not committed, so run `train.py` to recreate it.

## What I'd do next

* Add noise and blur augmentation, then re-run the robustness test
* Fine-tune a pretrained model (MobileNet or EfficientNet) on real colour product photos
* Add a "shirt vs T-shirt" second-stage check, since that pair causes most errors
* Serve the model behind an API, with the review queue going to a simple labelling tool
