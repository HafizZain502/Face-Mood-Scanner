# Historical results (original notebook, June 2024)

Source: stored outputs of [`detecting-happy-and-sad-faces-with-tensorflow.ipynb`](../detecting-happy-and-sad-faces-with-tensorflow.ipynb),
run on Kaggle against the dataset at `/kaggle/input/sad-and-happy-face-detection`. The images are **not** in this
repository, so none of these numbers could be re-run. `historical_log.py` reads them from the notebook JSON into
`results/historical_training_log.csv` and `results/historical_test_metrics.json`.
[`ML IMAGE DETECTOR.pdf`](../ML%20IMAGE%20DETECTOR.pdf) is the 2024 write-up, kept as a historical artifact (not re-checked in this review).

| Item | Stored value |
|---|---|
| Files found by `image_dataset_from_directory` | 1,988 in 2 folders (`happy`, `sad`) |
| Model | 3 convolution + pooling blocks, dense 256, sigmoid output; Adam, 30 epochs |
| Training accuracy, epoch 30 | 99.2% |
| Validation accuracy, epoch 30 (best: 82.8% at epoch 25) | 80.7% |
| Validation loss | lowest 0.59 at epoch 6, then between 0.68 and 1.21 for the remaining epochs |
| Test batches (cell 53) | precision 0.775, recall 0.738, accuracy 0.734, with "sad" as the positive class |

## Review notes

- **Destructive clean-up.** Cell 9 called `os.remove(image_path)` on any file whose detected type was not in the allowed list. On branch `fix/reproducibility` that single line is replaced by a no-op comment; no other cell or output changed. `review_images.py` writes a manifest of files needing a person's decision instead.
- **Split may overlap.** `image_dataset_from_directory` shuffles by default, and the dataset reshuffles each time it is iterated. Train, validation and test were then cut with `take` and `skip` on batches, so the test batches may contain images also used in training. The 73.4% test accuracy is therefore not a clean held-out figure.
- **Over-fitting.** Training accuracy reached 99% while validation loss rose after epoch 6. The notebook imports `Dropout` but never uses it, although the earlier README listed dropout layers.
- **Environment.** The notebook imports `imghdr`, which was removed in Python 3.13, and needs TensorFlow.
- **Claims removed.** The earlier README described over 10,000 images "compiled from multiple sources", a `training.ipynb`, an MIT license file and uses in healthcare, retail and security. None of these is supported by the repository: the run found 1,988 files, and no such notebook or license file exists.
