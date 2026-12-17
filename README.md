# Image Classification on Labeled Facial Expressions

Can a small convolutional network learn to sort photos into the two expression labels a dataset's authors assigned, "happy" and "sad"? How much of its reported accuracy survives a check for over-fitting and split leakage? This is a limited educational classifier study from June 2024, reviewed in December 2026.

**What it is not.** The labels are expression categories chosen by whoever built the dataset. A model that matches them says nothing about what a person in a photo feels. This project includes no webcam demo and no way to submit photos. It must not be used for monitoring, hiring, security, health or any decision about people.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/training-curves-dark.svg">
  <img alt="Line chart of the stored 2024 training log over 30 epochs. Training accuracy rises to about 99% by epoch 12 and stays there, while validation accuracy levels off around 78 to 83% and ends at 81%." src="assets/training-curves-light.svg" width="720">
</picture>

| Stored result from the 2024 run (historical, not re-run) | Value |
|---|---|
| Images found | 1,988 in two folders |
| Training accuracy, final epoch | 99.2% |
| Validation accuracy, final epoch (best) | 80.7% (82.8%) |
| Test batches: accuracy, precision and recall for "sad" | 73.4%, 77.5%, 73.8% |

## How to read the historical numbers

The gap between 99% training accuracy and about 80% validation accuracy is classic over-fitting. Validation loss was lowest at epoch 6 and higher for the rest of the run. The test figure is also not a clean held-out result. The notebook split one shuffled dataset into train, validation and test with `take` and `skip`, and that dataset reshuffles each time it is read. Test batches may therefore have contained training images. Treat 73% as an upper-bound guess, not a measured accuracy. The images are not in this repository, so none of these numbers could be re-run. Details: [docs/historical-results.md](docs/historical-results.md).

## What changed in the 2026 review

- **No more file deletion.** The notebook's clean-up step called `os.remove` on any file with an unexpected type. That line is now a no-op; nothing else in the notebook changed. [`review_images.py`](review_images.py) replaces it with a read-only manifest. Each file gets a hash, its format and a flag for a person to review. Nothing is deleted, moved or rewritten.
- **A leakage-aware baseline.** [`evaluate_baseline.py`](evaluate_baseline.py) groups exact and near-identical images, splits them deterministically by group, and compares a majority-class baseline with a transparent model: 48 x 48 grayscale pixels, then PCA, then logistic regression. It runs on a CPU and reports aggregate metrics only.
- **Tests that use no faces.** The tests draw synthetic arcs to check that no file is ever changed, duplicates stay on one side of the split and flagged files are skipped. They also check that the stored training log is read correctly.

## Input contract (data not included)

The original run used a Kaggle dataset mounted at `/kaggle/input/sad-and-happy-face-detection`. Its licence, image sources and the consent of the people pictured are not documented in the notebook. For that reason no images, thumbnails or sample predictions are included here. To run the scripts on a dataset you have the right to use:

```text
<data_dir>/happy/*.jpg|jpeg|png|bmp
<data_dir>/sad/*.jpg|jpeg|png|bmp
```

```bash
python -m pip install -r requirements.txt
python review_images.py <data_dir> --out review_manifest.csv   # read-only
python evaluate_baseline.py <data_dir>                          # writes results/baseline_metrics.json
python historical_log.py         # re-extracts the stored 2024 log from the notebook JSON
python -m pytest -q              # 6 checks, synthetic shapes only
python scripts/make_chart.py     # redraws assets/ from the historical log
```

Tested with Python 3.14.6, scikit-learn 1.9.0 and Pillow 12.3.0. The original notebook needs TensorFlow and the `imghdr` module, which was removed in Python 3.13; it was not re-run.

## Files

- [`detecting-happy-and-sad-faces-with-tensorflow.ipynb`](detecting-happy-and-sad-faces-with-tensorflow.ipynb): the 2024 notebook with its stored outputs (one line changed, as above).
- [`ML IMAGE DETECTOR.pdf`](ML%20IMAGE%20DETECTOR.pdf): the 2024 write-up, kept as a historical artifact.

Limitations: two coarse labels, an undocumented image source, no demographic or lighting breakdown, and no clean held-out evaluation of the original network.

Study by Hafiz Zain Waheed (June 2024), reviewed in 2026. More work: [zainwaheed.com](https://zainwaheed.com/).
