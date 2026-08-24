# Handwritten Assignment Plagiarism Detection

An end-to-end system that reads **handwritten** student assignments and checks
them for plagiarism. A teacher uploads scanned assignments as PDFs; the system
transcribes the handwriting, then scores every pair of submissions for
similarity, and optionally each submission against an answer key.

Published at IEEE:
[End-to-End System for Plagiarism Detection using OCR](https://ieeexplore.ieee.org/document/10064985).

![the web portal: upload page and similarity results](results/upload-page.png)

## A worked example

Four handwritten assignments go in. Three are about machine learning, one is
about organic chemistry:

![four handwritten assignment PDFs](results/handwritten-inputs.png)

The system transcribes all four and reports this:

![pairwise similarity and answer-key similarity](results/similarity-tables.png)

The two machine learning write-ups that genuinely overlap score **0.57**. The
organic chemistry submission, which shares nothing with the others, scores
**0.05 to 0.17** against them. Against the answer key, the ranking separates
cleanly: 0.70 and 0.62 for the on-topic submissions, 0.17 for the off-topic one.
Handwriting the system has never seen, ranked correctly, with no typing involved.

Those four documents are in [`samples/`](samples), so this run is reproducible:
upload all four and paste any paragraph about machine learning as the answer key.

## How it works

```
PDF ─► page images ─► line segmentation ─► word segmentation
    ─► CRNN transcription ─► spell correction
    ─► TF-IDF vectors ─► cosine similarity ─► ranked report
```

**Line segmentation.** Sum pixel intensity across each row, smooth the profile
with a B-spline, and take the peaks as line boundaries, spacing them by the
median inter-peak distance so that closely written lines do not merge.

**Word segmentation.** Cluster the ink in each line with DBSCAN (`eps=5`,
`min_samples=5`), so word gaps are found from the writing itself rather than a
fixed threshold, which matters because handwriting spacing is not uniform.

**Transcription.** A CRNN: seven convolutional blocks (64, 128, 256, 256, 512,
512, 512) feeding two bidirectional LSTM layers of 256 units, trained with
**CTC loss** so the model never needs character-level alignment, and decoded
greedily with `ctc_decode`. Trained on the IAM Words dataset.

**Spell correction** cleans up transcription noise before comparison, so a
misread character does not cost a genuine match.

**Similarity.** TF-IDF vectors and cosine similarity, computed pairwise across
all submissions and separately against the answer key.

## Model accuracy

Training runs for 50 epochs on IAM Words. The honest numbers from
[`CNN_LSTM_Gaurav.ipynb`](recognition-spellchecking-plagiarism_module/CNN_LSTM_Gaurav.ipynb):

| | accuracy |
|---|---:|
| training (final epoch) | 0.956 |
| validation (final epoch) | 0.760 |
| validation (best checkpoint, epoch 32) | **0.821** |

Training accuracy climbs while validation plateaus around 0.78 and validation
loss rises, which is ordinary overfitting on this dataset size. The pipeline
tolerates it because spell correction absorbs a good deal of character-level
error before the similarity stage, which is where the result that matters is
produced.

## Running it

The trained weights are a 91 MB file, attached to
[release v1.0](https://github.com/Kunal3519/handwritten-plagiarism-detection/releases/tag/v1.0)
rather than committed. Download it into `home/` first:

```bash
curl -L -o "home/two-weights-epoch32-acc0.943-val_acc0.821--loss0.148-val_loss1.261.h5" \
  https://github.com/Kunal3519/handwritten-plagiarism-detection/releases/download/v1.0/two-weights-epoch32-acc0.943-val_acc0.821--loss0.148-val_loss1.261.h5
```

That file is a Keras HDF5 holding the training graph, 30.4 MB of model weights
and 60.7 MB of Adam optimizer state; `home/utlis.py` reads the weights from it
with `load_weights`. Then:

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

python manage.py migrate
python manage.py runserver
```

Then open http://127.0.0.1:8000, drop in PDFs, and optionally paste an answer
key. TensorFlow is needed for transcription and is not pinned in
`requirements.txt`; install a version matching your CUDA setup.

Set `DJANGO_SECRET_KEY` for anything other than local use.

## Layout

| path | contents |
|---|---|
| `home/utlis.py` | the pipeline: segmentation, CRNN, CTC decode, TF-IDF similarity |
| `home/views.py` | upload, processing and results views |
| `home/handwritten_text.h5` | a smaller earlier model, kept for reference; the pipeline does not load it |
| `handwriting/` | Django project configuration |
| `recognition-spellchecking-plagiarism_module/` | training and spell-checking notebooks |
| `samples/` | the four handwritten PDFs used in the example above |
| `results/` | screenshots of the running system |

Not committed: Django's `media/` directory, which is runtime storage rather than
source. It accumulated 97 uploaded PDFs and 127 extracted page images during
testing, but only 17 of those documents and 22 of those pages are distinct, the
rest being repeat uploads of the same files.

## Team

A final-year project at NMIMS University, Mumbai, by Gaurav Shipurkar, Rishil
Sheth, Tanish Surana and Kunal Shah, supervised by Rachit Garg and Prachi Natu.
Original repository:
[gauravshipurkar/End-To-End-System-For-Plagiarism-Detection-OCR](https://github.com/gauravshipurkar/End-To-End-System-For-Plagiarism-Detection-OCR).

```bibtex
@inproceedings{shipurkar2022handwritten,
  title     = {End to End System for Handwritten Text Recognition and
               Plagiarism Detection using CNN \& BLSTM},
  author    = {Shipurkar, Gaurav Mukesh and Sheth, Rishil Ripal and
               Surana, Tanish Ashok and Shah, Kunal Nirav and
               Garg, Rachit and Natu, Prachi},
  booktitle = {2022 4th International Conference on Artificial Intelligence
               and Speech Technology (AIST)},
  pages     = {1--6},
  year      = {2022},
  doi       = {10.1109/AIST55798.2022.10064985}
}
```
