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
512, 512) feeding recurrent layers, trained with **CTC loss** so the model never
needs character-level alignment, and decoded greedily with `ctc_decode`. Trained
on the IAM Words dataset.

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
| `home/handwritten_text.h5` | trained transcription model |
| `handwriting/` | Django project configuration |
| `recognition-spellchecking-plagiarism_module/` | training and spell-checking notebooks |
| `results/` | screenshots of the running system |

Two things are deliberately not in this repository: uploaded assignment scans
(`media/`, student work) and the 91 MB training checkpoint. The 4.9 MB model
used at inference is included.

## Team

Built at NMIMS University, Mumbai, as a final-year project by Kunal Shah,
Gaurav Shipurkar and team. Original repository:
[gauravshipurkar/End-To-End-System-For-Plagiarism-Detection-OCR](https://github.com/gauravshipurkar/End-To-End-System-For-Plagiarism-Detection-OCR).
