# Learning to Choose Efficient Batch Sizes for Transformer Inference

COMP 3106 A project — Michael MacLean

For this project, I am investigating how batch size and review length affect the time needed to classify movie reviews. A batch is a group of reviews processed together. Larger batches can improve the number of reviews processed per second, but they can also take longer to finish individually. Additionally, shorter reviews are padded to match the longest review in a batch, which can introduce extra work.

The eventual goal is to test whether a small regression model can choose efficient batch sizes while keeping batch processing time within a chosen target. The current implementation covers the week 1 work: loading the classifier, preparing the review samples, and running a pilot benchmark. The regression model and batch selector have not been implemented yet.

## Model and environment

As for the classifier, I use [DistilBERT fine-tuned on SST-2](https://huggingface.co/distilbert/distilbert-base-uncased-finetuned-sst-2-english) through Hugging Face Transformers. The model classifies text as negative or positive, represented by class IDs 0 and 1. Its pretrained parameters remain unchanged. Predictions use evaluation mode and `torch.inference_mode()`, since no further training of DistilBERT is needed.

The project runs on an M4 Pro MacBook Pro using PyTorch's MPS backend for GPU execution. The following environment information was reported during development:

| Setting | Reported value |
| --- | --- |
| Python | 3.14.7 |
| macOS | 27.0 |
| PyTorch | 2.15.0 |
| Transformers | 5.22.2 |
| Datasets | 5.2.0 |
| Model parameter precision | `torch.float32` |
| Maximum sequence length | 512 tokens, including special tokens |
| Padding | To the longest tokenized review in each batch |

The exact Python environment used for the saved pilot measurements still needs to be confirmed against these reported versions. The model revision has also not yet been recorded or pinned, so the model name alone does not guarantee that a later download will use the same revision.

## Dataset

For the dataset, I use [IMDb](https://huggingface.co/datasets/stanfordnlp/imdb), which contains movie reviews with positive and negative labels. I select the following samples:

| Sample | IMDb source split | Negative | Positive | Total |
| --- | --- | ---: | ---: | ---: |
| Timing training | Train | 1,000 | 1,000 | 2,000 |
| Validation | Train | 250 | 250 | 500 |
| Test | Test | 500 | 500 | 1,000 |

I separate the row indices by sentiment and shuffle them using a random generator with seed `11`. Training and validation use different portions of the shuffled lists so that they do not share row indices. I then combine and shuffle the selected classes within each sample. The unlabelled IMDb split is not used.

The training reviews will provide batches for learning the runtime predictor later. They are not used to retrain the sentiment classifier. The validation reviews are reserved for choosing settings, and the test reviews are saved for the final evaluation.

## Files

| File | Purpose |
| --- | --- |
| `inference.py` | Loads the tokenizer and classifier, and defines `predict_batch(texts)`. |
| `prepare_data.py` | Selects and saves the training, validation, and test samples. |
| `pilot_benchmark.py` | Forms the pilot review groups and measures processing time at different batch sizes. |
| `pilot_results.json` | Stores the measurements from the latest pilot run. |
| `requirements.txt` | Records installed package versions once exported from the project environment. |

`predict_batch(texts)` takes a list of review strings and returns a Python list of predicted class IDs in the same order. It tokenizes and pads the reviews, moves the tensors to MPS, runs the model, and selects the class with the larger output score for each review.

## Running the implementation

Run the commands from the directory containing the Python files. The current inference code explicitly uses MPS, so it requires a working PyTorch MPS environment.

To create a virtual environment using an installed Python 3.14 interpreter:

```bash
python3.14 -m venv .venv
source .venv/bin/activate
```

Once `requirements.txt` has been exported from the environment used for the experiment, install its packages with:

```bash
python -m pip install -r requirements.txt
```

Prepare the review samples:

```bash
python prepare_data.py
```

This saves the samples to `data/train`, `data/validation`, and `data/test`. The first run downloads IMDb; later runs normally reuse cached data.

Then run the pilot:

```bash
python pilot_benchmark.py
```

The classifier and tokenizer are downloaded when first needed. Later runs normally reuse the cached files. Model loading happens before the measured section.

To record installed package versions, run the following in the environment actually used for the experiment:

```bash
python -m pip freeze > requirements.txt
```

Changing environments or package versions may change the timings, so new measurements should be recorded with their corresponding setup.

## Pilot benchmark

I use the first 100 reviews from the saved training sample. Their lengths are measured after truncation, including special tokens and without padding. I sort their indices by length and form three groups:

| Group | Selection |
| --- | --- |
| Short | The 50 shortest reviews in the pilot sample. |
| Long | The remaining 50 reviews. |
| Mixed | The first 25 reviews from each sorted group, alternating short and long. |

Each group is processed using batch sizes `1`, `4`, `8`, and `16`. Before timing each group and batch-size combination, I process its first batch three times as warm-up. I then measure three complete passes through the group. The final batch can contain fewer reviews when the group size is not divisible by the batch size.

Timing uses `time.perf_counter()`, with MPS synchronization before starting and before recording the elapsed time. The measurement includes tokenization, padding, moving inputs to the GPU, inference, and converting predictions into Python integers. Loading the data and model, and preparing the length groups, are excluded.

The output contains 36 records: three groups, four batch sizes, and three trials. Each record includes the group, batch size, trial number, review count, total seconds, and reviews per second. Running the pilot again replaces `pilot_results.json`.

## Initial results

The following values are mean times across the three trials in the supplied pilot run. Each value is the total time for 50 reviews, not the processing time of one batch.

| Batch size | Short group | Long group | Mixed group |
| ---: | ---: | ---: | ---: |
| 1 | 0.402 s | 0.719 s | 0.456 s |
| 4 | 0.354 s | 0.457 s | 0.421 s |
| 8 | 0.224 s | 0.457 s | 0.368 s |
| 16 | 0.200 s | 0.449 s | 0.354 s |

Looking at these results, larger batches reduced total processing time in this run, with the strongest improvement in the short group. However, the long group showed little difference between batch sizes 4, 8, and 16. Some trials also varied noticeably, so these measurements are preliminary.

The groups contain different reviews, and the mixed group uses only the shorter 25 reviews from each half. Therefore, the comparison does not isolate the effect of padding. The benchmark also runs groups and batch sizes in a fixed order, and warming up the first batch does not cover every possible input shape.

## Next steps

Next, I will measure individual batch durations and their input lengths. This should help determine whether the best batch size changes with review length when a batch-time target is imposed. I will then train the ridge regression predictor and compare its batch choices with simpler fixed-size and length-grouping approaches. The current pilot does not establish whether a learned selector improves on those approaches.
