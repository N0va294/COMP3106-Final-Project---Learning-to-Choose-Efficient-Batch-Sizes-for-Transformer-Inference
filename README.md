# Learning to Choose Efficient Batch Sizes for Transformer Inference

Michael MacLean | COMP3106 A Final Project

For this project, I tested whether a small model could choose useful batch sizes for classifying movie reviews on my M4 Pro MacBook Pro. DistilBERT predicts positive or negative sentiment, while a separate Ridge regression model predicts how long a batch will take. The selector uses those timing predictions to choose how many reviews to process next. DistilBERT's weights stay unchanged.

The goal was to process reviews quickly while keeping most batches within a time limit. I compared the learned selector with individual processing, fixed batching, and grouping reviews by length.

Looking at the results, the learned selector improved throughput over fixed batching under the strict limit. However, grouping by length was faster in all six conditions and met the overall violation target when repetitions were combined. Therefore, the results demonstrate that grouping performs better for this setup.

## Setup

The inference code uses Apple's MPS GPU backend directly. The experiment ran on an M4 Pro MacBook Pro with float32 precision. The setup check reported Python 3.14.7, macOS 27.0, PyTorch 2.15.0, Transformers 5.22.2, and Datasets 5.2.0. The installed Python dependencies are recorded in `requirements.txt`.

Run the commands from the project directory containing `inference.py`. To create an environment and install the dependencies:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

If the environment already exists, activate it with:

```bash
source .venv/bin/activate
```

The classifier is `distilbert/distilbert-base-uncased-finetuned-sst-2-english`, and the dataset is `stanfordnlp/imdb`. The first run needs internet access to download them. Later runs can use the downloaded files.

## Running the project

To collect new measurements and run the complete experiment, use this order:

```bash
python prepare_data.py
python collect_timings.py
python train_runtime.py
python tune_baselines.py
python evaluate.py
```

`prepare_data.py` creates the review pools in `data/`, which is excluded from Git. `collect_timings.py` measures training and validation batches, and `train_runtime.py` uses those measurements to fit the runtime predictor.

`tune_baselines.py` chooses comparison sizes using validation runs. Finally, `evaluate.py` performs 72 test runs and writes `test_results.json`, `test_summary.json`, and `test_workloads.json`. Re-running these scripts replaces their generated files. The results below describe the saved experiment.

If the timing measurements are already available, the runtime predictor can be fitted again with:

```bash
python train_runtime.py
```

This uses `train_timings.json` and `val_timings.json`, prints the validation results, and saves `runtime_predictor.joblib`.

To repeat the final comparison using an existing predictor and comparison settings, run:

```bash
python evaluate.py
```

This requires the saved predictor, time limits, baseline choices, and the reviews in `data/test` to be available.

## Dataset

For the dataset, I selected smaller pools of labelled IMDb reviews so I could repeat the timing experiments on my laptop.

| Pool | Negative reviews | Positive reviews | Total |
| --- | ---: | ---: | ---: |
| Training | 1,000 | 1,000 | 2,000 |
| Validation | 250 | 250 | 500 |
| Test | 500 | 500 | 1,000 |

The selection uses seed 11. Training and validation use different reviews from IMDb's training split; the test pool comes from its separate test split. Training reviews provide the batch measurements used to fit Ridge.

Reviews are truncated to at most 512 tokens, including special tokens. Tokenization happens once before selection. Padding is added per batch, which extends shorter reviews to match the longest review in that batch.

## Learning to predict batch time

As for the runtime model, I used Ridge regression, which is linear regression with an L2 penalty on its weights. Each proposed batch is described using four inputs:

Input and Meaning:

B: Number of reviews in the batch
L: Longest token sequence in the batch after truncation
BL: Number of token positions after padding
BL²: Batch size multiplied by the square of the longest sequence length 

BL² means B × L². It accounts for some attention work, where token positions are compared with other positions. The measured timings are still needed to relate these features to runtime on this device.

I measured 120 training batches and 48 validation batches, covering sizes 1, 4, 8, and 16 with short, long, and mixed reviews. Each had three warm-ups and three timed repetitions. The mean duration became the regression target. Sampled batches could reuse reviews within their pool.

The pipeline contains `StandardScaler` followed by Ridge. The scaler puts features on comparable scales using their training means and standard deviations, then reuses those values for predictions.

I tried alpha values of 0.01, 0.1, 1, 10, and 100. Validation mean absolute error selected **alpha 0.01**, with **MAE of 0.653 ms**. MAE is the average absolute difference between predicted and measured time.

I added a **0.753 ms allowance** when checking the time limit. This was the 95th percentile of the nonnegative differences between individual validation durations and their predictions. It gives underestimates a small buffer, without guaranteeing that future batches will meet the limit.

## Choosing a batch

The selector considers the next 1, 4, 8, or 16 reviews, depending on how many remain. It adds the allowance to each predicted time when checking the limit, then chooses the qualifying option with the highest predicted reviews per second.

It keeps the original processing order and repeats the decision after each batch. If no option fits, it falls back to one review. That fallback was not triggered in the recorded tests.

## Comparison methods and time limits

I compared four methods:

Individual: Processes one review at a time.
Fixed: Keeps the original order and uses a batch size chosen during validation.
Length-grouped: Sorts reviews by token length, then uses a separately chosen fixed batch size.
Learned: Keeps the original order and uses the runtime predictor to choose each batch size.

Both fixed and grouped batching keep their selected size, except for a smaller final batch when needed. Grouping places similar lengths together, reducing padding. Its predictions are restored to the original review order afterward.

The strict and relaxed settings are two processing-time limits for an individual batch:

| Setting | Batch-time limit | Fixed size | Length-grouped size |
| --- | ---: | ---: | ---: |
| Strict | 41.039 ms | 1 | 4 |
| Relaxed | 151.728 ms | 4 | 16 |

The limits were the 95th-percentile validation durations for size-4 and size-16 batches, respectively. About 95% of those measurements were at or below the chosen limit. Both settings aimed for at most 5% of batches exceeding their limit.

For each comparison method, validation selected the highest-throughput size meeting the 5% target. If none qualified, the rule preferred fewer violations, then higher throughput.

Individual batch timing includes padding, transferring inputs to MPS, inference, and reading the predicted labels. Overall runtime also includes tokenization, ordering, selection, and bookkeeping. GPU synchronization makes the timer wait for processing to finish. Model loading and warm-up are excluded. These measurements concern offline batch processing; they do not include request waiting time in a live service.

## Results

I split the test pool into shorter and longer halves by truncated token length. The three 500-review workloads contain 250/250, 400/100, and 100/400 short/long reviews. Each workload contains distinct reviews, although workloads can share reviews with each other.

Each method ran three times for each workload and time limit, giving 72 runs altogether. Throughput below is the total review count divided by the total time across three repetitions. Violation rates combine batch counts across those repetitions.

The four throughput columns are measured in reviews per second.

| Workload | Limit | Individual | Fixed | Grouped | Learned | Grouped over limit | Learned over limit |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 50% short | Strict | 114.96 | 117.41 | 174.43 | 122.62 | 1.87% | 0.00% |
| 80% short | Strict | 137.51 | 135.10 | 222.76 | 162.17 | 0.00% | 0.00% |
| 80% long | Strict | 102.86 | 101.83 | 146.41 | 107.50 | 1.60% | 0.00% |
| 50% short | Relaxed | 118.36 | 118.59 | 201.25 | 112.96 | 0.00% | 2.63% |
| 80% short | Relaxed | 135.55 | 152.82 | 260.59 | 131.54 | 3.12% | 12.79% |
| 80% long | Relaxed | 103.41 | 109.24 | 160.79 | 107.66 | 1.04% | 12.17% |

The learned selector improved over fixed batching in all three strict-limit conditions. Its largest improvement was for mostly-short reviews: about 162 reviews per second compared with 135. However, grouping reached about 223 in that condition and was fastest in every condition.

Under the relaxed limit, the learned selector was slower than fixed batching and exceeded the 5% violation target on the mostly-short and mostly-long workloads. Grouping stayed within the target in all six conditions when the repetitions were combined, although some individual grouped runs exceeded it.

The strict fixed method uses size 1, so it is the same batching algorithm as individual processing. The small differences between their measured throughputs come from separate timing runs.

All methods and repetitions returned the same sentiment labels for a given workload. Accuracy was 90.2% for balanced lengths, 90.6% for mostly-short reviews, and 90.4% for mostly-long reviews. Macro-F1 was 0.9020, 0.9058, and 0.9040, respectively. Those differences come from which reviews were selected for each workload, rather than changes caused by batching.

## What the results suggest

Grouping by length was the strongest method in this experiment. This is consistent with reducing padded work, although I did not save the token lengths and padded-position counts for each measured batch, so the amount of padding saved was not directly measured.

The learned predictor's test MAE ranged from 0.469 to 1.371 ms across conditions. These errors were measured on the selected individual test batches, while validation MAE used the mean duration of each sampled validation batch.

All 57 learned-method violations were size-16 batches with the same predicted duration of 150.195 ms. Adding the allowance gave 150.948 ms, below the relaxed limit of 151.728 ms. Actual times sometimes reached 159.475 ms, so those choices still exceeded the limit. This shows why a small average prediction error was not enough to protect decisions made close to the time limit.

The selector also makes one decision at a time, which does not guarantee the shortest total runtime for a workload. Based on the measured results, the additional predictor was not justified over grouping by length for this offline setup.

## Limitations

The experiment used one classifier, one device, float32 precision, and three repetitions. The results do not establish statistical significance for small timing differences or performance on other hardware. Different workloads can also share reviews, so they should not be treated as independent test datasets.

Grouping can reorder processing, while the learned selector preserves the starting order. The experiment did not test incoming requests, queueing delays, or how long a review might wait while a live service collects a batch. Those would need separate measurements before drawing conclusions about a serving system.

The model and dataset revisions were not pinned, and a clean installation on another computer was not verified. The recorded settings and installed dependencies help describe the setup, but exact reproduction from future downloads remains a limitation.

## Files

Files and Purpose:

`prepare_data.py`: Select and save the review pools. 
`inference.py`: Load DistilBERT, tokenize reviews, and predict sentiment for tokenized batches.
`collect_timings.py`: Collect the training and validation batch durations.
`runtime_features.py`: Build the four runtime inputs in a consistent order.
`train_runtime.py`: Fit the predictor, select alpha, and save the model and timing settings.
`batch_selector.py`: Choose the next batch size using predicted processing times.
`benchmarking.py`: Run and time workloads, including restoring prediction order after sorting.
`tune_baselines.py`: Choose fixed and length-grouped sizes using validation runs.
`evaluate.py`: Run the final test comparison and save its results.
`requirements.txt`: Record the installed Python dependencies.
`runtime_predictor.joblib`: Store the fitted scaler, Ridge model, and prediction settings.
`train_timings.json`, `val_timings.json`: Store the sampled timing measurements.
`time_limits.json`, `baseline_choices.json`: Store the time limits and selected comparison sizes.
`validation_runs.json`, `validation_comparisons.json`: Store the validation runs and size comparisons.
`test_workloads.json`: Store the selected test indices, length counts, and labels.
`test_results.json`: Store all 72 runs, including batch timings and predictions.
`test_summary.json`: Store the 24 final method-and-condition summaries. 
`pilot_results.json`: Keep the preliminary Week 1 results separately from the final experiment.

The final report includes the full results, figures, and discussion.

## References

- [Maas et al. (2011), IMDb sentiment dataset](https://aclanthology.org/P11-1015/)
- [Sanh et al. (2019), DistilBERT](https://arxiv.org/abs/1910.01108)
- [DistilBERT SST-2 model card](https://huggingface.co/distilbert/distilbert-base-uncased-finetuned-sst-2-english)
- [Vaswani et al. (2017), attention and transformers](https://arxiv.org/abs/1706.03762)
- [Hoerl and Kennard (1970), Ridge regression](https://doi.org/10.1080/00401706.1970.10488634)
- [Scikit-learn Ridge documentation](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.Ridge.html)
- [Scikit-learn StandardScaler documentation](https://scikit-learn.org/stable/modules/generated/sklearn.preprocessing.StandardScaler.html)
