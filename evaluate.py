"""This file's purpose is to compare the batching methods on the
test workloads. It measures processing speed, time-limit violations,
and classification accuracy, then saves the full results and
a summary of the comparisons.
"""

import json
import random

from datasets import load_from_disk
from sklearn.metrics import accuracy_score, f1_score

from inference import tokenize_reviews
from benchmarking import warm_up, run_workload


def save_json(filename, data):
    """Save results in the same format used earlier."""
    with open(filename, "w") as file:
        json.dump(data, file, indent=4)


def review_length(index):
    return len(test_encoded["input_ids"][index])


def make_workload(short_count, long_count):
    """
    Choose the requested numbers of short and long reviews.

    A review can appear in different workloads, but it cannot
    appear more than once inside the same workload.
    """
    indices = (
        rng.sample(short_indices, short_count)
        + rng.sample(long_indices, long_count)
    )

    rng.shuffle(indices)

    texts = []
    labels = []

    for index in indices:
        texts.append(test_texts[index])
        labels.append(int(test_labels[index]))

    return {
        "indices": indices,
        "short_count": short_count,
        "long_count": long_count,
        "texts": texts,
        "labels": labels
    }


def add_scores(result, labels, reference, time_limit):
    """
    Check that every review received a prediction.

    Calculate accuracy, F1, time-limit violations, and differences
    from processing the reviews individually.
    """
    violations = 0
    processed_reviews = 0
    runtime_error = 0.0

    for batch in result["batches"]:
        processed_reviews += batch["batch_size"]

        if batch["seconds"] > time_limit:
            violations += 1

        # Only the learned method records predicted batch durations.
        if batch["predicted_seconds"] is not None:
            runtime_error += abs(
                batch["seconds"] - batch["predicted_seconds"]
            )

    predictions = result["predictions"]

    # Stop if a run has missing predictions or an incorrect review count.
    if (
        processed_reviews != len(labels)
        or len(predictions) != len(labels)
        or None in predictions
    ):
        raise RuntimeError(
            "The run did not return one prediction per review."
        )

    result["num_batches"] = len(result["batches"])
    result["violations"] = violations
    result["violation_rate"] = violations / result["num_batches"]

    result["accuracy"] = float(
        accuracy_score(labels, predictions)
    )

    result["macro_f1"] = float(
        f1_score(
            labels,
            predictions,
            labels=[0, 1],
            average="macro",
            zero_division=0
        )
    )

    # Compare predictions for the SAME reviews in their original order.
    changes = 0

    for index in range(len(labels)):
        if predictions[index] != reference[index]:
            changes += 1

    result["label_changes"] = changes

    if result["method"] == "learned":
        result["runtime_mae_seconds"] = (
            runtime_error / result["num_batches"]
        )
    else:
        result["runtime_mae_seconds"] = None


def summarize_runs(runs):
    """Combine the three repeated measurements for one method."""
    total_seconds = 0.0
    total_reviews = 0
    total_batches = 0
    violations = 0
    accuracy = 0.0
    macro_f1 = 0.0
    label_changes = 0
    runtime_error = 0.0

    for run in runs:
        total_seconds += run["total_seconds"]
        total_reviews += run["num_reviews"]
        total_batches += run["num_batches"]
        violations += run["violations"]
        accuracy += run["accuracy"]
        macro_f1 += run["macro_f1"]
        label_changes += run["label_changes"]

        # Multiply each mean error by its batch count before combining
        # runs, since different runs can contain different batch counts.
        if run["runtime_mae_seconds"] is not None:
            runtime_error += (
                run["runtime_mae_seconds"] * run["num_batches"]
            )

    summary = {
        "mean_seconds": total_seconds / len(runs),
        "reviews_per_second": total_reviews / total_seconds,
        "violation_rate": violations / total_batches,
        "accuracy": accuracy / len(runs),
        "macro_f1": macro_f1 / len(runs),
        "label_changes_across_trials": label_changes,
        "runtime_mae_seconds": None
    }

    if runs[0]["method"] == "learned":
        summary["runtime_mae_seconds"] = (
            runtime_error / total_batches
        )

    return summary


# The settings have already been chosen using validation data.
test_sample = load_from_disk("data/test")

test_texts = list(test_sample["text"])
test_labels = list(test_sample["label"])

with open("baseline_choices.json") as file:
    settings = json.load(file)

rng = random.Random(11)


# Use token lengths to construct the test workloads.
# Each measured run will still include its own tokenization time.
test_encoded = tokenize_reviews(test_texts)

sorted_indices = sorted(
    range(len(test_texts)),
    key=review_length
)

midpoint = len(sorted_indices) // 2

short_indices = sorted_indices[:midpoint]
long_indices = sorted_indices[midpoint:]


# Every workload contains 500 reviews.
workloads = {
    "balanced_length": make_workload(250, 250),
    "mostly_short": make_workload(400, 100),
    "mostly_long": make_workload(100, 400)
}


# Save which reviews were selected so we can reproduce the comparison.
manifest = {}

for name, workload in workloads.items():
    manifest[name] = {
        "indices": workload["indices"],
        "short_count": workload["short_count"],
        "long_count": workload["long_count"],
        "labels": workload["labels"]
    }

save_json("test_workloads.json", manifest)


methods = ["individual", "fixed", "length_grouped", "learned"]

results = []
summaries = []

warm_up(test_texts)


for workload_name, workload in workloads.items():
    for limit_name, selected in settings.items():
        time_limit = selected["time_limit_seconds"]

        grouped_runs = {}

        for method in methods:
            grouped_runs[method] = []

        for trial in range(3):
            # Change which method runs first between trials.
            trial_methods = methods[trial:] + methods[:trial]

            current_runs = {}

            for method in trial_methods:
                if method == "individual":
                    result = run_workload(
                        workload["texts"],
                        "fixed",
                        batch_size=1
                    )

                elif method == "learned":
                    result = run_workload(
                        workload["texts"],
                        "learned",
                        time_limit_seconds=time_limit
                    )

                else:
                    # Retrieve the batch size selected during validation.
                    result = run_workload(
                        workload["texts"],
                        method,
                        batch_size=selected[method]
                    )

                result["method"] = method
                result["workload"] = workload_name
                result["limit"] = limit_name
                result["time_limit_seconds"] = time_limit
                result["trial"] = trial + 1

                current_runs[method] = result

            # Wait until all four methods finish before comparing their
            # predictions, since individual processing may not run first.
            reference = current_runs["individual"]["predictions"]

            for method in methods:
                result = current_runs[method]

                add_scores(
                    result,
                    workload["labels"],
                    reference,
                    time_limit
                )

                results.append(result)
                grouped_runs[method].append(result)

                print(
                    workload_name,
                    limit_name,
                    method,
                    "Trial:", trial + 1,
                    "Seconds:", round(result["total_seconds"], 3),
                    "Violations (%):",
                    round(result["violation_rate"] * 100, 2),
                    "Label changes:", result["label_changes"]
                )

            # Save each completed group of runs as we go.
            save_json("test_results.json", results)

        for method in methods:
            summary = summarize_runs(grouped_runs[method])

            summary["workload"] = workload_name
            summary["limit"] = limit_name
            summary["method"] = method
            summary["time_limit_seconds"] = time_limit

            summaries.append(summary)

        save_json("test_summary.json", summaries)


print("\nFINAL SUMMARY")

for summary in summaries:
    print(
        summary["workload"],
        summary["limit"],
        summary["method"],
        "Reviews/s:", round(summary["reviews_per_second"], 2),
        "Violations (%):",
        round(summary["violation_rate"] * 100, 2),
        "Accuracy:", round(summary["accuracy"], 3),
        "F1:", round(summary["macro_f1"], 3),
        "Label changes:", summary["label_changes_across_trials"]
    )