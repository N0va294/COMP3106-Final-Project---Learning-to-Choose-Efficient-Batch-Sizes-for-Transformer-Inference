"""This file's purpose is to choose fixed batch sizes for the
original-order and length-grouped methods. It compares validation
runs to find the sizes that give the highest throughput while
meeting the time-limit goal.
"""

import json

from datasets import load_from_disk
from benchmarking import warm_up, run_workload


def throughput(candidate):
    """Return the processing rate that max() should compare."""
    return candidate["reviews_per_second"]


def fallback_order(candidate):
    """
    Compare violation rates first.
    For equal rates, prefer higher throughput.
    """
    # min() compares the first number, then the second if needed.
    # Negating throughput makes faster options win a tie.
    return (
        candidate["violation_rate"],
        -candidate["reviews_per_second"]
    )


val_sample = load_from_disk("data/validation")
texts = list(val_sample["text"])

with open("time_limits.json") as file:
    time_limits = json.load(file)


# Each case represents one method and batch size to measure.
cases = []

for method in ["fixed", "length_grouped"]:
    for batch_size in [1, 4, 8, 16]:
        cases.append({
            "method": method,
            "batch_size": batch_size,
            "runs": []
        })


warm_up(texts)

for trial in range(3):
    # Change the order between trials so the same case
    # does not always run first or last.
    offset = trial * 3
    trial_cases = cases[offset:] + cases[:offset]

    for case in trial_cases:
        result = run_workload(
            texts,
            case["method"],
            batch_size=case["batch_size"]
        )

        case["runs"].append(result)

        print(
            case["method"],
            "Batch size:", case["batch_size"],
            "Trial:", trial + 1,
            "Seconds:", round(result["total_seconds"], 3)
        )


# Save the measurements before choosing settings.
with open("validation_runs.json", "w") as file:
    json.dump(cases, file, indent=4)


choices = {}
comparisons = []

for limit_name, time_limit in time_limits.items():
    choices[limit_name] = {
        "time_limit_seconds": time_limit
    }

    for method in ["fixed", "length_grouped"]:
        candidates = []

        for case in cases:
            if case["method"] != method:
                continue

            total_seconds = 0.0
            total_reviews = 0
            num_batches = 0
            violations = 0

            # Combine measurements from the three trials.
            for run in case["runs"]:
                total_seconds += run["total_seconds"]
                total_reviews += run["num_reviews"]

                for batch in run["batches"]:
                    num_batches += 1

                    if batch["seconds"] > time_limit:
                        violations += 1

            candidate = {
                "limit": limit_name,
                "method": method,
                "batch_size": case["batch_size"],
                "reviews_per_second": total_reviews / total_seconds,
                "num_batches": num_batches,
                "violations": violations,
                "violation_rate": violations / num_batches
            }

            candidates.append(candidate)

        eligible = []

        for candidate in candidates:
            if candidate["violation_rate"] <= 0.05:
                eligible.append(candidate)

        # A nonempty list counts as True in an if statement.
        if eligible:
            best = max(eligible, key=throughput)
        else:
            # If every size exceeds 5%, prefer the lowest violation rate.
            best = min(candidates, key=fallback_order)
            print(
                limit_name,
                method,
                ": No size met the 5% rule."
            )

        choices[limit_name][method] = best["batch_size"]
        comparisons.extend(candidates)

        print(
            limit_name,
            method,
            "Selected size:", best["batch_size"],
            "Reviews/s:", round(best["reviews_per_second"], 2),
            "Violations (%):",
            round(best["violation_rate"] * 100, 2)
        )


with open("baseline_choices.json", "w") as file:
    json.dump(choices, file, indent=4)

with open("validation_comparisons.json", "w") as file:
    json.dump(comparisons, file, indent=4)