"""This file's purpose is to collect timings for individual batches 
and records token length rather than the time it takes for all batches of a group of 
50 reviews"""

import json
import random
import time
import torch
from datasets import load_from_disk
from inference import (
    tokenize_reviews,
    predict_tokenized_batch,
    get_encoded_batch
)

train_sample = load_from_disk("data/train")
val_sample = load_from_disk("data/validation")

train_encoded = tokenize_reviews(train_sample["text"])
val_encoded = tokenize_reviews(val_sample["text"])

def measure_batch(encoded_batch):
    """This function measures how long one tokenized batch takes to process.
    It waits for the GPU before starting and stopping the timer, then
    returns the elapsed time in seconds. This includes padding, input
    transfers, inference, and reading the predictions.
    """
    torch.mps.synchronize()
    start_time = time.perf_counter()
    predict_tokenized_batch(encoded_batch)
    torch.mps.synchronize()
    elapsed_time = time.perf_counter() - start_time
    return elapsed_time

def get_length_groups(encoded):
    """This function sorts reviews by their number of tokens and splits
    them into shorter and longer halves. It returns two lists of review
    indices, so the reviews can be selected from encoded later.
    """
    def review_length(index):
        """Return the number of tokens in the review at the given index."""
        return len(encoded["input_ids"][index])

    sorted_indices = sorted(
        range(len(encoded["input_ids"])),
        key=review_length
    )
    midpoint = len(sorted_indices) // 2
    short_indices = sorted_indices[0:midpoint]
    long_indices = sorted_indices[midpoint:]
    return short_indices, long_indices

train_short, train_long = get_length_groups(train_encoded)
val_short, val_long = get_length_groups(val_encoded)

rng = random.Random(11)

def sample_batch_indices(short_indices, long_indices, batch_size, group):
    """This function randomly selects review indices for one batch.
    The group should be short, long, or mixed. For the sizes used here,
    mixed batches take half their reviews from each pool. A mixed batch
    of one review samples from the combined pools. It returns the
    selected indices in a list.
    """
    if group == "short":
        return rng.sample(short_indices, batch_size)
    if group == "long":
        return rng.sample(long_indices, batch_size)
    if group == "mixed" and batch_size > 1:
        return rng.sample(short_indices, batch_size // 2) + rng.sample(long_indices, batch_size // 2)
    if group == "mixed" and batch_size == 1:
        return rng.sample(short_indices + long_indices, batch_size)

def collect_timings(encoded, short_indices, long_indices, batches_per_case):
    """This function collects timing records for the tokenized reviews.
    batches_per_case sets how many batches to sample for each combination
    of batch size and length group. It shuffles the measurement order,
    warms up each batch three times, and measures it three times.

    It returns a list of records containing each batch's group, indices,
    size, longest token length, individual times, and mean time in seconds.
    """
    batch_specs = []

    # Select the batches before starting any measurements.
    for batch_size in [1, 4, 8, 16]:
        for group in ["short", "long", "mixed"]:
            for example in range(batches_per_case):
                indices = sample_batch_indices(
                    short_indices,
                    long_indices,
                    batch_size,
                    group
                )

                batch_specs.append({
                    "group": group,
                    "indices": indices
                })

    # Mix measurement order so sizes and groups aren't always run in blocks.
    rng.shuffle(batch_specs)

    records = []

    for spec in batch_specs:
        indices = spec["indices"]
        batch = get_encoded_batch(encoded, indices)

        # Find the longest review in this batch, before padding.
        lengths = []
        for ids in batch["input_ids"]:
            lengths.append(len(ids))

        longest_length = max(lengths)

        # Warm up this particular batch shape before measuring it.
        for warmup in range(3):
            predict_tokenized_batch(batch)

        times = []
        for trial in range(3):
            times.append(measure_batch(batch))

        records.append({
            "group": spec["group"],
            "indices": indices,
            "batch_size": len(indices),
            "max_length": longest_length,
            "times_seconds": times,
            "mean_seconds": sum(times) / len(times)
        })

    return records

print("Collecting training timings...")

train_records = collect_timings(
    train_encoded,
    train_short,
    train_long,
    10
)

with open("train_timings.json", "w") as file:
    json.dump(train_records, file, indent=4)

print("Saved training batches:", len(train_records))

print("Collecting validation timings...")

val_records = collect_timings(
    val_encoded,
    val_short,
    val_long,
    4
)

with open("val_timings.json", "w") as file:
    json.dump(val_records, file, indent=4)

print("Saved validation batches:", len(val_records))