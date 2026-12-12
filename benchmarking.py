"""This file's purpose is to run the batching methods and measure
their processing times. It keeps the shared timing and workload
code in one place and restores prediction order after reviews
have been sorted by length.
"""

import time
import torch

from inference import (
    tokenize_reviews,
    predict_tokenized_batch,
    get_encoded_batch
)
from batch_selector import select_batch_size


def warm_up(texts):
    """Run a few batches before we start recording times."""
    encoded = tokenize_reviews(texts[:16])

    for batch_size in [1, 4, 8, 16]:
        if batch_size > len(encoded["input_ids"]):
            continue

        batch = get_encoded_batch(
            encoded,
            list(range(batch_size))
        )

        for repeat in range(3):
            predict_tokenized_batch(batch)

    torch.mps.synchronize()


def run_workload(texts, method, batch_size=1, time_limit_seconds=None):
    """
    Process every review and return timings and predictions.

    method: "fixed", "length_grouped", or "learned".
    batch_size: Used by the two fixed-size methods.
    time_limit_seconds: Required by the learned selector.

    Overall time includes tokenization, ordering, and batch selection.
    Individual batch times cover padding, transfers, and prediction.
    """
    torch.mps.synchronize()
    total_start = time.perf_counter()

    encoded = tokenize_reviews(texts)
    order = list(range(len(texts)))

    if method == "length_grouped":
        def review_length(index):
            return len(encoded["input_ids"][index])

        order = sorted(order, key=review_length)

    # Store predictions in the original review order, even when
    # we sort reviews into batches based on their lengths.
    predictions = [None] * len(texts)

    batches = []
    start = 0

    while start < len(order):
        predicted_seconds = None

        if method == "learned":
            current_size, predicted_seconds = select_batch_size(
                encoded,
                start,
                time_limit_seconds
            )
        else:
            # The final batch may contain fewer reviews.
            current_size = min(batch_size, len(order) - start)

        indices = order[start:start + current_size]
        batch = get_encoded_batch(encoded, indices)

        torch.mps.synchronize()
        batch_start = time.perf_counter()

        batch_predictions = predict_tokenized_batch(batch)

        torch.mps.synchronize()
        batch_seconds = time.perf_counter() - batch_start

        # Match each prediction to its original review.
        for position in range(len(indices)):
            original_index = indices[position]
            predictions[original_index] = batch_predictions[position]

        batches.append({
            "batch_size": len(indices),
            "seconds": batch_seconds,
            "predicted_seconds": predicted_seconds
        })

        start += current_size

    total_seconds = time.perf_counter() - total_start

    return {
        "num_reviews": len(texts),
        "total_seconds": total_seconds,
        "reviews_per_second": len(texts) / total_seconds,
        "predictions": predictions,
        "batches": batches
    }