"""This file's purpose is to choose how many reviews to process in
the next batch. It uses predicted processing times to select the
batch size with the highest predicted reviews per second while
keeping its predicted time plus the allowance within the time limit.
"""

import joblib
from runtime_features import batch_features


# Load the predictor.
saved_predictor = joblib.load("runtime_predictor.joblib")

runtime_model = saved_predictor["model"]
safety_seconds = saved_predictor["safety_seconds"]
min_prediction_seconds = saved_predictor["min_prediction_seconds"]


def select_batch_size(encoded, start, time_limit_seconds):
    """
    Choose how many reviews to process next.

    encoded: Tokenized reviews, without padding.
    start: Index of the next review that has not been processed.
    time_limit_seconds: Target maximum processing time for one batch.

    Return the chosen batch size and its predicted duration in seconds.
    Call this function only while there are reviews left to process.
    """
    remaining = len(encoded["input_ids"]) - start

    candidate_sizes = []
    features = []

    for batch_size in [1, 4, 8, 16]:
        # Only consider sizes that fit the number of reviews remaining.
        if batch_size > remaining:
            continue

        # Each candidate starts at the same review.
        # For example, size 4 considers the next four reviews together.
        candidate_reviews = encoded["input_ids"][
            start:start + batch_size
        ]

        lengths = []

        for ids in candidate_reviews:
            lengths.append(len(ids))

        longest_length = max(lengths)

        candidate_sizes.append(batch_size)
        features.append(
            batch_features(batch_size, longest_length)
        )

    # Predict all candidate durations with one call.
    # Each row in features describes one possible batch.
    predicted_times = runtime_model.predict(features)

    # If no option is predicted to fit the limit, process one review.
    # It may still exceed the limit; we will record actual violations later.
    best_batch_size = 1
    best_predicted_seconds = max(
        float(predicted_times[0]),
        min_prediction_seconds
    )
    best_rate = -1.0

    for index in range(len(candidate_sizes)):
        batch_size = candidate_sizes[index]

        predicted_seconds = max(
            float(predicted_times[index]),
            min_prediction_seconds
        )

        # Leave some extra time for prediction error and variation
        # between repeated runs.
        time_with_allowance = predicted_seconds + safety_seconds

        if time_with_allowance <= time_limit_seconds:
            predicted_rate = batch_size / predicted_seconds

            if predicted_rate > best_rate:
                best_rate = predicted_rate
                best_batch_size = batch_size
                best_predicted_seconds = predicted_seconds

    return best_batch_size, best_predicted_seconds