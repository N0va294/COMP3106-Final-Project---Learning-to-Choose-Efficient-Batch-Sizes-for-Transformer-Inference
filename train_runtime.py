"""This file's purpose is to train the runtime predictor using the
saved batch timings. It compares Ridge models using validation error
and saves the selected predictor, time allowance, and time limits.
"""

import json
import joblib
import numpy as np

from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import mean_absolute_error

from runtime_features import batch_features


# Load the batch measurements collected earlier.
# json.load() converts the file contents back into Python lists/dictionaries.
with open("train_timings.json") as file:
    train_records = json.load(file)

with open("val_timings.json") as file:
    val_records = json.load(file)


def make_dataset(records):
    """
    Convert timing records into model inputs and training targets.

    Each input row contains [B, L, B*L, B*L^2].
    Its target is the mean measured batch duration, in seconds.
    """
    features = []
    targets = []

    for record in records:
        features.append(
            batch_features(
                record["batch_size"],
                record["max_length"]
            )
        )

        # The collector already averaged the three timed repetitions.
        targets.append(record["mean_seconds"])

    # Convert the lists into numerical arrays for scikit-learn.
    # dtype=float stores their entries as floating-point numbers.
    return (
        np.array(features, dtype=float),
        np.array(targets, dtype=float)
    )


# Python unpacks the two returned arrays into these two variables.
X_train, y_train = make_dataset(train_records)
X_val, y_val = make_dataset(val_records)

print("Training batches:", len(train_records))
print("Validation batches:", len(val_records))


# These variables remember the best candidate found so far.
best_model = None
best_alpha = None

# Positive infinity ensures the first finite error beats this starting value.
best_error = float("inf")


for alpha in [0.01, 0.1, 1.0, 10.0, 100.0]:
    # Construct a NEW pipeline for this particular alpha.
    # StandardScaler prepares the features; Ridge predicts batch duration.
    candidate = make_pipeline(
        StandardScaler(),
        Ridge(alpha=alpha)
    )

    # Learn scaling statistics and regression weights from TRAINING data.
    candidate.fit(X_train, y_train)

    # Predict validation durations using the learned settings.
    predictions = candidate.predict(X_val)

    # Linear regression can produce zero or negative predictions.
    # Use a small positive floor because later we divide by predicted time.
    # np.maximum() applies this comparison to every array entry.
    predictions = np.maximum(predictions, 0.000001)

    error = mean_absolute_error(y_val, predictions)

    # The calculations use seconds; multiplying by 1000 displays milliseconds.
    print("Alpha:", alpha, "Validation MAE (ms):", error * 1000)

    if error < best_error:
        best_error = error
        best_alpha = alpha

        # Keep the fitted pipeline, including its scaler and learned weights.
        best_model = candidate


# Calculate the selected model's predictions for the validation batches.
val_predictions = np.maximum(
    best_model.predict(X_val),
    0.000001
)


# Measure how much individual validation runs exceeded their predictions.
# Use all three repetitions to include variation between repeated runs.
underestimates = []

for index in range(len(val_records)):
    predicted_time = val_predictions[index]

    for measured_time in val_records[index]["times_seconds"]:
        underestimate = measured_time - predicted_time

        # Keep underestimates. Replace overestimates with zero.
        underestimates.append(max(0.0, underestimate))


# Choose the 95th percentile as a safety allowance.
# This is based on validation observations, not a future-time guarantee.
safety_seconds = float(np.quantile(underestimates, 0.95))


# Save the fitted pipeline and the settings needed by the batch selector.
# This dictionary contains a trained Python object, so we use joblib.
joblib.dump(
    {
        "model": best_model,
        "alpha": best_alpha,
        "safety_seconds": safety_seconds,
        "min_prediction_seconds": 0.000001,
        "feature_order": ["B", "L", "B*L", "B*L^2"]
    },
    "runtime_predictor.joblib"
)


print("Selected alpha:", best_alpha)
print("Validation MAE (ms):", best_error * 1000)
print("Safety allowance (ms):", safety_seconds * 1000)
print("Mean validation batch duration (ms):", y_val.mean() * 1000)
print("Saved runtime_predictor.joblib")

# Use validation measurements to choose our two batch time limits.
size_4_times = []
size_16_times = []

for record in val_records:
    if record["batch_size"] == 4:
        # extend() adds each of the three durations to the list.
        # append() would instead add the entire list as one item.
        size_4_times.extend(record["times_seconds"])

    elif record["batch_size"] == 16:
        size_16_times.extend(record["times_seconds"])


# Use the 95th percentile rather than the average so the limits
# also account for some of the slower validation batches.
time_limits = {
    "strict": float(np.quantile(size_4_times, 0.95)),
    "relaxed": float(np.quantile(size_16_times, 0.95))
}


# Save durations in seconds, matching the units used by the selector.
with open("time_limits.json", "w") as file:
    json.dump(time_limits, file, indent=4)


print("Strict batch time limit (ms):", time_limits["strict"] * 1000)
print("Relaxed batch time limit (ms):", time_limits["relaxed"] * 1000)