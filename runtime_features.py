def batch_features(batch_size, max_length):
    """
    Return the four numbers used to predict a batch's processing time.

    batch_size: Number of reviews in the batch.
    max_length: Longest token sequence in the batch, after truncation.

    Training and prediction must use these features in the same order.
    """
    return [
        batch_size,
        max_length,
        batch_size * max_length,
        batch_size * max_length ** 2,  # ** means exponentiation.
    ]