"""This file's purpose is to load the sentiment classifier and its
tokenizer. It provides functions for tokenizing reviews, selecting
tokenized batches, and predicting positive or negative sentiment.
"""

import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification

model_name = "distilbert/distilbert-base-uncased-finetuned-sst-2-english"

tokenizer = AutoTokenizer.from_pretrained(model_name) # Loads text-processing rules and vocabulary

model = AutoModelForSequenceClassification.from_pretrained(model_name) # Loads neural network and learned parameters

model.to("mps") # Moves model to gpu.
model.eval() # Switchs model to evaluation mode to which disables certain training behaviour.

def predict_tokenized_batch(encoded_batch):
    """This function predicts sentiment for reviews that are already tokenized.
    It pads them to the longest review in the batch, converts the inputs
    to PyTorch tensors, and runs the classifier on the MPS GPU in inference
    mode. It returns one number per review: 0 for negative and 1 for positive.
    """
    inputs = tokenizer.pad(
        encoded_batch,
        padding=True,
        return_tensors="pt"
    )
    inputs = inputs.to("mps")# Moves inputs to gpu.

    with torch.inference_mode(): # Enters inference mode so that pytorch doesnt waste additional ressources to track data since only predictions are currently neccessary
        outputs = model(**inputs) # The ** allows all key value pairs to be passed as individual arguments
    predicted_ids = outputs.logits.argmax(dim=1)
    return predicted_ids.tolist()

def tokenize_reviews(texts):
    """This function takes a collection of review strings and converts them
    into token IDs and attention masks. It limits each review to 512 tokens
    and returns the results as unpadded lists in a dictionary-like object,
    so review lengths can be checked before choosing a batch.
    """
    return tokenizer(
        list(texts),
        truncation=True,
        max_length=512,
        padding=False
    )

def get_encoded_batch(encoded, indices):
    """This function selects tokenized reviews using the supplied indices.
    It builds and returns a dictionary containing their token IDs and
    attention masks, keeping them in the order given by indices. This
    allows batches to be formed without tokenizing the reviews again.
    """
    batch = {
        "input_ids": [],
        "attention_mask": []
    }

    for index in indices:
        batch["input_ids"].append(encoded["input_ids"][index])
        batch["attention_mask"].append(encoded["attention_mask"][index])

    return batch
