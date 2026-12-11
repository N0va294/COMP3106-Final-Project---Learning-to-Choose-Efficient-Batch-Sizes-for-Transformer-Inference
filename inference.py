import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification

model_name = "distilbert/distilbert-base-uncased-finetuned-sst-2-english"

tokenizer = AutoTokenizer.from_pretrained(model_name) # Loads text-processing rules and vocabulary

model = AutoModelForSequenceClassification.from_pretrained(model_name) # Loads neural network and learned parameters

model.to("mps") # Moves model to gpu.
model.eval() # Switchs model to evaluation mode to which disables certain training behaviour.

def predict_tokenized_batch(encoded_batch):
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
    return tokenizer(
        list(texts),
        truncation=True,
        max_length=512,
        padding=False
    )

def get_encoded_batch(encoded, indices):
    batch = {
        "input_ids": [],
        "attention_mask": []
    }

    for index in indices:
        batch["input_ids"].append(encoded["input_ids"][index])
        batch["attention_mask"].append(encoded["attention_mask"][index])

    return batch
