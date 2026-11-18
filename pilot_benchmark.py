import json
import torch
import time
from inference import predict_batch, tokenizer
from datasets import load_from_disk

train_sample = load_from_disk("data/train")

pilot_sample = train_sample.select(range(100))

texts = list(pilot_sample["text"])

batch_sizes = [1, 4, 8, 16]

#use tokenizer to output non-padded tokens. 
#return_tensors="pt" deliberately omitted as we want seperate lists of token ID's to measure each reviews's length
encoded = tokenizer(
    texts,
    truncation=True,
    max_length=512,
    padding=False
)

token_lengths = []
#count token lengths to see how the length of a review affects batching performance
for ids in encoded["input_ids"]:
    token_lengths.append(len(ids))

def get_token_length(index):
    return token_lengths[index]

sorted_indices = sorted(
    range(len(texts)),
    key=get_token_length
)
short_indices = sorted_indices[0:50]
long_indices = sorted_indices[50:100]

short_texts = []

for index in short_indices:
    short_texts.append(texts[index])

long_texts = []

for index in long_indices:
    long_texts.append(texts[index])

mixed_texts = []

for i in range(25):
    mixed_texts.append(short_texts[i])
    mixed_texts.append(long_texts[i])

groups = {
    "short": short_texts,
    "long": long_texts,
    "mixed": mixed_texts
}

results = []
for group_name, group_texts in groups.items():
    for batch_size in batch_sizes:
        warmup_batch = group_texts[0:batch_size]
        for i in range(3):
            predict_batch(warmup_batch) #warmup to prevent additional time of initializing things for gpu from being included
        for trial in range(3):
            torch.mps.synchronize() #waits until previous GPU work finishes
            start_time = time.perf_counter()
            for start in range(0, len(group_texts), batch_size):
                batch = group_texts[start:(start + batch_size)]
                predictions = predict_batch(batch)
            torch.mps.synchronize()
            elapsed = time.perf_counter() - start_time
            results.append({
                "group": group_name,
                "batch_size": batch_size,
                "trial": trial + 1,
                "num_reviews": len(group_texts),
                "total_seconds": elapsed,
                "reviews_per_second": len(group_texts)/elapsed
                })
            print("Group:", group_name, "Batch size:", batch_size, "Trial:", trial + 1, "Total seconds:", elapsed)

with open("pilot_results.json", "w") as file:
    json.dump(results, file, indent=4)