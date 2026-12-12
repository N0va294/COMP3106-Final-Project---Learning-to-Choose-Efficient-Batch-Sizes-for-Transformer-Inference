"""This file's purpose is to select and save the training, validation,
and test reviews from IMDb. It uses a fixed random seed so the same
review pools can be recreated.
"""

from datasets import load_dataset
import random

dataset = load_dataset("stanfordnlp/imdb")# Access and load imdb dataset

train_data = dataset["train"] # Contains 25000 training reviews

test_data = dataset["test"] # Contains 25000 test reviews

# Prepare training and validation sets, seperates positive and negative in order to guarantee equal amounts of each type
negative_indices = []
positive_indices = []

for i in range(len(train_data)):
    if train_data[i]["label"] == 0:
        negative_indices.append(i)
    else: 
        positive_indices.append(i)

rng = random.Random(11)
rng.shuffle(negative_indices)
rng.shuffle(positive_indices)

train_negative = negative_indices[0:1000]
train_positive = positive_indices[0:1000]
val_negative = negative_indices[1000:1250]
val_positive = positive_indices[1000:1250]

train_indices = train_negative + train_positive
rng.shuffle(train_indices)

val_indices = val_negative + val_positive
rng.shuffle(val_indices)

# Prepare test set
test_negative_indices = []
test_positive_indices = []

for i in range(len(test_data)):
    if test_data[i]["label"] == 0:
        test_negative_indices.append(i)
    else:
        test_positive_indices.append(i)

rng.shuffle(test_negative_indices)
rng.shuffle(test_positive_indices)

test_negative = test_negative_indices[0:500]
test_positive = test_positive_indices[0:500]

test_indices = test_negative + test_positive
rng.shuffle(test_indices)

# Retrieve samples
train_sample = train_data.select(train_indices)
val_sample = train_data.select(val_indices)
test_sample = test_data.select(test_indices)

# Save samples to disk
train_sample.save_to_disk("data/train")
val_sample.save_to_disk("data/validation")
test_sample.save_to_disk("data/test")

