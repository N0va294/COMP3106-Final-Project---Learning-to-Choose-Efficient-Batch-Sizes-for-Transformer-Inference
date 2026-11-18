import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification

model_name = "distilbert/distilbert-base-uncased-finetuned-sst-2-english"

tokenizer = AutoTokenizer.from_pretrained(model_name) #loads text-processing rules and vocabulary

model = AutoModelForSequenceClassification.from_pretrained(model_name) #loads neural network and learned parameters

model.to("mps") #moves model to gpu.
model.eval() #switchs model to evaluation mode to which disables certain training behaviour.

def predict_batch(texts):
    #calls tokenizer, returns an object 
    inputs = tokenizer(
        texts,
        padding=True,
        #Note regarding padding: Reviews usually produce different numbers of tokens. A batch tensor 
        #needs equal-length rows, so padding extends shorter reviews to match the longest review in 
        #that batch, after truncation. For example, if three reviews contain 20, 35, and 50 tokens, 
        #the resulting tensor has shape (3, 50).
        truncation=True, #allows the tokenizer to cut off reviews that exceed max_length=512
        max_length=512,
        return_tensors="pt"
    )
    inputs = inputs.to("mps")#moves inputs to gpu.

    with torch.inference_mode(): #enters inference mode so that pytorch doesnt waste additional ressources to track data since only predictions are currently neccessary
        outputs = model(**inputs) #the ** allows all key value pairs to be passed as individual arguments
    predicted_ids = outputs.logits.argmax(dim=1)
    return predicted_ids.tolist()

    

# #set predicted label depending on predicted id, for this model, 0 is negative and 1 is positive
# predicted_label = "POSITIVE"

# if predicted_id == 0:
#     predicted_label = "NEGATIVE"

# print("Predicted sentiment:", predicted_label)
