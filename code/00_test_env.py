import json, torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification

path = "/workspace/comixattack/models/xlmr_hinglish_sentiment"
print("GPU available:", torch.cuda.is_available(), "|", torch.cuda.get_device_name(0))

tok = AutoTokenizer.from_pretrained(path)
model = AutoModelForSequenceClassification.from_pretrained(path).cuda().eval()
print("Number of labels:", model.config.num_labels)
print("Label names:", model.config.id2label)

text = "yeh movie bahut acchi thi yaar"
enc = tok(text, return_tensors="pt").to("cuda")
with torch.no_grad():
    probs = torch.softmax(model(**enc).logits, dim=-1)[0].tolist()
print("Test sentence:", text)
print("Probabilities:", [round(p, 4) for p in probs])
print("Tokens:", tok.tokenize(text))

print("\ntraining_results.json:")
print(json.dumps(json.load(open(path + "/training_results.json")), indent=2)[:1500])
