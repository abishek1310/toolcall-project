from datasets import load_dataset

ds = load_dataset("Salesforce/xlam-function-calling-60k", split="train")
ds = ds.shuffle(seed=42)

train = ds.select(range(10000))
test = ds.select(range(10000, 11000))

train.to_json("data/train.jsonl")
test.to_json("data/test.jsonl")

print(len(train), len(test))
print(train[0])