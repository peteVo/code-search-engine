from datasets import load_dataset
from sentence_transformers import InputExample

def load_training_data():
    dataset = load_dataset("gonglinyuan/CoSQA", split="train")
    examples = [
        InputExample(texts=[item["doc"], item["code"]])
        for item in dataset
        if item["label"] == 1  # only use relevant pairs
    ]
    return examples
