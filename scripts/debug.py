import torch

d = torch.load("data/datasets/dataset_phase4.pt")

print(d["model_name"], d["max_length"], d["pause_vocab_size"])
print("num samples:", len(d["samples"]))

s = d["samples"][0]
print(s["id"], s["label"], s["input_ids"].shape, s["pause_bin_ids"].shape)
print("pause bins unique count:", len(set(s["pause_bin_ids"].tolist())))
