"""Predict val and test with one checkpoint on CPU and save probabilities.
Usage (from the repo): DERMA_DEVICE=cpu uv run python ../results/vignette_predict.py RUN_NAME
"""
import json, sys, numpy as np, torch
torch.set_num_threads(6)
from derma_mnist.config import MODELING_CONTRACT_PATH
from derma_mnist.model import load_checkpoint
from derma_mnist.model_contract import ModelingContract
name = sys.argv[1]
c = ModelingContract.load(MODELING_CONTRACT_PATH); b, px = c.read("data/images.parquet", "data/pixels.npy")
s = json.load(open("data/split.json"))
m = load_checkpoint(f"../results/{name}/derma_cnn.pt")["model"].cpu().eval()
for sp in ("val", "test"):
    idx = np.array(s[f"{sp}_idx"])
    np.save(f"../results/vignette/proba_{name}_{sp}.npy", m.predict_proba(c.feature_matrix(px, idx), 64))
    print(name, sp, "done", flush=True)
