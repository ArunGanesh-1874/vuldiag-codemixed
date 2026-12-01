import pickle, time
import numpy as np, torch

E = "/workspace/vuldiag/embeddings"
TOPN = 50
t0 = time.time()

words, vecs = [], []
with open(f"{E}/counter-fitted-vectors.txt", encoding="utf-8") as f:
    for line in f:
        parts = line.rstrip().split(" ")
        words.append(parts[0])
        vecs.append(np.asarray(parts[1:], dtype=np.float32))
emb = np.vstack(vecs)
print("Loaded:", emb.shape)

word2idx = {w: i for i, w in enumerate(words)}
X = torch.tensor(emb, device="cuda")
X = X / X.norm(dim=1, keepdim=True).clamp_min(1e-8)

nn_idx = np.zeros((len(words), TOPN + 1), dtype=np.int32)
nn_sim = np.zeros((len(words), TOPN + 1), dtype=np.float32)
for s in range(0, len(words), 4096):
    sims = X[s:s+4096] @ X.T
    v, i = sims.topk(TOPN + 1, dim=1)
    nn_idx[s:s+4096] = i.cpu().numpy()
    nn_sim[s:s+4096] = v.cpu().numpy()

np.save(f"{E}/embeddings.npy", emb)
np.save(f"{E}/nn.npy", nn_idx)
np.save(f"{E}/nn_sim.npy", nn_sim)
pickle.dump(word2idx, open(f"{E}/wordlist.pickle", "wb"))

for w in ["good", "bad", "movie", "hate", "beautiful"]:
    i = word2idx[w]
    nb = [(words[j], round(float(c), 2)) for j, c in zip(nn_idx[i][1:8], nn_sim[i][1:8])]
    print(f"{w:10s} -> {nb}")
print(f"Done in {time.time()-t0:.0f} s")
