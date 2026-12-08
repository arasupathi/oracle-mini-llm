"""Tokenizer (BPE) + tiny GPT trained on corpus.txt. Exports everything the page needs."""
import re, json, math, base64, time, collections, sys
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
torch.manual_seed(7); torch.set_num_threads(2)

VOCAB, D, L, H, CTX = 512, int(sys.argv[1]) if len(sys.argv) > 1 else 64, 2, 4, 128
STEPS, BATCH, LR = int(sys.argv[2]) if len(sys.argv) > 2 else 2500, 32, 3e-3
text = open("corpus.txt").read()
docs = text.split("\n\n")

# ---------- 1. tokenizer: byte-pair encoding learned from the corpus ----------
WORD = re.compile(r" ?[A-Za-z0-9_]+|[^A-Za-z0-9_]")
chars = sorted(set(text))
vocab = list(chars)
wf = collections.Counter(WORD.findall(text))
words = {w: list(w) for w in wf}
merges = []
while len(vocab) < VOCAB:
    pairs = collections.Counter()
    for w, sym in words.items():
        for a, b in zip(sym, sym[1:]): pairs[(a, b)] += wf[w]
    if not pairs: break
    (a, b), _ = max(pairs.items(), key=lambda kv: (kv[1], kv[0]))
    merges.append([a, b]); vocab.append(a + b)
    for w, sym in words.items():
        i, out = 0, []
        while i < len(sym):
            if i + 1 < len(sym) and sym[i] == a and sym[i + 1] == b: out.append(a + b); i += 2
            else: out.append(sym[i]); i += 1
        words[w] = out
tid = {t: i for i, t in enumerate(vocab)}
rank = {tuple(m): i for i, m in enumerate(merges)}
def encode(s):
    ids = []
    for w in WORD.findall(s):
        sym = [c for c in w if c in tid]
        while len(sym) > 1:
            best = min(((rank.get((x, y), 1e9), i) for i, (x, y) in enumerate(zip(sym, sym[1:]))))
            if best[0] == 1e9: break
            i = best[1]; sym[i:i + 2] = [sym[i] + sym[i + 1]]
        ids += [tid[x] for x in sym]
    return ids
def decode(ids): return "".join(vocab[i] for i in ids)

nval = len(docs) // 10
train_ids = torch.tensor(encode("\n\n".join(docs[:-nval])))
val_ids = torch.tensor(encode("\n\n".join(docs[-nval:])))
print("vocab", len(vocab), "train tokens", len(train_ids), "val tokens", len(val_ids))

# ---------- 2. the model: a small GPT ----------
class Block(nn.Module):
    def __init__(s):
        super().__init__()
        s.ln1, s.ln2 = nn.LayerNorm(D), nn.LayerNorm(D)
        s.qkv, s.proj = nn.Linear(D, 3 * D), nn.Linear(D, D)
        s.fc1, s.fc2 = nn.Linear(D, 4 * D), nn.Linear(4 * D, D)
    def forward(s, x):
        B, T, _ = x.shape
        q, k, v = s.qkv(s.ln1(x)).view(B, T, 3, H, D // H).permute(2, 0, 3, 1, 4)
        att = (q @ k.transpose(-1, -2)) / math.sqrt(D // H)
        att = att.masked_fill(torch.triu(torch.ones(T, T, dtype=torch.bool), 1), float("-inf")).softmax(-1)
        x = x + s.proj((att @ v).transpose(1, 2).reshape(B, T, D))
        return x + s.fc2(F.gelu(s.fc1(s.ln2(x)), approximate="tanh"))
class GPT(nn.Module):
    def __init__(s):
        super().__init__()
        s.tok, s.pos = nn.Embedding(len(vocab), D), nn.Embedding(CTX, D)
        s.blocks = nn.ModuleList(Block() for _ in range(L)); s.lnf = nn.LayerNorm(D)
        for p in s.parameters():
            if p.dim() > 1: nn.init.normal_(p, std=0.05)
    def forward(s, idx):
        x = s.tok(idx) + s.pos(torch.arange(idx.shape[1]))
        for b in s.blocks: x = b(x)
        return s.lnf(x) @ s.tok.weight.T          # output layer shares the token embedding table
m = GPT()
nparams = sum(p.numel() for p in m.parameters())
print("parameters", nparams)

def batch(ids):
    ix = torch.randint(len(ids) - CTX - 1, (BATCH,))
    return torch.stack([ids[i:i + CTX] for i in ix]), torch.stack([ids[i + 1:i + CTX + 1] for i in ix])
def loss_on(ids, n=8):
    m.eval()
    with torch.no_grad(): v = sum(F.cross_entropy(m(x).flatten(0, 1), y.flatten()).item() for x, y in (batch(ids) for _ in range(n))) / n
    m.train(); return v
PROMPT = "ERROR: ORA-01555\n"
def sample(n=60, temp=0.5, seed=1):
    g = torch.Generator().manual_seed(seed); ids = encode(PROMPT); m.eval()
    with torch.no_grad():
        for _ in range(n):
            p = (m(torch.tensor([ids[-CTX:]]))[0, -1] / temp).softmax(-1)
            ids.append(torch.multinomial(p, 1, generator=g).item())
    m.train(); return decode(ids[len(encode(PROMPT)):])

# three individual parameters we follow through training
undo = tid.get(" undo", 100)
watch = {"token embedding of \" undo\", number 1 of %d" % D: lambda: m.tok.weight[undo, 0].item(),
         "attention weight, layer 1, row 1, column 1": lambda: m.blocks[0].qkv.weight[0, 0].item(),
         "output bias of layer 2 feed-forward, number 1": lambda: m.blocks[1].fc2.bias[0].item()}

# ---------- 3. training loop ----------
opt = torch.optim.AdamW(m.parameters(), lr=LR, weight_decay=0.01)
SNAP = [0, 20, 60, 150, 400, 1000, STEPS]
log = {"step": [], "train": [], "val": [], "watch": {k: [] for k in watch}, "snaps": []}
t0 = time.time(); ema = None
for step in range(STEPS + 1):
    if step in SNAP:
        log["snaps"].append({"step": step, "train": loss_on(train_ids), "val": loss_on(val_ids), "text": sample()})
        print(step, log["snaps"][-1]["train"], repr(log["snaps"][-1]["text"][:90]), flush=True)
    if step == STEPS: break
    for g in opt.param_groups: g["lr"] = LR * min(1, (step + 1) / 50) * (0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * step / STEPS)))
    x, y = batch(train_ids)
    loss = F.cross_entropy(m(x).flatten(0, 1), y.flatten())
    opt.zero_grad(); loss.backward(); opt.step()
    ema = loss.item() if ema is None else 0.9 * ema + 0.1 * loss.item()
    if step % 20 == 0:
        log["step"].append(step); log["train"].append(round(ema, 4)); log["val"].append(round(loss_on(val_ids, 2), 4))
        for k, f in watch.items(): log["watch"][k].append(round(f(), 5))
secs = time.time() - t0
log["step"].append(STEPS); log["train"].append(round(loss_on(train_ids), 4)); log["val"].append(round(loss_on(val_ids), 4))
for k, f in watch.items(): log["watch"][k].append(round(f(), 5))

# ---------- 4. export ----------
layout, flat = [], []
for name, p in m.named_parameters():
    layout.append({"name": name, "shape": list(p.shape), "n": p.numel()}); flat.append(p.detach().numpy().astype(np.float16).ravel())
flat = np.concatenate(flat)
# make torch use the same rounded weights the browser gets, so both sides can be compared exactly
off = 0
with torch.no_grad():
    for p in m.parameters():
        p.copy_(torch.tensor(flat[off:off + p.numel()].astype(np.float32)).view_as(p)); off += p.numel()
m.eval()
test = "ERROR: ORA-00257\nDATABASE:"
with torch.no_grad(): ref = m(torch.tensor([encode(test)]))[0, -1]
meta = json.load(open("corpus_meta.json"))
out = {"cfg": {"V": len(vocab), "D": D, "L": L, "H": H, "CTX": CTX, "params": nparams, "steps": STEPS, "batch": BATCH, "lr": LR,
               "secs": round(secs), "train_tokens": len(train_ids), "val_tokens": len(val_ids), "nchars": len(chars)},
       "vocab": vocab, "merges": merges, "layout": layout, "log": log, "corpus": meta,
       "ref": {"text": test, "ids": encode(test), "top": [[int(i), round(float(ref[i]), 4)] for i in ref.topk(5).indices]},
       "w": base64.b64encode(flat.tobytes()).decode()}
json.dump(out, open("model.json", "w"))
print("done", secs, "s; final train/val", log["train"][-1], log["val"][-1], "; json bytes", len(json.dumps(out)))
print(sample(120, 0.5, 3))
