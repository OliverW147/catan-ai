"""Value-network trainer.

Self-play files hold raw game states plus the eventual winner. Features are
computed by the engine's own C++ code (bin/catan_features.dll), so training
and play always see identical inputs. Each sample is viewed from a random
player's perspective and a random board symmetry.
"""
import argparse
import ctypes
import os
import queue
import struct
import threading
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DLL_PATH = os.path.join(ROOT, "bin", "catan_features.dll")
SAMPLE_MAGIC = 0x32505343
NET_MAGIC = 0x314E4E43


_TORCH_DTYPE = {np.dtype(np.int32): torch.int32, np.dtype(np.int64): torch.int64, np.dtype(np.float32): torch.float32,
                np.dtype(np.uint8): torch.uint8}


def to_torch(a):
    """numpy -> torch without torch's numpy bridge (this torch build predates NumPy 2)."""
    a = np.ascontiguousarray(a)
    if a.size == 0:
        return torch.empty(a.shape, dtype=_TORCH_DTYPE[a.dtype])
    t = torch.frombuffer(bytearray(a.tobytes()), dtype=_TORCH_DTYPE[a.dtype])
    return t.view(*a.shape)


def tensor_bytes(t):
    """torch float tensor -> little-endian float32 bytes, without numpy."""
    flat = t.detach().cpu().float().contiguous().view(-1).tolist()
    return struct.pack(f"<{len(flat)}f", *flat)


class Features:
    def __init__(self, path=DLL_PATH):
        self.dll = ctypes.CDLL(path)
        d = self.dll
        d.cat_feature_count.restype = ctypes.c_int
        d.cat_max_nnz.restype = ctypes.c_int
        d.cat_sample_size.restype = ctypes.c_int
        P = ctypes.c_void_p
        d.cat_extract.argtypes = [P, ctypes.c_int, ctypes.c_uint64, ctypes.c_int, ctypes.c_int, P, P, P, P, P, P, P, P]
        d.cat_extract.restype = None
        self.nfeat = d.cat_feature_count()
        self.max_nnz = d.cat_max_nnz()
        self.sample_size = d.cat_sample_size()

    def extract(self, batch, seed, augment=True, nthreads=2, with_kind=False):
        n = batch.shape[0]
        batch = np.ascontiguousarray(batch)
        idx = np.empty((n, self.max_nnz), np.int32)
        val = np.empty((n, self.max_nnz), np.float32)
        tgt = np.empty(n, np.int32)
        mask = np.empty((n, 4), np.uint8)
        nnz = np.empty(n, np.int32)
        soft = np.empty((n, 4), np.float32)
        kind = np.empty(n, np.uint8)
        ptr = lambda a: a.ctypes.data_as(ctypes.c_void_p)
        self.dll.cat_extract(ptr(batch), n, seed, 1 if augment else 0, nthreads, ptr(idx), ptr(val), ptr(tgt),
                             ptr(mask), None, ptr(nnz), ptr(soft), ptr(kind))
        m = int(nnz.max()) if n else 1
        if with_kind:
            return idx[:, :m], val[:, :m], tgt, mask, soft, kind
        return idx[:, :m], val[:, :m], tgt, mask, soft


def load_samples(paths, sample_size):
    arrays = []
    for p in paths:
        with open(p, "rb") as f:
            magic, ssize, count = struct.unpack("<iii", f.read(12))
        if magic != SAMPLE_MAGIC or ssize != sample_size:
            raise ValueError(f"{p}: bad header or sample size {ssize} != {sample_size}")
        a = np.fromfile(p, dtype=np.uint8, offset=12)
        a = a[: (a.size // ssize) * ssize].reshape(-1, ssize)
        arrays.append(a)
    return np.concatenate(arrays) if len(arrays) > 1 else arrays[0]


class ValueNet(nn.Module):
    def __init__(self, nfeat, h1=256, h2=64, out=4):
        super().__init__()
        self.nfeat = nfeat
        self.emb = nn.EmbeddingBag(nfeat + 1, h1, mode="sum", padding_idx=nfeat)
        self.b1 = nn.Parameter(torch.zeros(h1))
        self.l2 = nn.Linear(h1, h2)
        self.l3 = nn.Linear(h2, out)
        with torch.no_grad():
            self.emb.weight.normal_(0.0, 0.04)
            self.emb.weight[nfeat].zero_()

    def forward(self, idx, val, mask):
        x = self.emb(idx, per_sample_weights=val) + self.b1
        x = F.relu(x)
        x = F.relu(self.l2(x))
        logits = self.l3(x)
        return logits.masked_fill(~mask, -1e9)


def pad_inputs(sd, nfeat):
    """Nets made before inputs were added at the end (the balanced-dice ones) have fewer input rows:
    give the new inputs zero weights, so the net plays exactly as before until it learns them."""
    w = sd["emb.weight"]
    have = w.shape[0] - 1  # the last row is the padding index
    if have < nfeat:
        sd = dict(sd)
        z = torch.zeros(nfeat - have, w.shape[1], dtype=w.dtype, device=w.device)
        sd["emb.weight"] = torch.cat([w[:have], z, w[have:]], 0)
    return sd


def export_net(model, path):
    w1 = model.emb.weight[: model.nfeat]
    parts = (w1, model.b1, model.l2.weight, model.l2.bias, model.l3.weight, model.l3.bias)
    tmp = path + ".tmp"
    with open(tmp, "wb") as f:
        f.write(struct.pack("<iiiii", NET_MAGIC, w1.shape[0], w1.shape[1], model.l2.weight.shape[0],
                            model.l3.weight.shape[0]))
        for a in parts:
            f.write(tensor_bytes(a))
    os.replace(tmp, path)


class Batcher:
    """Background threads that sample random positions and extract features."""

    def __init__(self, feats, data, batch, augment=True, workers=3, depth=6, seed=0, roll_weight=1.0):
        self.feats, self.data, self.batch, self.augment = feats, data, batch, augment
        self.roll_weight = roll_weight
        self.q = queue.Queue(maxsize=depth)
        self.stop = False
        self.threads = []
        for w in range(workers):
            t = threading.Thread(target=self._run, args=(seed * 1000 + w,), daemon=True)
            t.start()
            self.threads.append(t)

    def _run(self, seed):
        try:
            self._loop(seed)
        except BaseException as e:  # surface loader errors instead of hanging the trainer
            self.q.put(e)

    def _loop(self, seed):
        rng = np.random.default_rng(seed)
        k = 0
        while not self.stop:
            ix = rng.integers(0, len(self.data), self.batch)
            b = self.data[ix]
            idx, val, tgt, mask, soft, kind = self.feats.extract(b, seed * 100003 + k, self.augment, with_kind=True)
            weight = np.where(kind == 1, self.roll_weight, 1.0).astype(np.float32)
            k += 1
            item = (to_torch(idx.astype(np.int64)), to_torch(val), to_torch(soft), to_torch(mask).bool(),
                    to_torch(weight))
            while not self.stop:
                try:
                    self.q.put(item, timeout=0.5)
                    break
                except queue.Full:
                    pass

    def get(self):
        item = self.q.get()
        if isinstance(item, BaseException):
            raise RuntimeError("batch loader failed") from item
        return item

    def close(self):
        self.stop = True


def evaluate(model, feats, data, device, batch=8192, max_samples=200000):
    """Cross-entropy and accuracy against the actual game winner (hard labels)."""
    model.eval()
    n = min(len(data), max_samples)
    tot_loss, tot_acc, cnt = 0.0, 0.0, 0
    with torch.no_grad():
        for start in range(0, n, batch):
            b = data[start:start + batch]
            idx, val, tgt, mask, _ = feats.extract(b, 777 + start, augment=False, nthreads=4)
            keep = tgt >= 0
            if not keep.any():
                continue
            idx, val, tgt, mask = idx[keep], val[keep], tgt[keep], mask[keep]
            logits = model(to_torch(idx.astype(np.int64)).to(device), to_torch(val).to(device),
                           to_torch(mask).bool().to(device))
            t = to_torch(tgt.astype(np.int64)).to(device)
            tot_loss += F.cross_entropy(logits, t, reduction="sum").item()
            tot_acc += (logits.argmax(1) == t).sum().item()
            cnt += len(t)
    model.train()
    return tot_loss / max(cnt, 1), tot_acc / max(cnt, 1)


def load_widened(model, sd):
    """Load a checkpoint with a narrower first hidden layer into a wider model.

    The extra hidden units get small random input weights and zero output
    weights, so the wider net starts out computing exactly the same function.
    """
    w = sd["emb.weight"]
    h_old = w.shape[1]
    if (w.shape[0] != model.emb.weight.shape[0] or h_old > model.emb.weight.shape[1]
            or sd["l2.weight"].shape[0] != model.l2.weight.shape[0]):
        return False
    with torch.no_grad():
        model.emb.weight[:, :h_old] = w
        model.emb.weight[:, h_old:].normal_(0.0, 0.01)
        model.emb.weight[model.nfeat].zero_()
        model.b1.zero_()
        model.b1[:h_old] = sd["b1"]
        model.l2.weight.zero_()
        model.l2.weight[:, :h_old] = sd["l2.weight"]
        model.l2.bias.copy_(sd["l2.bias"])
        model.l3.weight.copy_(sd["l3.weight"])
        model.l3.bias.copy_(sd["l3.bias"])
    return True


def load_model(path, device, feats=None):
    """A ValueNet from a .pt checkpoint, with its own layer sizes."""
    feats = feats or Features()
    sd = pad_inputs(torch.load(path, map_location=device), feats.nfeat)
    m = ValueNet(feats.nfeat, sd["emb.weight"].shape[1], sd["l2.weight"].shape[0]).to(device)
    m.load_state_dict(sd)
    m.eval()
    for p_ in m.parameters():
        p_.requires_grad_(False)
    return m


def train(train_data, val_data, steps, batch=2048, lr=1e-3, init=None, h1=256, h2=64, device="cuda", log_every=500,
          weight_decay=0.0, seed=0, roll_weight=1.0, ema_decay=0.0, warmup=200, teachers=None, distill=0.0):
    """Train (warm-starting from `init` if given). Returns the model to export: the
    exponential moving average of the weights when ema_decay > 0, else the raw weights.
    Samples of kind 1 (rollout-labelled alternatives) get `roll_weight` in the loss.
    Learning rate: linear warmup, then constant (a gentle step that doesn't wipe out
    what the warm start knew).
    Distillation: with `teachers` (.pt paths) the target becomes distill * (the teachers' mean
    predicted win probabilities) + (1 - distill) * the sample's own label, so a single net can
    learn what a stronger ensemble knows."""
    feats = Features()
    model = ValueNet(feats.nfeat, h1, h2).to(device)
    if init and os.path.exists(init):
        sd = pad_inputs(torch.load(init, map_location=device), feats.nfeat)
        if sd["emb.weight"].shape == model.emb.weight.shape and sd["l2.weight"].shape == model.l2.weight.shape:
            model.load_state_dict(sd)
            print(f"  warm start from {init}")
        elif load_widened(model, sd):
            print(f"  warm start from {init} (widened {sd['emb.weight'].shape[1]} -> {h1} hidden units)")
        else:
            print(f"  WARNING: {init} has an incompatible shape; starting from scratch")
    ema = None
    if ema_decay > 0:
        import copy
        ema = copy.deepcopy(model)
        for p_ in ema.parameters():
            p_.requires_grad_(False)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda st: min(1.0, (st + 1) / max(1, warmup)))
    teacher_models = [load_model(t, device, feats) for t in (teachers or [])]
    if teacher_models:
        print(f"  distilling from {len(teacher_models)} teachers (weight {distill})")
    batcher = Batcher(feats, train_data, batch, seed=seed, roll_weight=roll_weight)
    t0 = time.time()
    run_loss, run_n = 0.0, 0
    for step in range(1, steps + 1):
        idx, val, soft, mask, weight = batcher.get()
        idx, val, soft, mask, weight = (idx.to(device, non_blocking=True), val.to(device, non_blocking=True),
                                        soft.to(device, non_blocking=True), mask.to(device, non_blocking=True),
                                        weight.to(device, non_blocking=True))
        if teacher_models and distill > 0:
            with torch.no_grad():
                tp = sum(F.softmax(t(idx, val, mask), dim=1) for t in teacher_models) / len(teacher_models)
                soft = distill * tp + (1.0 - distill) * soft
        logits = model(idx, val, mask)
        per = -(soft * F.log_softmax(logits, dim=1)).sum(1)
        loss = (per * weight).sum() / weight.sum()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
        if ema is not None:
            with torch.no_grad():
                for pe, pm in zip(ema.parameters(), model.parameters()):
                    pe.mul_(ema_decay).add_(pm.detach(), alpha=1 - ema_decay)
        run_loss += loss.item()
        run_n += 1
        if step % log_every == 0 or step == steps:
            judge = ema if ema is not None else model
            vl, va = evaluate(judge, feats, val_data, device) if val_data is not None and len(val_data) else (0, 0)
            print(f"  step {step}/{steps}  train loss {run_loss / run_n:.4f}  "
                  f"val loss (vs winner) {vl:.4f}  val acc {va:.3f}  "
                  f"{(time.time() - t0) / step * 1000:.1f} ms/step", flush=True)
            run_loss, run_n = 0.0, 0
    batcher.close()
    out = ema if ema is not None else model
    out.final_val = evaluate(out, feats, val_data, device) if val_data is not None and len(val_data) else (0, 0)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", nargs="+", required=True)
    ap.add_argument("--val-frac", type=float, default=0.03)
    ap.add_argument("--steps", type=int, default=4000)
    ap.add_argument("--batch", type=int, default=2048)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--h1", type=int, default=256)
    ap.add_argument("--h2", type=int, default=64)
    ap.add_argument("--init", default=None)
    ap.add_argument("--out", required=True, help="output path without extension (.net and .pt are written)")
    args = ap.parse_args()
    feats = Features()
    data = load_samples(args.data, feats.sample_size)
    nval = int(len(data) * args.val_frac)
    train_data, val_data = data[: len(data) - nval], data[len(data) - nval:]
    print(f"samples: {len(train_data)} train, {len(val_data)} val")
    model = train(train_data, val_data, args.steps, args.batch, args.lr, args.init, args.h1, args.h2)
    torch.save(model.state_dict(), args.out + ".pt")
    export_net(model, args.out + ".net")
    print(f"wrote {args.out}.net")


if __name__ == "__main__":
    main()
