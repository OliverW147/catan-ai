"""Train one net to predict what an ensemble of nets predicts (knowledge distillation).

  python train/distill.py --out runs/distill/d1 --init runs/soups/all12-19 \\
      --teachers runs/all/nets/g014,runs/all/nets/g016,runs/all/nets/g018

The ensemble plays better than any of its members (README), so its predictions are labels from a
stronger player than the student, which plain self-play labels are not. Positions come from the
stored self-play data (every .bin given by --data).
"""
import argparse
import glob
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import catan_train as ct  # noqa: E402
from loop import lower_priority  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True, help="output path without extension")
    ap.add_argument("--init", required=True, help="student's starting weights (path without extension)")
    ap.add_argument("--teachers", required=True, help="comma-separated paths without extension")
    ap.add_argument("--data", default="runs/all/data/g01[4-8].bin,runs/roll/data/r*.bin")
    ap.add_argument("--distill", type=float, default=1.0, help="weight of the teachers' prediction in the target")
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--batch", type=int, default=2048)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--ema", type=float, default=0.999)
    ap.add_argument("--roll-weight", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=1)
    args = ap.parse_args()
    lower_priority()
    import torch
    torch.set_num_threads(2)
    files = sorted(f for pat in args.data.split(",") for f in glob.glob(os.path.join(ct.ROOT, pat)))
    feats = ct.Features()
    data = ct.load_samples(files, feats.sample_size)
    nval = 20000
    val, tr = data[-nval:], data[:-nval]
    print(f"{len(tr)} training positions from {len(files)} files")
    sd = ct.pad_inputs(torch.load(os.path.join(ct.ROOT, args.init) + ".pt", map_location="cpu"), ct.Features().nfeat)
    h1, h2 = sd["emb.weight"].shape[1], sd["l2.weight"].shape[0]
    teachers = [os.path.join(ct.ROOT, t) + ".pt" for t in args.teachers.split(",")]
    model = ct.train(tr, val, args.steps, args.batch, args.lr, os.path.join(ct.ROOT, args.init) + ".pt", h1, h2,
                     seed=args.seed, roll_weight=args.roll_weight, ema_decay=args.ema, teachers=teachers,
                     distill=args.distill)
    out = os.path.join(ct.ROOT, args.out)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    torch.save(model.state_dict(), out + ".pt")
    ct.export_net(model, out + ".net")
    print(f"wrote {args.out}.net")


if __name__ == "__main__":
    main()
