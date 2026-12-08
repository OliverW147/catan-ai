"""Average the weights of several nets of the same shape (a "weight soup").

  python train/soup.py runs/soups/all12-19 runs/all/nets/g012 runs/all/nets/g013 ...

Arguments are paths without extension: each input needs a .pt, the output gets .pt and .net.
Nets fine-tuned from one another share a basin, so their average is a valid net that often
plays better than any of them (TSVRN9/settlers_of_catan_rl, docs/FINDINGS.md).
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import catan_train as ct  # noqa: E402


def main():
    if len(sys.argv) < 4:
        sys.exit(__doc__)
    import torch
    out, ins = sys.argv[1], sys.argv[2:]
    nfeat = ct.Features().nfeat
    sds = [ct.pad_inputs(torch.load(p + ".pt", map_location="cpu"), nfeat) for p in ins]
    avg = {k: sum(sd[k].float() for sd in sds) / len(sds) for k in sds[0]}
    h1, h2 = avg["emb.weight"].shape[1], avg["l2.weight"].shape[0]
    model = ct.ValueNet(nfeat, h1, h2)
    model.load_state_dict(avg)
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    torch.save(model.state_dict(), out + ".pt")
    ct.export_net(model, out + ".net")
    print(f"wrote {out}.net: mean of {len(ins)} nets ({h1}-{h2})")


if __name__ == "__main__":
    main()
