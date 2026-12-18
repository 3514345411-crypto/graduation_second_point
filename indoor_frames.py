"""Decode a timestamped video into a single indoor SeqNet run."""
import argparse
from pathlib import Path
import hashlib

import cv2
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

PITTS_SHA = "2c3cf17de91974156cb6aee40a6f7a229825095273d7de87c0792084ae1bf4aa"


def pool(x, assignment, centers):
    """Sum weighted residuals using bmm instead of a loop over clusters."""
    residual = assignment @ x.transpose(1, 2) - assignment.sum(-1, keepdim=True)*centers
    return F.normalize(F.normalize(residual, dim=2).flatten(1))


class PittsNetVLAD(nn.Module):
    """Inference equivalent of VGG16, NetVLAD v1, and WPCA in the pinned submodule."""
    def __init__(self, state):
        super().__init__()
        from torchvision.models.vgg import make_layers, cfgs
        self.encoder = make_layers(cfgs["D"])[:-2]
        self.encoder.load_state_dict({k[8:]: v for k, v in state.items() if k.startswith("encoder.")})
        self.register_buffer("centers", state["pool.centroids"])
        self.register_buffer("assignment", state["pool.conv.weight"])
        # The published Pitts WPCA tensors are float64. The CNN outputs float32.
        self.register_buffer("wpca", state["WPCA.0.weight"].flatten(1).float())
        self.register_buffer("bias", state["WPCA.0.bias"].float())

    def forward(self, images):
        x = F.normalize(self.encoder(images))
        a = F.conv2d(x, self.assignment).flatten(2).softmax(1)
        vector = pool(x.flatten(2), a, self.centers)
        return F.normalize(F.linear(vector, self.wpca, self.bias))


def image_encoder(backend, path, device):
    from torchvision import models, transforms
    from PIL import Image
    with open(path, "rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    mobile_sha = "047dcff4addef86ea5bc2eff13c9614dc11f47ab1160d0a71a25e7db994f4e1f"
    expected = PITTS_SHA if backend == "netvlad" else mobile_sha
    if digest != expected:
        raise ValueError(f"Wrong or incomplete weights: {path}, SHA-256={digest}")
    state = torch.load(path, weights_only=True, map_location="cpu")
    if backend == "netvlad":
        model = PittsNetVLAD(state["state_dict"])
        transform = transforms.Compose([
            transforms.Resize((320, 640)), transforms.ToTensor(),
            transforms.Normalize([.485, .456, .406], [.229, .224, .225])])
    else:
        model = models.mobilenet_v3_small(weights=None)
        model.load_state_dict(state)
        model.classifier = nn.Identity()
        transform = models.MobileNet_V3_Small_Weights.IMAGENET1K_V1.transforms()
    model.to(device).eval()

    @torch.inference_mode()
    def encode(rgb):
        x = torch.stack([transform(Image.fromarray(im)) for im in rgb])
        return F.normalize(model(x.to(device))).cpu().numpy()
    return encode


def extract(video, table, encode, batch, step):
    if (table.ndim != 2 or table.shape[1] != 3 or len(table) < 2 or batch < 1
            or step <= 0 or not np.isfinite(table).all() or (np.diff(table[:, 0]) <= 0).any()):
        raise ValueError("Expected t,x,y per video frame, increasing seconds and positive batch/step")
    t = table[:, 0]
    ticks = t[0] + step*np.arange(int(np.floor((t[-1]-t[0])/step + 1e-9))+1)
    ids = np.unique(np.r_[t.searchsorted(ticks, side="right")-1, len(t)-1])
    capture = cv2.VideoCapture(str(video))
    frames, chunks = [], []
    selected = iter(ids)
    target = next(selected)
    try:
        for i in range(len(table)):
            if not capture.grab():
                raise ValueError(f"Video ended before CSV row {i+1}")
            if i != target:
                continue
            ok, bgr = capture.retrieve()
            if not ok:
                raise ValueError(f"Could not decode frame {i}")
            frames.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
            target = next(selected, None)
            if len(frames) == batch or i == len(table)-1:
                chunks.append(encode(np.stack(frames)))
                frames.clear()
        if capture.grab():
            raise ValueError("More video frames than timestamps")
    finally:
        capture.release()
    return dict(t=t[ids], xy=table[ids, 1:], desc=np.concatenate(chunks))


def import_cache(table, desc):
    if desc.ndim != 2 or len(table) != len(desc):
        raise ValueError("Expected one NPY descriptor per CSV row")
    return dict(t=table[:, 0], xy=table[:, 1:], desc=desc)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("video", help="video or upstream NPY descriptor matrix [N,D]")
    p.add_argument("csv", help="CSV header t,x,y in seconds and metres, one row per frame")
    p.add_argument("--run", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--backend", choices=["netvlad", "mobile"], default="netvlad")
    p.add_argument("--weights")
    p.add_argument("--step", type=float, default=.5)
    p.add_argument("--batch", type=int, default=4)
    p.add_argument("--device", default="cpu")
    args = p.parse_args(argv)
    table = np.genfromtxt(args.csv, delimiter=",", names=True, encoding="utf-8-sig")
    rows = np.column_stack([table[k] for k in ("t", "x", "y")])
    filename = "pitts_WPCA4096.pth.tar" if args.backend == "netvlad" else "mobilenet_v3_small-047dcff4.pth"
    if Path(args.video).suffix.lower() == ".npy":
        result = import_cache(rows, np.load(args.video, allow_pickle=False))
        args.backend = "cache"
    else:
        encoder = image_encoder(args.backend, args.weights or Path("data")/filename, args.device)
        result = extract(args.video, rows, encoder, args.batch, args.step)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    np.savez(args.out, run=args.run, backend=args.backend, **result)
    print(args.run, result["desc"].shape)


if __name__ == "__main__":
    main()
