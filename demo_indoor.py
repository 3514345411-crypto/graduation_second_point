"""End-to-end smoke test on generated numbered panels, never a localization benchmark."""
import argparse
from pathlib import Path

import cv2
import numpy as np

import indoor
from indoor_frames import extract, image_encoder


def example(root, run, variant, encoder):
    path = root/(run+".avi")
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 4, (320, 160))
    if not writer.isOpened():
        raise RuntimeError("MJPG video writer unavailable")
    times = np.arange(65)/4
    x = times + .25*variant*np.sin(times)
    try:
        for pos in x:
            img = np.full((160, 320, 3), 180+variant*15, np.uint8)
            left = 20+int(20*(pos % 3))
            cv2.rectangle(img, (left, 20), (left+75, 159), (90, 80, 40), -1)
            cv2.putText(img, f"{int(pos):02}", (140, 108+variant*3), cv2.FONT_HERSHEY_SIMPLEX,
                        2.6, (80, 30, 30), 5)
            writer.write(img)
    finally:
        writer.release()
    table = np.column_stack((times, x, np.zeros_like(x)))
    np.savetxt(root/(run+".csv"), table, delimiter=",", header="t,x,y", comments="")
    data = extract(path, table, encoder, 4, .5)
    print(run, data["desc"].shape)
    np.savez(root/(run+".npz"), run=run, **data)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=["netvlad", "mobile"], default="mobile")
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    root = Path("data")/("demo_"+args.backend)
    root.mkdir(parents=True, exist_ok=True)
    weights = "mobilenet_v3_small-047dcff4.pth" if args.backend == "mobile" else "pitts_WPCA4096.pth.tar"
    encoder = image_encoder(args.backend, Path("data")/weights, args.device)
    for name, variant in [("map", 0), ("learn", -1), ("test", 1)]:
        example(root, name, variant, encoder)
    del encoder
    ckpt = str(root/"model.pt")
    ref = str(root/"map.npz")
    indoor.main(["train", ref, str(root/"learn.npz"), "--out", ckpt, "--epochs", "2",
                 "--dim", "32", "--device", args.device])
    results = indoor.main(["eval", ckpt, ref, str(root/"test.npz"), "--out", str(root/"results"),
                           "--device", args.device])
    assert results["queries"] == 25 and np.isfinite(results["dtw"]["mean_m"])


if __name__ == "__main__":
    main()
