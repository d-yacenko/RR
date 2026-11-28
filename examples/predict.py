"""Run an installed RR classifier on a local image."""

import argparse
import json

from rr import rr, rr_lite


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image")
    parser.add_argument("--model", choices=("rr", "rr_lite"), default="rr")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--steps", type=int, default=12)
    args = parser.parse_args()
    model = (rr if args.model == "rr" else rr_lite)(weights="DEFAULT").to(args.device).eval()
    print(json.dumps(model.predict(args.image, steps=args.steps), indent=2))


if __name__ == "__main__":
    main()
