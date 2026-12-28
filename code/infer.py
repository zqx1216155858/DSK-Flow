"""Restore one image or a folder. Supply matching references to report RGB PSNR."""
import argparse
from pathlib import Path

import torch
from torchvision.transforms.functional import to_pil_image, to_tensor

from model import BACKBONE, DSKFlow, images, rgb


def indexed(path):
    paths = images(path)
    files = {p.stem: p for p in paths}
    if len({name.casefold() for name in files}) != len(paths):
        raise ValueError(f"Duplicate image stems in {path}")
    return files


def test(args):
    inputs = indexed(args.input)
    refs = indexed(args.reference) if args.reference else {}
    if refs and inputs.keys() != refs.keys():
        raise ValueError("Input and reference images must have matching filenames without extensions.")
    args.output.mkdir(parents=True, exist_ok=True)
    if any((args.output / f"{name}.png").exists() for name in inputs):
        raise FileExistsError("Choose a fresh output directory.")
    if not args.weights.is_file():
        raise FileNotFoundError(args.weights)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = False
    model = DSKFlow(args.backbone, device)
    model.load_weights(args.weights)
    model.eval()
    rng = torch.Generator(device=device).manual_seed(42)

    scores = []
    with torch.inference_mode():
        for i, (name, path) in enumerate(inputs.items(), 1):
            x = to_tensor(rgb(path)).unsqueeze(0).to(device) * 2 - 1
            y = model(x, generator=rng)[0].cpu()
            # Preserve the random stream used for consecutive WeatherBench images.
            torch.rand(1, device=device, generator=rng)
            if not torch.isfinite(y).all():
                raise FloatingPointError(f"Non-finite result for {path}")
            image = to_pil_image((y * 0.5 + 0.5).clamp(0, 1))
            image.save(args.output / f"{name}.png")
            if refs:
                target = rgb(refs[name])
                if target.size != image.size:
                    raise ValueError(f"Reference size mismatch for {name}")
                mse = (to_tensor(image) - to_tensor(target)).square().mean()
                scores.append((10 * torch.log10(1.0 / (mse + 1e-8))).item())
            if i == 1 or i % 50 == 0 or i == len(inputs):
                print(f"[{i}/{len(inputs)}] {name}.png", flush=True)

    if scores:
        if list(inputs) == [f"{i:03d}" for i in range(1, 601)]:
            for start, weather in zip((0, 200, 400), ("Haze", "Rain", "Snow")):
                print(f"{weather}: {sum(scores[start:start + 200]) / 200:.4f} dB")
        print(f"Mean RGB PSNR: {sum(scores) / len(scores):.6f} dB")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--weights", type=Path, default=Path(__file__).parent / "weights/DSK-Flow.pkl")
    parser.add_argument("--backbone", default=BACKBONE)
    test(parser.parse_args())
