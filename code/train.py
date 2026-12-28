"""Train DSK-Flow on independent degraded and clean image sets."""
import argparse
import copy
import random
from pathlib import Path

import lpips
import torch
import vision_aided_loss
from torch.nn import functional as F
from torch.nn.utils import clip_grad_norm_
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from model import BACKBONE, DSKFlow, images, latent_mask, rgb


class UnpairedImages(Dataset):
    def __init__(self, root):
        self.degraded = images(root / "train_A")
        self.clean = images(root / "train_B")
        self.transform = transforms.Compose([
            transforms.RandomCrop(128),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize((0.5,) * 3, (0.5,) * 3),
        ])

    def __len__(self):
        return len(self.degraded) + len(self.clean)

    def __getitem__(self, index):
        source = self.degraded[index] if index < len(self.degraded) else random.choice(self.degraded)
        x = self.transform(rgb(source))
        y = self.transform(rgb(random.choice(self.clean)))
        return x, y


def batches(root):
    loader = DataLoader(UnpairedImages(root), batch_size=1, shuffle=True)
    while True:
        for x, y in loader:
            yield x.cuda(), y.cuda()


def generator_parameters(model, reverse):
    # Keep the original order and repeated LoRA entries for both clipping and AdamW.
    params = list(model.unet.conv_in.parameters())
    params.extend(p for n, p in model.unet.named_parameters() if "lora" in n and "default" in n)
    for vae in (model.codec.vae, reverse.vae):
        params.extend(p for n, p in vae.named_parameters() if "lora" in n and "vae_skip" in n)
        for i in range(1, 5):
            params.extend(getattr(vae.decoder, f"skip_conv_{i}").parameters())
    params.extend(model.ksm.parameters())
    return params


def translate(model, codec, image, condition):
    z, features = codec.encode(image)
    # Preserve the training time draw before evaluating the field at zero.
    t = torch.rand(z.size(0), device=z.device)
    velocity = model.velocity(z, torch.zeros_like(t), condition)
    return codec.decode(z + velocity, features)


def generator_losses(model, reverse, critic, lpips_net, bases, x, y):
    tokens, mask = model.ksm(x)
    condition = model.condition(model.clean_text, tokens)

    # Flow matching and spatially weighted kinetic regularization.
    z0 = model.codec.encode(x)[0]
    t = torch.rand(x.size(0), device=x.device)
    z1 = model.codec.encode(y)[0]
    tau = t[:, None, None, None]
    zt = (1 - tau) * z0 + tau * z1
    v = model.velocity(zt, t, condition)
    flow = F.l1_loss(v, z1 - z0)
    skd = ((2 - latent_mask(mask.detach(), v)) * v.square()).mean()

    # Directional finite difference of the velocity field.
    eps = torch.randn_like(zt)
    v_eps = model.velocity(zt + 0.01 * eps, t, condition)
    stab = (eps * (v_eps - v) / 0.01).flatten(1).sum(1).abs().mean()

    # Align velocity and degradation profiles against fixed reference directions.
    token_basis, velocity_basis = bases
    d = F.normalize(tokens.mean(1), dim=1)
    u = F.normalize(F.adaptive_avg_pool2d(v, 4).flatten(1), dim=1)
    tta = F.mse_loss(u @ velocity_basis.T, d @ token_basis.T)

    restored = translate(model, model.codec, x, condition)
    with torch.no_grad():
        residual = 0.5 * (x - restored).abs().mean(1, keepdim=True)
        target = F.interpolate(residual, size=mask.shape[-2:], mode="area")

    # Reconstruct the degraded input through the reverse mapping.
    condition = model.condition(model.degraded_text, tokens)
    rec = translate(model, reverse, restored, condition)
    losses = {
        "flow": 0.5 * flow,
        "skd": 0.01 * skd,
        "stab": 0.001 * stab,
        "tta": 0.5 * tta,
        "cycle": F.l1_loss(rec, x) + 0.1 * lpips_net(rec, x).mean(),
        "adv": 2 * critic(restored, for_G=True).mean(),
        "mask": F.mse_loss(mask, target),
    }
    return losses, restored.detach()


def update(loss, optimizer, parameters):
    loss.backward()
    clip_grad_norm_(parameters, 10.0, error_if_nonfinite=True)
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)


def train(args):
    if not torch.cuda.is_available():
        raise RuntimeError("Training requires a CUDA GPU.")
    if args.steps < 1 or args.save_every < 1:
        raise ValueError("Steps and save interval must be positive.")
    if args.output.exists() and any(args.output.iterdir()):
        raise FileExistsError("Choose a fresh training directory.")
    args.output.mkdir(parents=True, exist_ok=True)
    random.seed(42)
    torch.manual_seed(42)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    data = batches(args.data)

    model = DSKFlow(args.backbone, "cuda").train()
    reverse = copy.deepcopy(model.codec)
    bases = [F.normalize(torch.randn(64, dim).cuda(), dim=1) for dim in (1024, 64)]
    critic = vision_aided_loss.Discriminator(
        cv_type="clip", loss_type="multilevel_sigmoid", device="cuda"
    ).cuda().train()
    critic.cv_ensemble.requires_grad_(False)
    for name, layer in critic.named_modules():
        if "attn" in name:
            layer.fused_attn = False
    perceptual = lpips.LPIPS(net="vgg").cuda().requires_grad_(False).eval()

    gen = generator_parameters(model, reverse)
    disc = [p for p in critic.parameters() if p.requires_grad]
    opt_g = torch.optim.AdamW(gen, lr=1e-7)
    opt_d = torch.optim.AdamW(disc, lr=1e-7)

    for step in range(1, args.steps + 1):
        x, y = next(data)
        losses, restored = generator_losses(model, reverse, critic, perceptual, bases, x, y)
        update(sum(losses.values()), opt_g, gen)

        # The first critic update also uses the gradients from the adversarial loss.
        fake = 2 * critic(restored, for_real=False).mean()
        update(fake, opt_d, disc)
        real = 2 * critic(y, for_real=True).mean()
        update(real, opt_d, disc)

        if step == 1 or step % 50 == 0 or step == args.steps:
            values = " ".join(f"{k}={v.item():.5f}" for k, v in losses.items())
            print(f"[{step}/{args.steps}] {values} D={fake.item() + real.item():.5f}", flush=True)
        if step % args.save_every == 0 or step == args.steps:
            model.save_weights(args.output / f"DSK-Flow-{step:06d}.pkl")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--backbone", default=BACKBONE)
    parser.add_argument("--steps", type=int, default=100000)
    parser.add_argument("--save-every", type=int, default=10000)
    train(parser.parse_args())
