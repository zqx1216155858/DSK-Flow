"""DSK-Flow. The LoRA layout and VAE skips build on GaParmar/img2img-turbo."""
from pathlib import Path

import torch
from diffusers import AutoencoderKL, UNet2DConditionModel
from diffusers.models.autoencoders.vae import DiagonalGaussianDistribution
from peft import LoraConfig, get_peft_model_state_dict, set_peft_model_state_dict
from PIL import Image
from torch import nn
from torch.nn import functional as F
from transformers import AutoTokenizer, CLIPTextModel


BACKBONE = "stabilityai/sd-turbo"
REVISION = "b261bac6fd2cf515557d5d0707481eafa0485ec2"
# These strings are part of the conditioning of the released weights.
PROMPTS = ("clean iamge", "degraded image")
UNET_RANK = 128
VAE_RANK = 4
ADAPTERS = {"default_encoder": "sd_encoder", "default_decoder": "sd_decoder",
            "default_others": "sd_other"}
VAE_TARGETS = (
    "conv1", "conv2", "conv_in", "conv_shortcut", "conv", "conv_out",
    "skip_conv_1", "skip_conv_2", "skip_conv_3", "skip_conv_4",
    "to_k", "to_q", "to_v", "to_out.0",
)


def images(path):
    if path.is_file():
        return [path]
    formats = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}
    files = sorted(p for p in path.iterdir() if p.suffix.lower() in formats and p.is_file())
    if not files:
        raise ValueError(f"No images in {path}")
    return files


def rgb(path):
    with Image.open(path) as image:
        return image.convert("RGB")


def _load(cls, base, component, **kwargs):
    revision = REVISION if str(base) == BACKBONE else None
    return cls.from_pretrained(
        str(base), subfolder=component, revision=revision, **kwargs
    )


@torch.no_grad()
def prompt_embeddings(base, device):
    """Encode both domain prompts once, then release the frozen text model."""
    tokenizer = _load(AutoTokenizer, base, "tokenizer", use_fast=False)
    encoder = _load(CLIPTextModel, base, "text_encoder").eval().to(device)
    ids = tokenizer(
        list(PROMPTS), padding="max_length", max_length=tokenizer.model_max_length,
        truncation=True, return_tensors="pt",
    ).input_ids
    return encoder(ids.to(device)).last_hidden_state.chunk(2)


def velocity_backbone(base):
    """Attach one LoRA group per U-Net region, preserving checkpoint keys."""
    net = _load(UNet2DConditionModel, base, "unet").requires_grad_(False)
    blocks = {name: [] for name in ADAPTERS}
    for name, layer in net.named_modules():
        projection = isinstance(layer, nn.Linear) and ".attentions." in name
        if not (isinstance(layer, nn.Conv2d) or projection):
            continue
        if name == "conv_in" or name.startswith("down_blocks."):
            group = "default_encoder"
        elif name.startswith("up_blocks."):
            group = "default_decoder"
        else:
            group = "default_others"
        blocks[group].append(name)

    for group, names in blocks.items():
        config = LoraConfig(
            r=UNET_RANK, lora_alpha=UNET_RANK, init_lora_weights="gaussian",
            target_modules=names,
        )
        net.add_adapter(config, adapter_name=group)
    net.set_adapters(list(ADAPTERS))
    net.conv_in.requires_grad_(True)
    return net


class LatentCodec(nn.Module):
    """Keep each latent and its encoder features together."""

    def __init__(self, base):
        super().__init__()
        self.vae = _load(AutoencoderKL, base, "vae").requires_grad_(False)
        self.scale = self.vae.config.scaling_factor
        channels = ((512, 512), (256, 512), (128, 512), (128, 256))
        for index, (src, dst) in enumerate(channels, start=1):
            projection = nn.Conv2d(src, dst, kernel_size=1, bias=False)
            nn.init.constant_(projection.weight, 1e-5)
            self.vae.decoder.add_module(f"skip_conv_{index}", projection)
        config = LoraConfig(
            r=VAE_RANK, lora_alpha=8, init_lora_weights="gaussian",
            target_modules=list(VAE_TARGETS),
        )
        self.vae.add_adapter(config, adapter_name="vae_skip")
        for name, param in self.vae.named_parameters():
            param.requires_grad_("lora_" in name or name.startswith("decoder.skip_conv_"))

    def encode(self, image, generator=None):
        enc = self.vae.encoder
        h = enc.conv_in(image)
        features = []
        for layer in enc.down_blocks:
            features.append(h)
            h = layer(h)
        h = enc.mid_block(h)
        h = enc.conv_out(enc.conv_act(enc.conv_norm_out(h)))
        posterior = DiagonalGaussianDistribution(self.vae.quant_conv(h))
        return posterior.sample(generator=generator) * self.scale, tuple(features)

    def decode(self, latent, features):
        dec = self.vae.decoder
        h = dec.conv_in(self.vae.post_quant_conv(latent / self.scale))
        h = dec.mid_block(h)
        for i, block in enumerate(dec.up_blocks, start=1):
            projection = getattr(dec, f"skip_conv_{i}")
            h = block(h + projection(features[-i]))
        rgb = dec.conv_out(dec.conv_act(dec.conv_norm_out(h)))
        return rgb.clamp(-1, 1)


class KineticSteering(nn.Module):
    """Produce four conditioning tokens and a spatial mask from an RGB input."""

    def __init__(self):
        super().__init__()
        for i, (a, b) in enumerate(zip((3, 64, 128, 256), (64, 128, 256, 512)), 1):
            self.add_module(f"enc{i}", nn.Sequential(
                nn.Conv2d(a, b, kernel_size=3, stride=2, padding=1), nn.SiLU()
            ))
        self.proj = nn.Linear(512, 4 * 1024)
        self.spatial_head = nn.Sequential(
            nn.Conv2d(512, 128, 3, padding=1), nn.SiLU(),
            nn.Conv2d(128, 1, 1), nn.Sigmoid(),
        )

    def forward(self, image):
        f = self.enc4(self.enc3(self.enc2(self.enc1(image))))
        pooled = F.adaptive_avg_pool2d(f, 1).flatten(1)
        tokens = self.proj(pooled).reshape(image.shape[0], 4, 1024)
        mask = F.interpolate(
            self.spatial_head(f), size=(64, 64), mode="bilinear", align_corners=False
        )
        return tokens, mask


def latent_mask(mask, latent):
    return F.interpolate(
        mask, size=latent.shape[-2:], mode="bilinear", align_corners=False
    )


class DSKFlow(nn.Module):
    """Map degraded RGB tensors in [-1, 1] to restored tensors of the same size."""

    def __init__(self, backbone=BACKBONE, device="cpu"):
        super().__init__()
        clean, degraded = prompt_embeddings(backbone, device)
        self.register_buffer("clean_text", clean, persistent=False)
        self.register_buffer("degraded_text", degraded, persistent=False)
        self.unet = velocity_backbone(backbone)
        self.codec = LatentCodec(backbone)
        self.ksm = KineticSteering()
        self.to(device)

    def load_weights(self, path):
        state = torch.load(path, map_location="cpu", weights_only=True)
        for adapter, key in ADAPTERS.items():
            expected = get_peft_model_state_dict(self.unet, adapter_name=adapter)
            if expected.keys() != state[key].keys():
                raise ValueError(f"Incompatible U-Net weights for {adapter}")
            set_peft_model_state_dict(self.unet, state[key], adapter_name=adapter)
        # The released checkpoint uses the original SD-Turbo input convolution.
        if "unet_conv_in_base" in state:
            self.unet.conv_in.get_base_layer().load_state_dict(state["unet_conv_in_base"])
        self.codec.load_state_dict({
            k: v for k, v in state["sd_vae_enc"].items() if k.startswith("vae.")
        })
        self.ksm.load_state_dict({
            k: v for k, v in state["deg_encoder"].items()
            if k not in {"deg_queue", "v_queue", "queue_ptr"}
        })

    def save_weights(self, path):
        state = {
            "rank_unet": UNET_RANK, "rank_vae": VAE_RANK,
            "unet_conv_in_base": self.unet.conv_in.get_base_layer().state_dict(),
            "sd_vae_enc": self.codec.state_dict(),
            "deg_encoder": self.ksm.state_dict(),
        }
        for adapter, key in ADAPTERS.items():
            state[key] = get_peft_model_state_dict(self.unet, adapter_name=adapter)
        temp = Path(path).with_suffix(".tmp")
        torch.save(state, temp)
        temp.replace(path)

    @staticmethod
    def condition(text, tokens):
        return torch.cat((text.expand(tokens.size(0), -1, -1), tokens), dim=1)

    def velocity(self, latent, time, condition):
        return self.unet(latent, time, encoder_hidden_states=condition).sample

    def forward(self, image, generator=None):
        if image.ndim != 4 or image.size(1) != 3:
            raise ValueError("Expected a BCHW RGB tensor.")
        height, width = image.shape[-2:]
        x = F.pad(image, (0, -width % 8, 0, -height % 8), mode="replicate")
        tokens, mask = self.ksm(x)
        z, skips = self.codec.encode(x, generator=generator)
        condition = self.condition(self.clean_text, tokens)
        velocity = self.velocity(z, z.new_zeros(z.size(0)), condition)
        # The WeatherBench evaluation scales the predicted displacement locally.
        scale = 0.5 + latent_mask(mask, z)
        restored = self.codec.decode(z + velocity * scale, skips)
        return restored[..., :height, :width]


# Upstream notice for the portions adapted from https://github.com/GaParmar/img2img-turbo
# MIT License
#
# Copyright (c) 2024 img-to-img-turbo
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.
