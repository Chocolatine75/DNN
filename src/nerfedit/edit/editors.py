import math

import numpy as np
import torch
from PIL import Image

QWEN_MODEL = "Qwen/Qwen-Image-Edit-2511"
QWEN_LIGHTNING = "lightx2v/Qwen-Image-Edit-2511-Lightning"
KONTEXT_MODEL = "black-forest-labs/FLUX.1-Kontext-dev"

REFERENCE_SUFFIX = (
    " Use Picture 2 as the reference for the edited object: same material, colors and pattern."
    " Keep the viewpoint, the shape and the background of Picture 1."
)


def to_pil(x):
    if isinstance(x, Image.Image):
        return x
    if torch.is_tensor(x):
        x = x.detach().float().clamp(0, 1).cpu().numpy()
    return Image.fromarray((np.asarray(x) * 255).round().astype(np.uint8))


def to_tensor(img):
    return torch.from_numpy(np.asarray(img.convert("RGB"))).float().div(255)


class QwenEditor:
    def __init__(self, device="cuda", lightning_steps=None):
        from diffusers import FlowMatchEulerDiscreteScheduler, QwenImageEditPlusPipeline

        kwargs = {}
        if lightning_steps:
            kwargs["scheduler"] = FlowMatchEulerDiscreteScheduler.from_config({
                "base_image_seq_len": 256,
                "base_shift": math.log(3),
                "invert_sigmas": False,
                "max_image_seq_len": 8192,
                "max_shift": math.log(3),
                "num_train_timesteps": 1000,
                "shift": 1.0,
                "shift_terminal": None,
                "stochastic_sampling": False,
                "time_shift_type": "exponential",
                "use_beta_sigmas": False,
                "use_dynamic_shifting": True,
                "use_exponential_sigmas": False,
                "use_karras_sigmas": False,
            })
        self.pipe = QwenImageEditPlusPipeline.from_pretrained(QWEN_MODEL, torch_dtype=torch.bfloat16, **kwargs).to(device)
        if lightning_steps:
            self.pipe.load_lora_weights(QWEN_LIGHTNING, weight_name=f"Qwen-Image-Edit-2511-Lightning-{lightning_steps}steps-V1.0-bf16.safetensors")
            self.steps, self.cfg = lightning_steps, 1.0
        else:
            self.steps, self.cfg = 28, 4.0
        self.pipe.set_progress_bar_config(disable=True)
        self.device = device
        self.supports_reference = True

    @torch.no_grad()
    def edit(self, image, prompt, reference=None, seed=0):
        image = to_pil(image)
        images = [image] if reference is None else [image, to_pil(reference)]
        text = prompt if reference is None else prompt + REFERENCE_SUFFIX
        g = torch.Generator(device=self.device).manual_seed(seed)
        out = self.pipe(image=images, prompt=text, negative_prompt=" ", true_cfg_scale=self.cfg, num_inference_steps=self.steps, generator=g).images[0]
        return out.resize(image.size, Image.LANCZOS)


class KontextEditor:
    def __init__(self, device="cuda", steps=28):
        from diffusers import FluxKontextPipeline

        self.pipe = FluxKontextPipeline.from_pretrained(KONTEXT_MODEL, torch_dtype=torch.bfloat16).to(device)
        self.pipe.set_progress_bar_config(disable=True)
        self.steps = steps
        self.device = device
        self.supports_reference = False

    @torch.no_grad()
    def edit(self, image, prompt, reference=None, seed=0):
        image = to_pil(image)
        g = torch.Generator(device=self.device).manual_seed(seed)
        out = self.pipe(image=image, prompt=prompt, guidance_scale=2.5, num_inference_steps=self.steps, generator=g).images[0]
        return out.resize(image.size, Image.LANCZOS)


class IP2PEditor:
    def __init__(self, device="cuda"):
        from nerfedit.edit.ip2p import InstructPix2Pix

        self.model = InstructPix2Pix(device)
        self.device = device
        self.supports_reference = False

    @torch.no_grad()
    def edit(self, image, prompt, reference=None, seed=0):
        image = to_pil(image)
        x = to_tensor(image).permute(2, 0, 1)[None].to(self.device)
        g = torch.Generator().manual_seed(seed)
        y = self.model.edit(x, x, prompt, from_noise=True, generator=g)
        return to_pil(y[0].permute(1, 2, 0))


def make_editor(name, device="cuda"):
    if name == "qwen":
        return QwenEditor(device)
    if name.startswith("qwen-lightning"):
        steps = int(name.rsplit("-", 1)[-1]) if name[-1].isdigit() else 8
        return QwenEditor(device, lightning_steps=steps)
    if name == "kontext":
        return KontextEditor(device)
    if name == "ip2p":
        return IP2PEditor(device)
    raise ValueError(name)
