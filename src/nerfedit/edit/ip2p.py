import torch
import torch.nn.functional as F

IP2P_MODEL = "timbrooks/instruct-pix2pix"
LATENT_SCALE = 0.18215


class InstructPix2Pix:
    def __init__(self, device, dtype=None, model=IP2P_MODEL):
        from diffusers import StableDiffusionInstructPix2PixPipeline

        self.device = torch.device(device)
        if dtype is None:
            dtype = torch.float16 if self.device.type == "cuda" else torch.float32
        self.dtype = dtype
        pipe = StableDiffusionInstructPix2PixPipeline.from_pretrained(model, torch_dtype=dtype, variant="fp16", safety_checker=None)
        pipe.set_progress_bar_config(disable=True)
        self.unet = pipe.unet.to(self.device).eval()
        self.vae = pipe.vae.to(self.device).eval()
        self.tokenizer = pipe.tokenizer
        self.text_encoder = pipe.text_encoder.to(self.device).eval()
        self.alphas = pipe.scheduler.alphas_cumprod.to(self.device, torch.float32)
        self.num_train_timesteps = len(self.alphas)
        self._cache = {}

    @torch.no_grad()
    def embed(self, prompt):
        if prompt not in self._cache:
            def enc(text):
                tok = self.tokenizer(text, padding="max_length", max_length=self.tokenizer.model_max_length, truncation=True, return_tensors="pt")
                return self.text_encoder(tok.input_ids.to(self.device))[0]

            cond, uncond = enc(prompt), enc("")
            self._cache[prompt] = torch.cat([cond, uncond, uncond]).to(self.dtype)
        return self._cache[prompt]

    @torch.no_grad()
    def encode(self, img, sample=True):
        x = img.to(self.device, self.dtype) * 2 - 1
        dist = self.vae.encode(x).latent_dist
        return dist.sample() * LATENT_SCALE if sample else dist.mode()

    @torch.no_grad()
    def decode(self, latents):
        x = self.vae.decode((latents / LATENT_SCALE).to(self.dtype)).sample
        return ((x.float() + 1) / 2).clamp(0, 1)

    @torch.no_grad()
    def edit(self, image, image_cond, prompt, guidance_scale=7.5, image_guidance_scale=1.5, steps=20, t_range=(0.02, 0.98), from_noise=False, generator=None):
        h, w = image.shape[-2:]
        size = target_size(h, w)
        image = F.interpolate(image, size=size, mode="bilinear", align_corners=False)
        image_cond = F.interpolate(image_cond, size=size, mode="bilinear", align_corners=False)
        text = self.embed(prompt)
        cond = self.encode(image_cond, sample=False)
        cond = torch.cat([cond, cond, torch.zeros_like(cond)])
        if from_noise:
            t_start = self.num_train_timesteps - 1
        else:
            u = torch.empty(1).uniform_(*t_range, generator=generator).item()
            t_start = int(u * self.num_train_timesteps)
        timesteps = torch.linspace(t_start, 0, steps + 1).round().long().tolist()
        noise = torch.randn(cond[:1].shape, generator=generator, device="cpu").to(self.device, torch.float32)
        if from_noise:
            latents = noise
        else:
            z = self.encode(image).float()
            a = self.alphas[t_start]
            latents = a.sqrt() * z + (1 - a).sqrt() * noise
        for t, t_prev in zip(timesteps[:-1], timesteps[1:]):
            inp = torch.cat([latents] * 3).to(self.dtype)
            eps = self.unet(torch.cat([inp, cond], 1), t, encoder_hidden_states=text).sample.float()
            e_text, e_image, e_uncond = eps.chunk(3)
            eps = e_uncond + guidance_scale * (e_text - e_image) + image_guidance_scale * (e_image - e_uncond)
            a_t, a_prev = self.alphas[t], self.alphas[t_prev] if t_prev > 0 else torch.tensor(1.0, device=self.device)
            x0 = (latents - (1 - a_t).sqrt() * eps) / a_t.sqrt()
            latents = a_prev.sqrt() * x0 + (1 - a_prev).sqrt() * eps
        out = self.decode(latents)
        return F.interpolate(out, size=(h, w), mode="bilinear", align_corners=False)


def target_size(h, w, max_side=512):
    s = max_side / max(h, w)
    return (max(8, round(h * s / 8) * 8), max(8, round(w * s / 8) * 8))
