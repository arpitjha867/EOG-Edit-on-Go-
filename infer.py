# Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: BSD-3-Clause-Clear

import gc, os, time

import torch
from PIL import Image
from torchvision.transforms.functional import to_tensor
from torchvision.utils import save_image

from models import *

#
# Configure this path to where you have stored the local copy of the weights:
#
SWIFTEDIT_WEIGHTS_ROOT = 'swiftedit_weights'

# "fp32" (default) or "bf16" to roughly halve memory use.
DTYPE = "fp32"

def to_binary(pix, threshold=0.5):
    if float(pix) > threshold:
        return 1.0
    else:
        return 0.0


@torch.no_grad()
def invert(img_path, src_p, edit_p, inverse_model, clamp_rate=3.0, mask_threshold=0.5):
    """Stage 1: returns source image, latents, inverted noise and editing mask."""
    mid_timestep = torch.ones((1,), dtype=torch.int64, device="cpu") * 500

    # Input Image
    pil_img_cond = Image.open(img_path).resize((512, 512))

    processed_image = to_tensor(pil_img_cond).unsqueeze(0).to("cpu") * 2 - 1

    # Predict inverted noise
    latents = inverse_model.vae.encode(
        processed_image.to(inverse_model.vae.dtype)
    ).latent_dist.sample()
    latents = latents * inverse_model.vae.config.scaling_factor
    dub_latents = torch.cat([latents] * 2, dim=0).to(inverse_model.weight_dtype)

    input_id = tokenize_captions(inverse_model.tokenizer, [src_p, edit_p]).to("cpu")
    encoder_hidden_state = inverse_model.text_encoder(input_id)[0].to(
        dtype=inverse_model.weight_dtype
    )

    predict_inverted_code = inverse_model.unet_inverse(
        dub_latents, mid_timestep, encoder_hidden_state
    ).sample.to("cpu", dtype=torch.float32)

    # Estimate editing mask
    inverted_noise_1, inverted_noise_2 = predict_inverted_code.chunk(2)
    subed = (inverted_noise_1 - inverted_noise_2).abs_().mean(dim=[0, 1])
    max_v = (subed.mean() * clamp_rate).item()
    mask12 = subed.clamp(0, max_v) / max_v
    mask12 = mask12.detach().cpu().apply_(lambda pix: to_binary(pix, mask_threshold)).to("cpu")

    return pil_img_cond, latents, inverted_noise_1, mask12


@torch.no_grad()
def generate(
    pil_img_cond,
    latents,
    inverted_noise_1,
    mask12,
    src_p,
    edit_p,
    ip_sb_model,
    scale_ta=1,
    scale_edit=0.2,
    scale_non_edit=1,
):
    """Stage 2: generate the edited image from stage 1 outputs."""
    input_sb = ip_sb_model.alpha_t * latents + ip_sb_model.sigma_t * inverted_noise_1
    mask_controller = MaskController(
        mask12.to(ip_sb_model.dtype),
        scale_text_hiddenstate=scale_ta,
        scale_ip_fg=scale_edit,
        scale_ip_bg=scale_non_edit,
    )
    ip_sb_model.set_controller(mask_controller, where=["mid_blocks", "up_blocks"])
    res_gen_img, _ = ip_sb_model.gen_img(
        pil_image=pil_img_cond, prompts=[src_p, edit_p], noise=input_sb
    )
    return res_gen_img


@torch.no_grad()
def edit_image(
    img_path,
    src_p,
    edit_p,
    weights_root=SWIFTEDIT_WEIGHTS_ROOT,
    dtype=DTYPE,
    scale_ta=1,
    scale_edit=0.2,
    scale_non_edit=1,
    clamp_rate=3.0,
    mask_threshold=0.5,
):
    """
        Edit an image, loading one stage's models at a time to limit peak RAM.
            + img_path: path to the source image.
            + src_p: Source Prompt that describes source image (could leave it empty).
            + edit_p: Edit Prompt that describes your desired changes.
    """
    # Stage 1: inversion model only
    inverse_ckpt = os.path.join(weights_root, "inverse_ckpt-120k")
    inverse_model = InverseModel(inverse_ckpt, dtype=dtype)
    pil_img_cond, latents, inverted_noise_1, mask12 = invert(
        img_path, src_p, edit_p, inverse_model, clamp_rate, mask_threshold
    )
    del inverse_model
    gc.collect()

    # Stage 2: generator models only
    aux_model = AuxiliaryModel(dtype=dtype)
    path_unet_sb = os.path.join(weights_root, "sbv2_0.5")
    ip_ckpt = os.path.join(weights_root, "ip_adapter_ckpt-90k/ip_adapter.bin")
    ip_sb_model = IPSBV2Model(path_unet_sb, ip_ckpt, aux_model, with_ip_mask_controller=True)
    return generate(
        pil_img_cond,
        latents,
        inverted_noise_1,
        mask12,
        src_p,
        edit_p,
        ip_sb_model,
        scale_ta,
        scale_edit,
        scale_non_edit,
    )


if __name__ == "__main__":

    # Input

    img_path = "./assets/imgs_demo/woman_face.jpg"
    src_p = "woman"
    edit_p = "Make the woman smile"

    # img_path = "./assets/imgs_demo/02.jpg"
    # src_p = "dog"
    # edit_p = "dog with mouth opened"

    start_time = time.time()
    result = edit_image(img_path, src_p, edit_p)
    print(f"Edit {src_p}->{edit_p} in {time.time()-start_time}")
    save_image(result, f"result_{src_p}_to_{edit_p}.png".replace(" ", "_"))
