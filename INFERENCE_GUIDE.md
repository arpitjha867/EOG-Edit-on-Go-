# SwiftEdit Inference Guide

## 1. Idea in one line

Edit an image with a text prompt in **one step** (no slow 50-step diffusion loop).

Example: photo of a `woman` + edit prompt `Taylor Swift` gives the same photo, with the face edited.

## 2. The architecture diagram

![SwiftEdit diagram](assets/swiftedit_diagram.png)

This diagram shows **training**, not inference. Inference reuses the already-trained blocks:

| Block in diagram | Role at inference | Code |
|---|---|---|
| VAE encoder (E) | Image to small latent `z` | `inverse_model.vae.encode` |
| Text Encoder | Prompts to embeddings | `tokenize_captions` + `text_encoder` |
| Inversion Net F | `z` + text to "inverted noise" (the noise that would generate this image) | `inverse_model.unet_inverse` |
| IP-Adapter | Feeds the source image as an extra prompt, to keep identity and details | `IPSBV2Model` (`image_proj_model`, attention processors) |
| IP-SBv2 G | One-step generator (SwiftBrush v2 UNet + IP-Adapter) | `ip_sb_model.gen_img` |
| VAE decoder (D) | Latent back to image | `aux_model.vae.decode` |

The training stages (synthetic images, then real images) are already done. The downloaded weights contain the result.

## 3. Inference flowchart

```mermaid
flowchart TD
    A["Input: image, source prompt, edit prompt"] --> B["Resize to 512x512"]
    B --> C["VAE encoder gives latent z"]
    A --> T["Text encoder: embeddings for source and edit prompts"]

    subgraph S1["Stage 1: Inversion (InverseModel)"]
        C --> D["Inversion Net at t=500, run for both prompts"]
        T --> D
        D --> E1["Inverted noise 1 (source prompt)"]
        D --> E2["Inverted noise 2 (edit prompt)"]
        E1 --> M["Mask = abs(noise1 - noise2), clamp, threshold 0.5"]
        E2 --> M
    end

    M --> F["Free inverse model from RAM"]

    subgraph S2["Stage 2: Generation (AuxiliaryModel + IPSBV2Model)"]
        F --> G["Build input: alpha_t * z + sigma_t * noise1 at t=999"]
        B --> H["CLIP image encoder + projection gives image-prompt tokens"]
        T2["Text encoder again for prompts"] --> I
        G --> I["IP-SBv2 UNet, ONE step, mask-guided attention"]
        H --> I
        I --> J["VAE decoder"]
    end

    J --> K["Output grid: left = reconstruction, right = edit"]
    K --> L["save_image: result_..png"]
```

## 4. Stage 1 in detail

### 4.1 Is the input image used in Stage 1?

Yes. The image goes through the **VAE encoder** into a latent `z`, and `z` is the main input of the Inversion Net.

```text
image -> VAE encoder -> z ----+
                              +--> Inversion Net -> noise1, noise2 -> mask
source/edit prompt -> text ---+
```

The image is used again in Stage 2:
- The CLIP image encoder (the IP-Adapter) turns it into image-prompt tokens.
- `z` is mixed into the generator input: `alpha_t * z + sigma_t * noise1`.

### 4.2 What the VAE is for

The VAE (Variational Autoencoder) is a **compressor** between pixel space and latent space.

- **Encoder:** 512x512x3 image (about 786k numbers) to 64x64x4 latent (about 16k numbers), roughly 48x smaller.
- **Decoder:** latent back to a 512x512 image.
- The Inversion Net, the generator and the diffusion process all work on latents, not pixels. Pixels would be far slower and need far more memory.
- The latent keeps the important structure and content and drops fine redundant pixel detail. The decoder re-creates the detail.
- In Stage 1 only the **encoder** is used. In Stage 2 only the **decoder** is used.
- The VAE is pre-trained and frozen. SwiftEdit does not train it.

Note: the latent is a **lower-dimensional** representation of the image, not a higher-dimensional one.

### 4.3 What the Inversion Net does (high level)

**Diffusion in one paragraph.** A diffusion model is a *noise-to-image* machine. Starting from random Gaussian noise, it denoises to a clean latent. Which image comes out depends on the starting noise and the text prompt. The noise largely fixes the layout, pose and composition. The prompt steers the content.

**Inversion is the opposite question.** Given an existing image, what starting noise would make the generator produce *this* image? If we find that noise, we can run the generator again with the same noise and a different prompt. The structure of the image is kept and the content is edited.

**Why a network.** Classic inversion (for example DDIM inversion) runs the diffusion model backwards for about 50 steps. That is slow, and the errors accumulate, so reconstructions drift from the original. SwiftEdit trains a network that does the inversion in **one forward pass**:

```text
noise_hat = InversionNet(z, text_embedding, t=500)
generator_input = alpha_t * z + sigma_t * noise_hat      (t = 999)
one-step generator(generator_input, prompt)  ~=  original image
```

- The generator is also one-step, so the full pipeline is about 2 UNet passes (plus the VAE and text encoders) instead of hundreds.
- Running it with the source prompt gives `noise1`, the noise that reproduces the original.
- Running it with the edit prompt gives `noise2`. Where `noise1` and `noise2` differ, the prompt wants a change, and that region becomes the **edit mask**.

**How it is trained.** The Inversion Net is a UNet initialised from the SD-Turbo architecture. The authors train it in two stages:

1. **Stage 1, synthetic data.** The one-step generator creates images from known noise and prompts. Both the noise and the image are known, so the net learns image to noise with a simple reconstruction objective.
2. **Stage 2, real images.** The true noise is unknown for real photos. The net is fine-tuned so that the generator, fed with the predicted noise, **reconstructs the real image**. This again uses a reconstruction objective and helps the net work on real photos, not only synthetic ones.

At inference nothing is trained. The net is only run. Exact loss details are in the CVPR 2025 paper linked in the README.

## 5. How the mask works

- Two prompts (source vs edit) give two inverted noises.
- Where they **differ**, the prompt changes the image. That area is the edit region.
- Inside the mask, the image-prompt strength is lowered (`scale_edit=0.2`), so the text edit shows through.
- Outside the mask, the image prompt stays full (`scale_non_edit=1`). The background is preserved.

## 6. How text and image work together

**Short answer:** the image and the text are **not** in the same latent space. They are separate representations, and the UNet combines them with **cross-attention**.

### 6.1 Three different representations

| What | Made by | Shape (approx.) | Nature |
|---|---|---|---|
| Image latent `z` | VAE encoder | 4 x 64 x 64 | Spatial grid. This is what the UNet denoises. |
| Text embedding | CLIP text encoder | 77 tokens x 1024 | A sequence of token vectors (meaning of the words) |
| Image embedding | CLIP image encoder | 1 x 1024, projected to 4 tokens x 1024 | Semantic summary of the picture (who or what it is) |

The text and image-prompt tokens have the same width (1024), the UNet's `cross_attention_dim`, so they can be read by the same attention layers.

### 6.2 Cross-attention: where they meet

Inside every UNet block there is a cross-attention layer:

- **Query (Q):** comes from the **image latent** features, one per spatial location.
- **Key / Value (K, V):** come from the **text tokens**.
- Each image location asks "which words matter to me?" and pulls in information from those words.

This is how the words *Taylor Swift* influence the face region without being in the same space as the pixels.

### 6.3 Significance in SwiftEdit

- **Text** says *what to change*. The source prompt describes the original, and the edit prompt describes the target.
- Changing only the prompt, with the noise kept fixed, changes the content but keeps the layout.
- The difference between the two prompt runs gives the **edit mask** (section 5).

### 6.4 Adding the image as a prompt (IP-Adapter)

Text alone can't describe every detail of the source photo, such as the exact face, clothes or lighting. The IP-Adapter feeds the image in as an extra prompt:

```text
image -> CLIP image encoder -> image embedding (1024)
      -> ImageProjModel (linear + LayerNorm) -> 4 "image tokens" (4 x 1024)
text  -> CLIP text encoder  -> 77 text tokens (77 x 1024)
concat -> 81 tokens -> UNet cross-attention
```

Code: `get_image_embeds` and `torch.cat([prompt_embeds_, image_prompt_embeds], dim=1)` in `models.py`.

**Decoupled cross-attention:** the UNet splits these 81 tokens again.
- The first 77 (text) use the original `to_k` / `to_v` weights.
- The last 4 (image) use separate, extra `to_k_ip` / `to_v_ip` weights.
- The two attention outputs are added: `out = text_attn + scale * image_attn`.
- `scale` controls how strongly the source image influences the result.

So the model uses two parallel channels, text and image, and balances them with `scale`.

### 6.5 How the balance is controlled

- Inside the **edit mask**, the image scale is lowered (`scale_edit=0.2`), so the text wins and the change appears.
- Outside the mask, it stays at `1`, so the image channel preserves the background.
- `scale_ta` additionally scales the text attention output.

### 6.6 Are CLIP text and CLIP image the same space?

Both encoders belong to the CLIP family, which is trained so that matching text and images land close together. However, the UNet here does not rely on that. It reads the text encoder's per-token hidden states, and the IP-Adapter learns its own projection (`ImageProjModel`) from the image embedding to the UNet's token space. The shared space comes from **training the projection**, not from the encoders.

## 7. Stage 2 in detail (generation)

### 7.1 What Stage 2 receives

From Stage 1: the latent `z`, `noise1` and the mask. In addition, Stage 2 uses:
- The **original image**, again, through the CLIP image encoder (the IP-Adapter, section 6.4).
- The **source and edit prompts**, encoded again by the text encoder in `AuxiliaryModel`. The inversion model's own text encoder was freed with it.

Goal: one forward pass that turns `noise1` into (a) a faithful reconstruction and (b) the edited image.

### 7.2 The generator: IP-SBv2

- **SwiftBrush v2 (SBv2)** is a **one-step** text-to-image model. It is a Stable Diffusion 2.1 UNet **distilled** so that a single pass maps noise to a clean latent, instead of about 50 denoising steps.
- The **IP-Adapter** is bolted on so the model can also take the source image as a prompt (section 6.4).
- Weights: `sbv2_0.5/` (UNet) and `ip_adapter_ckpt-90k/ip_adapter.bin`. The `.bin` is 3.3 GB and is loaded strictly into the whole model, so it appears to hold UNet, projection and adapter weights.
- Code: `IPSBV2Model` in `models.py`.

### 7.3 Step by step

```mermaid
flowchart TD
    A["z and noise1 from Stage 1"] --> B["input = alpha_t * z + sigma_t * noise1, t = 999"]
    C["original image"] --> D["CLIP image encoder, ImageProjModel: 4 image tokens"]
    E["source and edit prompts"] --> F["Text encoder: 2 x 77 text tokens"]
    D --> G["Concat: 77 text + 4 image tokens per prompt"]
    F --> G
    B --> H["UNet: ONE pass, batch of 2 (source, edit)"]
    G --> H
    M["Mask controller in attention layers"] --> H
    H --> I["Predicted noise to clean latent estimate"]
    I --> J["Divide by VAE scaling factor, VAE decoder"]
    J --> K["2 images in [0,1]: reconstruction and edit"]
```

1. **Build the input.** `input = alpha_t * z + sigma_t * noise1` at timestep 999. At `t=999`, `alpha_t` is small and `sigma_t` is close to 1, so the input is almost pure noise, with a small trace of the real latent mixed in.
2. **Prepare conditions.** Image tokens (4) are appended to the text tokens (77) for each prompt. The batch has 2 items: index 0 uses the **source** prompt, index 1 uses the **edit** prompt. The same input noise is used for both.
3. **One UNet pass** at `t=999`. The output is a noise prediction `eps_hat`.
4. **Recover the clean latent.** `x0 = (input - sigma_t * eps_hat) / alpha_t`. If the scheduler config asks for it, the value is clipped or thresholded.
5. **Decode.** `x0 / vae_scaling_factor`, then the **VAE decoder** gives pixels. `(pixels + 1) / 2` maps them to `[0, 1]`.
6. **Output.** Two images: `[reconstruction, edit]`, which `save_image` writes as a side-by-side grid.

### 7.4 Where the edit actually happens: mask-guided attention

The same noise and the same weights give both images. The difference comes from the **attention layers**, which are patched by `MaskController` (`src/mask_ip_controller.py`):

```text
Text branch  (edit item):  out_text = scale_ta * attn(text)
Image branch (edit item):  out_ip   = scale_edit    * attn_ip(edit)   * mask
                                    + scale_non_edit * attn_ip(source) * (1 - mask)
final = out_text + out_ip
```

- **Inside the mask:** the image prompt is weakened (`scale_edit=0.2`), so the edit text controls the content there.
- **Outside the mask:** the edit branch **reuses the source branch's image attention** (`scale_non_edit=1`). The background follows the source, so it stays unchanged.
- The mask (64x64) is resized to each attention layer's resolution.
- The source item (index 0) is left untouched, which is why it works as a reconstruction.

Note: the code passes `where=["mid_blocks", "up_blocks"]`, but diffusers names the middle block `mid_block`. So the controller appears to be applied to the `up_blocks` only. This is the same as the original repo and was left unchanged.

### 7.5 Why this works

- **Noise fixes layout.** The same `noise1` for both prompts keeps pose, composition and structure the same.
- **Text changes content.** Only the edit item's prompt and attention differ.
- **Image prompt keeps identity** where no edit is wanted.
- **Mask limits the change** to the region the prompts disagree on.
- **One step** makes the whole thing fast on a GPU.

### 7.6 Training context

- SBv2 is trained by **distillation** from SD 2.1 so that a single step is enough.
- The IP-Adapter is trained on top, so the generator can use an image as a prompt.
- The Inversion Net (section 4.3) is trained against this generator. This is why the pair works well together: the inversion is tuned to make *this* generator reproduce the input.
- Details such as exact losses and schedules are in the CVPR 2025 paper.

### 7.7 Practical notes

- `gen_img` also decodes the raw input noise (the second return value). It is unused and costs one extra VAE decode.
- Stage 2 is the heavier stage in RAM: UNet (about 3.4 GB) + CLIP image encoder (about 2.5 GB) + text encoder and VAE, in fp32.
- The VAE stays in fp32 even when `DTYPE="bf16"`, because decoding is done in fp32.

## 8. Changes made for the 8 GB laptop (branch `low-memory`)

| Change | Pros | Cons |
|---|---|---|
| **CPU instead of CUDA** (`cuda` to `cpu`) | Runs without a GPU | Very slow (your run: about 455 s; paper: about 0.23 s on an A100) |
| **Two-stage loading** (free inverse model before loading generator) | Peak RAM is about one stage (about 4-7 GB fp32) instead of about 11 GB+. Same output. | Models are reloaded from disk on every call. Slower for batch edits. |
| **`low_cpu_mem_usage=True`** | Avoids a temporary double copy of weights while loading | None noticeable |
| **`torch.load(mmap=True)`** for `ip_adapter.bin` (3.3 GB) | Does not read the whole file into RAM at once | Reads from disk lazily. Slower on a slow disk. Needs the zip-format `.bin`. |
| **Optional `DTYPE="bf16"`** | Halves model memory | Small precision loss. May be **slower** on your CPU (no native bf16). Untested. |
| **Dtype bug fixes** (`fp16`/`bf16` mapping) | Option now works as intended | None |

**Effect on quality:**
- With the default `fp32` there is **no quality change**. Math and weights are identical, only the load order differs.
- `bf16` may change the image slightly.
- Speed is slow mainly because of **CPU**, not because of the memory changes.

## 9. Other things worth knowing

- **Output is a 2-image grid.** The prompts are `[src_p, edit_p]`, so the left image is the reconstruction of your input and the right is the edit.
- **One-step generator:** SwiftBrush v2 is a distilled model that produces the image in a single UNet pass instead of about 50.
- **IP-Adapter:** lets an image act as a prompt, via extra cross-attention. This keeps the subject recognisable.
- **Tuning knobs in `edit_image`:**
  - `scale_edit` lower: stronger edit.
  - `scale_non_edit` higher: more of the original kept.
  - `mask_threshold` lower: larger edit area.
  - `clamp_rate`: mask sensitivity.
- **Warning "ignored ... config.json":** a harmless Hugging Face / diffusers config notice.
- **Model download source:** `AuxiliaryModel` uses `Manojb/stable-diffusion-2-1-base`, a mirror of the SD 2.1 base model.
- **Re-running:** HF models are cached in `~/.cache/huggingface/hub` (on Windows, `C:\Users\<you>\.cache\huggingface\hub`). Weights are in `swiftedit_weights/`.
- **Git:**
  - `main` is the untouched original.
  - `low-memory` has the changes.
  - `git diff 230bff1 -- infer.py models.py` shows everything changed.
