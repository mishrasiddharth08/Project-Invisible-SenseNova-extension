# Project Invisible — SenseNova U1, U1.5, U1.6 and Looped-DiT for Forge Neo

Select a SenseNova checkpoint in the normal Forge dropdown and press the
normal Generate button. No discarded Stable Diffusion pass, second app,
package upgrades or changes to Forge core.

## Try U1.6

1. Open **Get models · manual or automatic** and select **Official SenseNova U1.6 8B MoT**. Allow about 35 GB for the full checkpoint.
2. Keep the complete folder together under `models/Stable-diffusion`. Refresh the checkpoint dropdown and choose the **SenseNova / …U1.6…** entry.
3. In **txt2img**, enter a prompt and press **Generate**. Start with batch 1. For faithful poster lettering, turn **Natural photo details** off. Use **img2img** for single-image instruction edits.

| U1.6 workflow | Settings |
| --- | --- |
| Standard image | Fast off, self-correction off. Start at 1024 × 1024, 50 steps, CFG 4. |
| Infographic | Dense U1.6 base, txt2img. Enable **Advanced → U1.6 infographic self-correction**. Leave Fast and Think off. The model may review and redraw once. Forge saves the last completed result. |
| Fast draft | Select the matching official **Python** 4-step or 8-step LoRA file in Advanced, enable Fast, set its exact step count and CFG 1. |
| Low memory | Start with Auto. Native FP8 and INT8 ConvRot require full GPU residency and matching tokenizer/config alongside the single file. Packed GGUF uses the separate streaming path. |

The official model card reports better aesthetic ratings and fewer infographic text errors. The Forge measurements below use the original sharded BF16 release. U1.6 GGUF, native FP8/INT8 and INT4 ConvRot remain outside this GPU test. [Model and research](https://huggingface.co/sensenova/SenseNova-U1.6-8B-MoT) · [Speed adapters](https://huggingface.co/sensenova/SenseNova-U1.6-8B-MoT-LoRAs) · [Pinned runtime](https://github.com/OpenSenseNova/SenseNova-U1/tree/d2d9bd1426670bc46b5a344b7da4b9a888b8d6df)

### Real Forge results · November 27, 2026

RTX 5090, Windows, Forge Neo `6d5aa3bc0c93`, PyTorch 2.13.0+cu130 and Transformers 4.57.6. These are individual warm HTTP generation times at 1024 × 1024, batch 1, seed 40827, Auto memory and live previews. Peak VRAM is whole-card usage sampled roughly once per second. A fresh server took 30.3 seconds for its first base image with weights already on disk.

| U1.6 mode | Time | Peak VRAM |
| --- | ---: | ---: |
| txt2img, 50 steps / CFG 4 | 15.7 s | 19.4 GiB |
| img2img, 50 steps / CFG 4 | 16.2 s | 20.1 GiB |
| Color-only edit, 50 steps / CFG 4 | 16.4 s | 20.1 GiB |
| Poster self-correction, one image pass | 18.0 s | 20.8 GiB |
| Official Python 4-step LoRA / CFG 1 | 3.2 s | 19.4 GiB |
| Official Python 8-step LoRA / CFG 1 | 4.0 s | 19.4 GiB |

The 50-step mug showed more ceramic and wood texture than the speed adapters. The portrait retained fine lines and stubble. The poster spelled “NIGHT MARKET” and “OPEN 8 PM” correctly. The model may accept its first image. Saved parameters report the number of image passes. Three real self-correction runs returned one image each, including the upstream 2048 × 2048 example (119.4 s, 31.1 GiB). A second image pass was exercised with a tiny test model only. All 27 API outputs matched the pixels and parameters of their Forge-saved PNGs.

The ordinary mug edit changed red to blue and exaggerated contrast. For a recolor at the original size, enable **img2img → Advanced → Color-only edit**. It combines the source's CIELAB lightness with the generated color channels. On the mug and apron examples this preserved wood grain and facial detail. Use ordinary img2img for changes to shape, lighting, or composition.

Older release weights also rendered through Forge: original U1 8B BF16, U1.5 Q8_0 GGUF (including editing and its 8-step adapter), tagged U1.5 INT8 ConvRot, and Looped-DiT B16/B32. A3B coverage uses tiny CPU models and shard reload checks.

The catalogue also includes experimental U1 Infographic, Interleaved and 8-step-preview snapshots, and U1.5 Preview and TailSteer. These use the standard generation or instruction-edit route. Dedicated TailSteer controls and the full upstream chat workflow are outside this interface. A3B requires a complete local BF16 snapshot. Its quantized variants remain unverified.

For dense txt2img with fully resident weights, the upstream runtime can batch guidance when its free-memory check passes. Offloaded and packed models keep sequential guidance. Forge preview updates use the sampler's existing pixels without retaining extra prediction tensors. To measure the effect on your card, compare the same checkpoint, size, prompt and seed after a warm-up. The console records generation time and peak allocated VRAM.

```mermaid
flowchart LR
    A[Forge checkpoint dropdown] --> B[U1.6 txt2img]
    A --> C[U1.6 img2img]
    B --> D[Generate draft]
    D --> E{Self-correction enabled?}
    E -->|Yes| F[Review and optionally redraw]
    E -->|No| G[Final image in Forge gallery]
    F --> G
    C --> H[Edit one source image]
    H --> G
```

## Model settings at a glance

![SenseNova and Looped-DiT workflow infographic](docs/assets/integration-overview.png)

| Choose | Use | Starting settings | Resources |
| --- | --- | --- | --- |
| U1 and U1.6 base | txt2img and experimental single-image edits | Start at 1024 × 1024, 50 steps, CFG 4 | Each release's own checkpoint folder |
| SenseNova U1.5 base | txt2img; experimental instruction editing in img2img | 1024 x 1024, 50 steps, CFG 4 | Matching U1.5 config/tokenizer |
| U1.5 official 8-step adapter | txt2img only | 8 steps, CFG 1; enable Fast | Base model plus official 8-step LoRA |
| Looped-DiT B16 / B32 | txt2img only | 512 x 512, 100 steps, CFG 6, loop depth 4 | Complete local FLAN-T5-Large |

Use the native checkpoint dropdown, Generate button, batch controls and gallery.
The external VAE/TE selector is hidden only while this extension owns the selected
checkpoint. Other models keep their normal controls.

## Current UI

Open **SenseNova - Project Invisible** in txt2img or img2img.
The primary controls are **Natural photo details** and **Use photo quality settings**.
Memory, DeGrid, adapters and Looped-DiT controls live in **Advanced**.
The loop-depth control and its settings button appear only for Looped-DiT.

### SenseNova U1.5

![SenseNova U1.5 current UI guide](docs/assets/ui-guide-u15.png)

For all editing, use the native **img2img** source and describe the change.
Disable the 8-step speed adapter for editing. Natural photo details add prompt
instructions; they do not retouch pixels or guarantee realism.

### Looped-DiT

![Looped-DiT current UI guide](docs/assets/ui-guide.png)

Select Looped-DiT and click **Advanced > Use Looped-DiT settings**.
This sets width/height, steps, CFG and loop depth, disables Natural photo details,
Fast and Think, and clears the U1.5 adapter path.

The pictures are **illustrated guides, not live screenshots**. Exact positions
vary by Forge version. [PNG and editable SVG originals](docs/assets) are included.
Optional diagram regeneration requires Pillow: run **python docs/build_visuals.py**.

## Download models

Open **Get models - manual or automatic**, select the model, then choose:

- **Manual (recommended)**: use the displayed links and folders.
- **Automatic**: press **Download selected model**. Downloads start only on request.

Refresh the checkpoint list after setup. Generation uses local model files.
Two progress bars report the current image and the full batch. Enabled previews
update at most once per second when a new step is available; the exact finished
image is published after final processing. **Unload SenseNova** releases either
engine. Switching checkpoints requests release at the next safe cancellation point.

U1.6 integration updated **November 27, 2026**. The illustrated U1.5 and Looped-DiT guides show the October UI.
Validation recorded on October 6: 62 tests, including small-model CUDA sampling
parity. This is not a full released-weight visual quality or speed benchmark.

## Install


1. Download this repository using **Code → Download ZIP**.
2. Extract it into Forge Neo’s `extensions` folder. Keep only one SenseNova extension installed.
3. Fully restart Forge. Choose the `sensenova` preset and your SenseNova checkpoint.
4. Open **Get models · manual or automatic** for model links or an optional download. Weights are not included.

The runtime source is bundled. Startup does not upgrade your Python packages.
Requires a compatible Forge Neo environment and NVIDIA CUDA GPU. Image editing is experimental.

## Start

Fully restart Forge. Choose the native `sensenova` UI preset, then your
SenseNova checkpoint. For photographs, try **1024×1024, 50 steps, CFG 4, batch 1**
using **Use photo quality settings**. This is slower than the old 30-step preset;
it follows the bundled official U1.5 base-model example and disables the speed adapter.
Use ordinary prompts; `Natural photo treatment` optionally adds visible
instructions for skin texture, realistic materials and restrained lighting.
It starts enabled for your photography preference; turn it off for artwork or
when you want exact raw prompt wording.
It does not retouch faces or guarantee every image will look photographic.

The normal width/height are respected (multiples of 32). The extension never
changes 1024 to 2048 or retries at a lower resolution after an OOM. 2048 is
closer to the published training buckets but costs substantially more work.

Put weights in `models/Stable-diffusion`; subfolders work. Keep matching
config/tokenizer files in the checkpoint's folder. The legacy `SenseNova-resources`
subfolder is for U1.5. You can explicitly choose a matching resources folder in Advanced.
Complete HF snapshots also appear in the normal dropdown.

Open **Get models · manual or automatic** to choose official U1, U1.5 or U1.6 snapshots, community U1.5 Q8 GGUF,
or Looped-DiT B16/B32. Manual download is the default. Automatic download begins only
after you click **Download selected model**; it also retrieves GGUF resources when
needed. Existing files are kept. Refresh the checkpoint dropdown after downloading.

## Controls

### Looped-DiT B16 / B32

Added October 6, 2026. Runtime pinned at `65a7705ad2954fa127721bd1131ea8f865688848`.
62 regression checks passed, including exact CPU Euler parity and exact CUDA
BF16 parity between the upstream sampler and our block-streamed sampler using
a small randomly initialized real LoopedMMDiT. Full released model weights were
not downloaded for this validation.

Choose either official Looped-DiT checkpoint from **Get models · manual or automatic**.
Place `looped-dit-b16.pt` or `looped-dit-b32.pt` in `models/Stable-diffusion`.
Place the complete `google/flan-t5-large` encoder/tokenizer in the sibling
`flan-t5-large` folder, or select its local folder in Advanced. Automatic setup
downloads both components only when requested. Generation uses local files only.
Refresh checkpoints, select Looped-DiT, then use **Use Looped-DiT settings**:
**512×512, 100 Euler steps, CFG 6, loop depth 4**. Lower loop depths reduce work;
image quality changes. Both B16 and B32 use the same native Generate, gallery,
batch saving, previews, current/overall progress bars and unload controls.

This is a separate pixel-space architecture, not a U1.5 upgrade or LoRA.
Its shared middle blocks, self-modulating attention and trained weights come
from the official MIT runtime. No separate VAE is used. Image editing, U1.5
speed adapters, Think mode and arbitrary quantized checkpoints are unsupported
for Looped-DiT. Its training and benchmark tools remain upstream; this extension
adds inference to Forge. Official full-weight visual quality and speed must be
validated on your machine; synthetic runtime tests do not establish either.

The Aikimi SenseNova Studio inspired explicit profile validation and memory
lifecycle checks. Its separate Studio, worker environment and Forge core code
are not installed by this extension. We preserve the native txt2img/img2img flow.

Sources: [Looped-DiT](https://github.com/OpenSenseNova/Looped-DiT),
[Aikimi SenseNova Studio](https://github.com/AiWithYou/aikimi-forge-neo/tree/neo/extensions-builtin/sensenova-u15-studio).

### SenseNova U1.5

- Two progress bars show the current image and the whole batch separately.
  Selecting another checkpoint releases SenseNova's model and tokenizer references
  and clears its unused CUDA cache. During sampling, release waits for the next
  safe cancellation point; shared libraries and other models' memory stay owned
  by Forge.

- **Advanced → DeGrid** optionally reduces tiny repeating 2-pixel grid patterns
  in both txt2img and img2img outputs. It defaults off. Enable it only for visible
  grids; this is not a general realism or sharpening filter. CPU cleanup runs once
  on the final image, skips clean images, and finishes before the processed image
  is saved and displayed as complete. It uses the Apache-2.0 ComfyUI-DeGrid core;
  source revision and license are included in `pi_sensenova/_degrid`.

- Native prompt, negative prompt, Steps, CFG, seed, image dimensions, batch
  size/count and output saving are honored. Batch images run sequentially to
  reduce peak memory. Each complete image is saved immediately.
- Negative prompt becomes an explicit `Avoid:` instruction inside the prompt;
  SenseNova has no separate SD-style negative-conditioning interface.
- Use **txt2img** for new images and **img2img** for all instruction editing.
  Empty img2img requests are rejected instead of silently creating a new image.
  Native img2img source is used for instruction editing. Masked inpainting and
  Hires fix are rejected with guidance. Third-party SD-specific processing
  scripts are not automatically compatible with this different architecture.
- Instruction editing is experimental: both tested INT8 and Q8 portrait edits
  increased contrast excessively. Native denoising strength does not apply to
  instruction editing. Text-to-image is the validated photography workflow.
- The official Euler flow sampler runs. Forge's Sampler/Scheduler selectors
  do not apply. The native progress bar reports image number, steps, percentage
  and ETA; the console shows a sampling bar too. The normal gallery shows the
  actual sample developing from noise, then the final image.
  Enabled previews update at most once per second when a new sampling step is ready,
  with the final frame shown immediately. A step taking longer than one second cannot
  supply a fresh frame each second. Forge's preview-disable settings are honored.
  Preview copies are limited to 512 pixels on the longest side;
  final output keeps its requested resolution and exact sampling computation.
- Normal generation remains full computation. For U1.5, Fast uses its official
  adapter with **8 steps and CFG 1–3**. U1.6 uses the recipe above. The adapter is applied as a
  removable runtime delta; it never overwrites quantized base weights.
- Model files, resources, memory settings and adapter identity determine cache
  behavior. Switching to another checkpoint releases SenseNova before Forge runs.
- The VAE / Text Encoder selector hides only while a SenseNova checkpoint is
  selected and returns for other models. Forge's native control is not removed.
- The named U1.5 adapter in `models/Lora/SenseNova` is found automatically for that release
  when the adapter override is blank; no download is started.

## Compatibility

The bundled runtime is pinned; launching never downloads weights or upgrades
torch/transformers. GGUF parsing is bundled under `vendor/deps`.
GGUF uses diffusers' GGUFLinear/dequantization with local shape-validated loading,
independent of stale optional-dependency probes in the host. Descriptor-tagged INT8 safetensors
use Forge's quantization classes on SenseNova-owned layers only. Unknown
layouts are refused. A filename or dropdown entry is not proof of support.

For packed weights, lower-memory modes use safe synchronous block streaming.
This preserves the exact stored weights and avoids the upstream offloader's
packed-tensor incompatibility. It trades transfer time for a much lower peak.

**Forge Neo stays untouched.** Host interface checks and regression tests
protect normal model calls. An arbitrary future Forge update still requires
testing; incompatible integration must fail clearly. Full restart is required
after updates or removal. See ARCHITECTURE.md and BENCHMARKS.md.

## Tests

Using Forge's Python, run `-B -m unittest discover -s tests -p "test_*.py" -v`.
`tests/gpu_benchmark.py` runs real models and writes images plus measured JSON.
GPU measurements apply to the recorded hardware and settings only.

## Troubleshooting

| Problem | Action |
| --- | --- |
| Missing resources | Select the matching local config/tokenizer folder. |
| Out of memory | Select a lower memory mode or explicitly request smaller dimensions. |
| Too much gloss | Enable Natural photo treatment; describe real lighting/materials and avoid beauty-retouching terms. |
| Fast adapter missing | Select the local official adapter, or turn Fast off. |
| Unsupported Forge interface | Disable the extension and restart; report the exact error with the Forge revision. |
| Model absent | Put it under Stable-diffusion and refresh the checkpoint list. |

Code: Apache-2.0. Model weights retain their upstream licenses. The adapter's
training source is SFT; pairing and image quality must be validated on the
chosen base. No model weights are included in the extension package.


## Special Thanks

- [**OpenSenseNova / Looped-DiT**](https://github.com/OpenSenseNova/Looped-DiT) - official model architecture and MIT inference runtime
- [**AiWithYou / Aikimi Forge Neo**](https://github.com/AiWithYou/aikimi-forge-neo) - SenseNova profile validation and memory lifecycle inspiration

- [**r/sdforall**](https://www.reddit.com/r/sdforall/) - community discussion and testing
- [**r/SECourses**](https://www.reddit.com/r/SECourses/) - community discussion and testing
- [**r/malcolmrey**](https://www.reddit.com/r/malcolmrey/) - community discussion and testing
- [**Haoming02 / sd-webui-forge-classic (neo branch)**](https://github.com/Haoming02/sd-webui-forge-classic/tree/neo) - the Forge Neo tree this extension targets
- [**ComfyUI**](https://github.com/comfyanonymous/ComfyUI) - reference for upstream sampler/scheduler coverage
- The Forge / AUTOMATIC1111 community - for the extension ecosystem this plugs into

**Forge Neo 2.34**  Update this extension and restart Forge to restore its UI presets. Earlier Forge versions still use the original preset setup.
