# 91 MANARS — phase 1 video lab

Single-script Diffusers image-to-video pipeline. **Free GPU only. No Codespaces generation, no ComfyUI, no paid endpoints.**

## Verified workspace (17 December 2026, Muscat)
- Kaggle account: Manar91. Notebook: https://www.kaggle.com/code/manar91/91-manars-free-gpu-video-lab
- Kaggle GPU and Internet require phone verification; notebook is saved, not GPU-tested there.
- Authorized fallback: https://colab.research.google.com/drive/1K-HPChvBtVV_xxgLlFDvcSQcSDY2AhNn
- Free Colab GPU observed: Tesla T4; nvidia-smi total 15360 MiB; PyTorch total 15637086208 bytes (14.563 GiB).

## Run
Select free T4 GPU in Colab (or GPU + Internet on a phone-verified Kaggle account). Upload the **clean reference**, never the brand image with captions.

```sh
python manars_i2v.py --image /path/to/clean-reference.jpg
```

With no image, the script checks GPU and dependencies, then stops without generating a random character. It always prints GPU and VRAM before downloading model weights. The GPU gate requires at least 12 GiB.

## Checkpoint and memory plan
Official non-gated 2B Diffusers-layout checkpoint: `Lightricks/LTX-Video`, pinned revision `8984fa25007f376c1a299016d0957a37a2f797bb`. This is the small original LTX-Video model, not a newer 13B/14B checkpoint, and not a distilled variant. Pipeline: `LTXImageToVideoPipeline`.

T4 uses float16 (native bf16 only on compute capability >=8). Prompt encoding runs separately on GPU, saves embeddings, releases the large T5 encoder, then loads the video transformer. Model CPU offload, VAE tiling and efficient SDPA are enabled; attention slicing is a fallback when SDPA is unavailable. `--low-memory` selects sequential CPU offload.

## Test
832×480, 121 frames at 24 fps (5.04 seconds), 30 steps, seed 91, silent MP4. Width/height are multiples of 32; frames follow 8n+1. **832×480 is the requested model-compatible landscape size, not mathematically exact 16:9.** The reference is center-cropped with lower framing to retain shoulders; the supplied source is already a close-up and cannot reveal an unseen upper body. Prompt asks for the same face, hair, outfit, colors and 2D illustration, warm smile and free-hand wave; no text or CGI. Identity/hand quality is not guaranteed by prompting.

## Resume and persistence
`MANARS_HOME` selects the state directory (default /kaggle/working/manars when /kaggle exists, otherwise /content/manars). It contains the HF model cache, dependency lock, cached prompt embeddings, per-stage JSONL logs, run config and completed video marker. Re-runs skip matching installed dependency versions, reuse cached downloads/embeddings and skip a completed video keyed by the image bytes and configuration. An interrupted denoising pass restarts that pass; this is stage-level resume, not mid-step latent resume.

**Free session disks are ephemeral. Cross-session reuse requires retaining/restoring MANARS_HOME on a mounted persistent volume. No Drive mount or permanent model backup has been configured automatically; GitHub stores code, not the multi-GB weights.** The HF cache requires substantial storage (about 27 GB observed for original weights). Do not assume a runtime reset preserves it. Saving a Kaggle notebook alone does not back up all weights.

Outputs: `$MANARS_HOME/runs/<hash>/manars-first-test.mp4` plus `complete.json`; timings and peak allocated VRAM: `$MANARS_HOME/stages.jsonl`. A stage can show a small nonzero baseline; VRAM is PyTorch peak allocated memory, not total reserved memory or host RAM.

## Dependencies
Pinned in the script: diffusers 0.35.1, transformers 4.49.0, accelerate 1.4.0, huggingface-hub 0.34.4, safetensors 0.6.2, sentencepiece 0.2.1, imageio 2.37.0, imageio-ffmpeg 0.6.0, Pillow 11.3.0. Existing CUDA-enabled PyTorch is retained and its version logged. Initial sentencepiece 0.2.0 failed building a wheel on Python 3.13; 0.2.1 installed. Unrelated preinstalled Gradio packages may warn about the Hub pin; this script does not use Gradio. TensorFlow and Flax imports are disabled.

## Official references
- https://huggingface.co/docs/diffusers/api/pipelines/ltx_video
- https://huggingface.co/Lightricks/LTX-Video
- https://github.com/Lightricks/LTX-Video
- https://github.com/huggingface/diffusers/blob/v0.35.1/src/diffusers/pipelines/ltx/pipeline_ltx_image2video.py

No model license is replaced by this repository; consult the official checkpoint's license before broader use.
