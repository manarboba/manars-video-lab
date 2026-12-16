#!/usr/bin/env python3
"""91 MANARS phase 1. Run with Python, not Codespaces. No reference = no generation.
Sources: https://huggingface.co/docs/diffusers/api/pipelines/ltx_video
https://huggingface.co/Lightricks/LTX-Video
https://github.com/Lightricks/LTX-Video
Persist MANARS_HOME externally between free runtime resets; session disks are ephemeral.
"""
import os, sys, json, time, hashlib, subprocess, argparse, importlib.metadata as metadata
from pathlib import Path
from contextlib import contextmanager

ROOT = Path(os.environ.get('MANARS_HOME', '/kaggle/working/manars' if Path('/kaggle').exists() else '/content/manars'))
ROOT.mkdir(parents=True, exist_ok=True)
os.environ['HF_HOME'] = str(ROOT / 'cache')
os.environ['HF_HUB_DISABLE_TELEMETRY'] = '1'
os.environ['USE_TF'] = '0'
os.environ['USE_FLAX'] = '0'
LOG = ROOT / 'stages.jsonl'
TORCH = None
@contextmanager
def stage(name):
    start = time.perf_counter()
    if TORCH is not None and TORCH.cuda.is_available():
        TORCH.cuda.synchronize(); TORCH.cuda.reset_peak_memory_stats()
    status = 'ok'
    try:
        yield
    except BaseException as e:
        status = repr(e)
        raise
    finally:
        peak = 0
        if TORCH is not None and TORCH.cuda.is_available():
            TORCH.cuda.synchronize(); peak = TORCH.cuda.max_memory_allocated()
        row = dict(stage=name, seconds=round(time.perf_counter()-start,3), peak_vram_gib=round(peak/1024**3,3), status=status)
        print(json.dumps(row), flush=True)
        with LOG.open('a') as f: f.write(json.dumps(row)+'\n')

def main():
    global TORCH
    ap=argparse.ArgumentParser()
    ap.add_argument('--image', type=Path)
    ap.add_argument('--prepare-only', action='store_true')
    ap.add_argument('--low-memory', action='store_true', help='Sequential rather than model CPU offload')
    a=ap.parse_args()
    # GPU inspection always precedes installation and ALL model downloads.
    with stage('gpu_probe'):
        import torch
        TORCH=torch
        print(subprocess.getoutput('nvidia-smi'), flush=True)
        if not torch.cuda.is_available(): raise RuntimeError('CUDA GPU unavailable; stop without downloading model')
        p=torch.cuda.get_device_properties(0)
        info=dict(name=p.name,total_memory_bytes=p.total_memory,torch=torch.__version__)
        print(json.dumps(info), flush=True)
        (ROOT/'gpu.json').write_text(json.dumps(info,indent=2))
        if p.total_memory < 12*1024**3: raise RuntimeError('Less than 12 GiB; stop for memory-plan review')
    pins={'diffusers':'0.35.1','transformers':'4.49.0','accelerate':'1.4.0','huggingface-hub':'0.34.4','safetensors':'0.6.2','sentencepiece':'0.2.1','imageio':'2.37.0','imageio-ffmpeg':'0.6.0','Pillow':'11.3.0'}
    with stage('dependencies'):
        missing=[]
        for name,version in pins.items():
            try: installed=metadata.version(name)
            except metadata.PackageNotFoundError: installed=None
            if installed!=version: missing.append(name+'=='+version)
        if missing: subprocess.check_call([sys.executable,'-m','pip','install','--disable-pip-version-check',*missing])
        else: print('Pinned dependencies already installed; skipped pip',flush=True)
        (ROOT/'requirements.lock.json').write_text(json.dumps(pins,indent=2))
    # Official Diffusers-layout 2B checkpoint, NOT the newer 13B models.
    model='Lightricks/LTX-Video'
    revision='8984fa25007f376c1a299016d0957a37a2f797bb'
    prompt=('The same young woman from the reference illustration smiles warmly at the camera and gently waves her free hand. '
            'Static camera, gentle natural motion. Preserve exactly the reference face, long dark brown hair, light brown eyes, light skin, '
            'winged eyeliner, pink lipstick, pink lace-trimmed robe and small heart pendant. '
            '1990s Disney-inspired hand-drawn 2D cartoon illustration, clean outlines, flat colors, identical pink color palette and room. '
            'Consistent character identity throughout. No speech, no text, no captions.')
    negative='CGI, 3D, photorealistic, rendered, text, captions, logo, face morphing, identity change, extra fingers, malformed hands, flicker, jitter, blurry'
    cfg=dict(model=model,revision=revision,width=832,height=480,frames=121,fps=24,steps=30,seed=91,prompt=prompt,negative=negative)
    (ROOT/'config.json').write_text(json.dumps(cfg,indent=2))
    if not a.image or not a.image.is_file():
        print('WAITING_FOR_REFERENCE_IMAGE: no random image will be used',flush=True); return
    key=hashlib.sha256(a.image.read_bytes()+json.dumps(cfg,sort_keys=True).encode()).hexdigest()[:16]
    run=ROOT/'runs'/key; run.mkdir(parents=True,exist_ok=True)
    output=run/'manars-first-test.mp4'
    if output.exists() and (run/'complete.json').exists():
        print('SKIP completed generation:',output,flush=True); return
    import gc
    from diffusers import LTXImageToVideoPipeline
    dtype=torch.bfloat16 if torch.cuda.get_device_capability(0)[0] >= 8 else torch.float16
    embedding_file=run/'prompt_embeddings.pt'
    if not embedding_file.exists():
        with stage('prompt_encoding'):
            from transformers import T5EncoderModel, T5TokenizerFast
            encoder=T5EncoderModel.from_pretrained(model,subfolder='text_encoder',revision=revision,torch_dtype=dtype,device_map={'':'cuda:0'},cache_dir=str(ROOT/'cache'/'hub'),low_cpu_mem_usage=True)
            tokenizer=T5TokenizerFast.from_pretrained(model,subfolder='tokenizer',revision=revision,cache_dir=str(ROOT/'cache'/'hub'))
            prompt_pipe=LTXImageToVideoPipeline(scheduler=None,vae=None,transformer=None,text_encoder=encoder,tokenizer=tokenizer)
            with torch.inference_mode():
                encoded=prompt_pipe.encode_prompt(prompt=prompt,negative_prompt=negative,do_classifier_free_guidance=True,device=torch.device('cuda'))
            torch.save({k:v.cpu() for k,v in zip(['prompt_embeds','prompt_attention_mask','negative_prompt_embeds','negative_prompt_attention_mask'],encoded)},embedding_file)
            del encoded,prompt_pipe,encoder,tokenizer
            gc.collect(); torch.cuda.empty_cache()
    else: print('SKIP cached prompt_encoding',flush=True)
    embeddings=torch.load(embedding_file,map_location='cpu',weights_only=True)
    with stage('load_model'):
        print('Chosen 2B model:',model,'revision:',revision,'dtype:',dtype,flush=True)
        pipe=LTXImageToVideoPipeline.from_pretrained(model,revision=revision,text_encoder=None,tokenizer=None,torch_dtype=dtype,cache_dir=str(ROOT/'cache'/'hub'),low_cpu_mem_usage=True)
        if a.low_memory: pipe.enable_sequential_cpu_offload()
        else: pipe.enable_model_cpu_offload()
        pipe.vae.enable_tiling()
        if not hasattr(torch.nn.functional,'scaled_dot_product_attention'): pipe.enable_attention_slicing('max')
        (ROOT/'model_ready.json').write_text(json.dumps(dict(model=model,revision=revision,dtype=str(dtype))))
    if a.prepare_only:
        print('MODEL_READY; prepare-only: no inference',flush=True); return
    with stage('prepare_reference'):
        from PIL import Image,ImageOps
        image=ImageOps.exif_transpose(Image.open(a.image)).convert('RGB')
        # Center crop with slightly lower framing to retain shoulders/outfit.
        image=ImageOps.fit(image,(832,480),method=Image.Resampling.LANCZOS,centering=(0.5,0.6))
        image.save(run/'reference-crop.png')
    with stage('inference'):
        with torch.inference_mode():
            frames=pipe(image=image,**embeddings,width=832,height=480,num_frames=121,frame_rate=24,num_inference_steps=30,guidance_scale=3.0,generator=torch.Generator('cpu').manual_seed(91)).frames[0]
    with stage('export'):
        from diffusers.utils import export_to_video
        temporary=run/'partial.mp4'
        export_to_video(frames,str(temporary),fps=24,macro_block_size=1)
        import imageio.v2 as iio
        reader=iio.get_reader(str(temporary)); meta=reader.get_meta_data(); count=reader.count_frames(); reader.close()
        if count!=121 or tuple(meta['size'])!=(832,480): raise RuntimeError('Export verification failed: '+str(meta))
        temporary.replace(output)
        (run/'complete.json').write_text(json.dumps(dict(config=cfg,frames=count,metadata=meta,output=str(output)),indent=2,default=str))
        print('VERIFIED_OUTPUT',output,'frames',count,'duration_seconds',count/24,flush=True)

if __name__=='__main__': main()
