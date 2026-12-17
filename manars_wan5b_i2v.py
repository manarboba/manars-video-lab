#!/usr/bin/env python3
import os,json,time,gc,subprocess,sys,hashlib
from pathlib import Path
from contextlib import contextmanager
ROOT=Path('/kaggle/working/manars/wan5b-test'); ROOT.mkdir(parents=True,exist_ok=True)
os.environ['HF_HOME']='/kaggle/working/manars/cache'
os.environ['USE_TF']='0';os.environ['USE_FLAX']='0';os.environ['TOKENIZERS_PARALLELISM']='false'
os.environ['PYTORCH_ALLOC_CONF']='expandable_segments:True'
import torch
@contextmanager
def stage(name):
    torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats();t=time.perf_counter();status='ok'
    try: yield
    except BaseException as e: status=repr(e);raise
    finally:
        torch.cuda.synchronize()
        row=dict(stage=name,seconds=round(time.perf_counter()-t,3),peak_vram_gib=round(torch.cuda.max_memory_allocated()/1024**3,3),status=status)
        print(json.dumps(row),flush=True)
        with (ROOT/'stages.jsonl').open('a') as f:f.write(json.dumps(row)+chr(10))
with stage('gpu_probe'):
    print(subprocess.getoutput('nvidia-smi'),flush=True)
    print('GPU',torch.cuda.get_device_name(0),torch.cuda.get_device_properties(0).total_memory,flush=True)
with stage('dependencies'):
    import importlib.metadata as md
    pins={'diffusers':'0.36.0','bitsandbytes':'0.51.0','transformers':'4.49.0','accelerate':'1.4.0','huggingface-hub':'0.34.4','ftfy':'6.3.1'}
    missing=[]
    for pkg,version in pins.items():
        try: installed=md.version(pkg)
        except md.PackageNotFoundError: installed=None
        if installed!=version: missing.append(pkg+'=='+version)
    if missing: subprocess.check_call([sys.executable,'-m','pip','install',*missing])
from diffusers import WanImageToVideoPipeline,AutoencoderKLWan,WanTransformer3DModel,BitsAndBytesConfig
from diffusers.schedulers.scheduling_unipc_multistep import UniPCMultistepScheduler
from transformers import UMT5EncoderModel,AutoTokenizer
from PIL import Image,ImageOps
MODEL='Wan-AI/Wan2.2-TI2V-5B-Diffusers'
REV='b8fff7315c768468a5333511427288870b2e9635'
PROMPT='She waves her raised right hand clearly from side to side three times, tilts her head slightly, blinks naturally, and her smile widens. Her long hair sways gently with the movement. Static camera, stable background, consistent face, skin tone, clothes, colors, and 2D hand-drawn animation style.'
NEG='CGI, 3D, photorealistic, rendered, text, captions, logo, face morphing, identity change, extra fingers, malformed hands, flicker, jitter, blurry'
CFG=dict(model=MODEL,revision=REV,width=832,height=480,frames=121,fps=24,steps=50,guidance=5.0,flow_shift=5.0,seed=91,prompt=PROMPT,negative=NEG,mode='WanImageToVideoPipeline, approved input image',text_dtype='bfloat16',video_dtype='float16',vae_dtype='float32')
CFG.update(quantization='4bit NF4 double quantization',diffusers='0.36.0',bitsandbytes='0.51.0')
imagepath=Path('/content/photo-a4ffe76f.jpg')
key=hashlib.sha256(imagepath.read_bytes()+json.dumps(CFG,sort_keys=True).encode()).hexdigest()[:16]
run=ROOT/key;run.mkdir(exist_ok=True);(run/'config.json').write_text(json.dumps(CFG,indent=2));out=run/'manars-wan-comparison.mp4'
if out.exists() and (run/'complete.json').exists():print('SKIP completed',out);sys.exit(0)
cache='/kaggle/working/manars/cache/hub'
ef=run/'embeddings.pt'
if not ef.exists():
    import shutil
    old=None
    for p in ROOT.glob('*/embeddings.pt'):
        cf=p.parent/'config.json'
        if p==ef or not cf.exists(): continue
        prior=json.loads(cf.read_text())
        if all(prior.get(k)==CFG[k] for k in ('model','revision','prompt','negative','text_dtype')):
            old=p;break
    if old: shutil.copyfile(old,ef)
if not ef.exists():
    with stage('prompt_encoding'):
        enc=UMT5EncoderModel.from_pretrained(MODEL,subfolder='text_encoder',revision=REV,torch_dtype=torch.bfloat16,device_map={'':'cuda:0'},low_cpu_mem_usage=True,cache_dir=cache)
        tok=AutoTokenizer.from_pretrained(MODEL,subfolder='tokenizer',revision=REV,cache_dir=cache)
        p=WanImageToVideoPipeline(tokenizer=tok,text_encoder=enc,transformer=None,vae=None,scheduler=None)
        with torch.inference_mode():pe,ne=p.encode_prompt(PROMPT,NEG,device=torch.device('cuda'),dtype=torch.bfloat16,max_sequence_length=512)
        assert torch.isfinite(pe).all() and torch.isfinite(ne).all(),'Nonfinite prompt embeddings; no inference started'
        torch.save(dict(prompt_embeds=pe.cpu().half(),negative_prompt_embeds=ne.cpu().half()),ef)
        del pe,ne,p,enc,tok;gc.collect();torch.cuda.empty_cache()
else:print('SKIP cached prompt encoding',flush=True)
emb=torch.load(ef,map_location='cpu',weights_only=True)
with stage('load_model'):
    vae=AutoencoderKLWan.from_pretrained(MODEL,subfolder='vae',revision=REV,torch_dtype=torch.float32,low_cpu_mem_usage=True,cache_dir=cache)
    quant=BitsAndBytesConfig(load_in_4bit=True,bnb_4bit_quant_type='nf4',bnb_4bit_use_double_quant=True,bnb_4bit_compute_dtype=torch.float16)
    transformer=WanTransformer3DModel.from_pretrained(MODEL,subfolder='transformer',revision=REV,quantization_config=quant,torch_dtype=torch.float16,device_map={'':'cuda:0'},cache_dir=cache,low_cpu_mem_usage=True)
    pipe=WanImageToVideoPipeline.from_pretrained(MODEL,revision=REV,transformer=transformer,vae=vae,text_encoder=None,tokenizer=None,torch_dtype=torch.float16,low_cpu_mem_usage=True,cache_dir=cache)
    pipe.scheduler=UniPCMultistepScheduler.from_config(pipe.scheduler.config,flow_shift=5.0)
    pipe.enable_model_cpu_offload();pipe.vae.enable_tiling()
with stage('prepare_reference'):
    image=ImageOps.fit(ImageOps.exif_transpose(Image.open(imagepath)).convert('RGB'),(832,480),method=Image.Resampling.LANCZOS,centering=(0.5,0.6));image.save(run/'reference-crop.png')
with stage('inference'):
    with torch.inference_mode():frames=pipe(image=image,**emb,width=832,height=480,num_frames=121,num_inference_steps=50,guidance_scale=5.0,generator=torch.Generator('cpu').manual_seed(91)).frames[0]
with stage('export'):
    from diffusers.utils import export_to_video
    import imageio.v2 as iio
    tmp=run/'partial.mp4';export_to_video(frames,str(tmp),fps=24,macro_block_size=1)
    r=iio.get_reader(str(tmp));meta=r.get_meta_data();n=r.count_frames();r.close()
    assert n==121 and tuple(meta['size'])==(832,480)
    tmp.replace(out);(run/'complete.json').write_text(json.dumps(dict(config=CFG,frames=n,metadata=meta,output=str(out)),indent=2,default=str))
    print('VERIFIED_OUTPUT',out,'frames',n,'seconds',n/24,flush=True)
