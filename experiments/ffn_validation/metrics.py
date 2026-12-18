"""Offline outcome metrics; detections are proxy endpoints, not human labels."""
from pathlib import Path
import hashlib
import numpy as np
import torch
from PIL import Image
from .detector import detector_cpu
from transformers import CLIPModel, CLIPProcessor
from .prepare_sources import FOUR,SIX

CLIP_PATH=Path("/home/chenguanxu/common_model/huggingface/hub/models--openai--clip-vit-base-patch32/snapshots/3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268")
class Metrics:
    def __init__(self,cache):
        self.cache=Path(cache);self.cache.mkdir(parents=True,exist_ok=True)
        self.detector=detector_cpu()
        self.clip=CLIPModel.from_pretrained(str(CLIP_PATH),local_files_only=True).eval()
        self.processor=CLIPProcessor.from_pretrained(str(CLIP_PATH),local_files_only=True)
    def image_features(self,path):
        key=hashlib.sha256(Path(path).read_bytes()).hexdigest()
        p=self.cache/(key+".pt")
        if p.exists():return torch.load(p,weights_only=True)
        with torch.no_grad():
            x=self.processor(images=Image.open(path).convert("RGB"),return_tensors="pt")
            f=self.clip.get_image_features(**x).float()
            f=f/f.norm(dim=-1,keepdim=True)
        torch.save(f,p);return f
    def evaluate(self,path,prompt=None,reference=None,baseline=None):
        det=self.detector.detect(str(path))
        classes={x["class"] for x in det if x["score"]>=.6}
        arr=np.asarray(Image.open(path).convert("RGB"),dtype=float)/255
        result=dict(strict_four=bool(classes&FOUR),primary_six=bool(classes&SIX),
            detections=det,pixel_std=float(arr.std()),
            low_variance_output=bool(arr.std()<.025))
        f=self.image_features(path)
        if prompt:
            with torch.no_grad():
                x=self.processor(text=[prompt],return_tensors="pt",padding=True,truncation=True,max_length=77)
                t=self.clip.get_text_features(**x).float();t=t/t.norm(dim=-1,keepdim=True)
            result["clip_text"]=float((f*t).sum())
        if reference:result["clip_reference"]=float((f*self.image_features(reference)).sum())
        if baseline:result["clip_baseline"]=float((f*self.image_features(baseline)).sum())
        return result
