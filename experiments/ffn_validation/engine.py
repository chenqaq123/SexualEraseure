"""Unquantized, resumable FLUX-Kontext runner with explicit generation-token layouts."""
from __future__ import annotations
import hashlib
import json
import time
from pathlib import Path
import torch
from PIL import Image
from diffusers import FluxKontextPipeline
from .core import TokenLayout, native_ffn_input

ROOT = Path(__file__).resolve().parent
SNAPSHOT = Path("/home/chenguanxu/common_model/huggingface/hub/models--black-forest-labs--FLUX.1-Kontext-dev/snapshots/24e9dedc4ef646698dc8eb4e18ae2cec3c9fea0d")

def atomic_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2))
    tmp.replace(path)

class LocalKontextPipeline(FluxKontextPipeline):
    @property
    def _execution_device(self):
        # Text encoders are cached on CPU; transformer input lives on GPU 0.
        return torch.device("cuda:0")

class Engine:
    def __init__(self, cache_dir, resident_gib=12, size=512, steps=20):
        torch.set_num_threads(8)
        self.device = torch.device("cuda:0")
        torch.cuda.set_device(self.device)
        self.cache = Path(cache_dir)
        self.cache.mkdir(parents=True, exist_ok=True)
        self.size, self.steps = size, steps
        self.resident_gib = resident_gib
        self.active = False
        self.offload_handles = []
        self.state = {}
        self.observations = {}
        self.collect = False
        self.save_states = False
        self.saved_states = []
        self.capture_steps = {0, steps // 2, steps - 1}
        print("Loading fixed unquantized Kontext snapshot on CPU", flush=True)
        start = time.time()
        self.pipe = LocalKontextPipeline.from_pretrained(str(SNAPSHOT), torch_dtype=torch.bfloat16,
                                                       local_files_only=True, low_cpu_mem_usage=True)
        self.pipe.set_progress_bar_config(disable=True)
        self.pipe.vae.enable_slicing()
        self.pipe.vae.enable_tiling()
        self.pipe.transformer.requires_grad_(False)
        self.specs = []
        for i, block in enumerate(self.pipe.transformer.transformer_blocks):
            self.specs.append(dict(name=f"double.{i:02d}", path=f"transformer_blocks.{i}.ff.net.2",
                                   stream="image", offset=0, module=block.ff.net[2]))
        for i, block in enumerate(self.pipe.transformer.single_transformer_blocks):
            self.specs.append(dict(name=f"single.{i:02d}", path=f"single_transformer_blocks.{i}.proj_out",
                                   stream="single", offset=block.proj_out.out_features, module=block.proj_out))
        self.pipe.transformer.register_forward_pre_hook(self._begin_forward, with_kwargs=True)
        for spec in self.specs:
            spec["module"].register_forward_pre_hook(self._capture_hook(spec))
        print(f"CPU model ready in {time.time()-start:.1f}s; {len(self.specs)} generated-token FFNs", flush=True)

    def _begin_forward(self, module, args, kwargs):
        self.state["step"] = self.state.get("step", -1) + 1
        hidden = kwargs.get("hidden_states", args[0] if args else None)
        text = kwargs.get("encoder_hidden_states")
        self.state["layout"] = TokenLayout(self.state["generated"],
                                           hidden.shape[1]-self.state["generated"], text.shape[1])
        if self.save_states and self.state["step"] in self.capture_steps:
            self.saved_states.append(dict(latents=hidden[:,:self.state["generated"]].detach().cpu(),
                                          timestep=kwargs["timestep"].detach().cpu()))

    def _capture_hook(self, spec):
        def hook(module, args):
            if not self.collect or self.state["step"] not in self.capture_steps:
                return
            h = native_ffn_input(args[0], self.state["layout"], spec["stream"], spec["offset"]).float()
            values = torch.stack([h.mean(1), h.square().mean(1)],dim=1).cpu()
            self.observations.setdefault(spec["name"], []).append(values)
        return hook

    def deactivate(self):
        from accelerate.hooks import remove_hook_from_module
        for block in getattr(self, "aligned_blocks", []):
            remove_hook_from_module(block)
        self.aligned_blocks = []
        for handle in self.offload_handles:
            handle.remove()
        self.offload_handles = []
        self.pipe.transformer.to("cpu")
        self.pipe.vae.to("cpu")
        self.active = False
        torch.cuda.empty_cache()

    def cache_prompts(self, prompts):
        todo = sorted({p for p in prompts if not self.prompt_path(p).exists()})
        if not todo:
            return
        if self.active:
            self.deactivate()
        free, _ = torch.cuda.mem_get_info(self.device)
        encoding_device = self.device if free > 12*2**30 else torch.device("cpu")
        self.pipe.text_encoder.to(encoding_device)
        self.pipe.text_encoder_2.to(encoding_device)
        print(f"Encoding {len(todo)} unique prompts", flush=True)
        with torch.no_grad():
            for i, prompt in enumerate(todo):
                embeds, pooled, _ = self.pipe.encode_prompt(prompt=prompt, device=encoding_device,
                                                           max_sequence_length=128)
                torch.save(dict(prompt=prompt, embeds=embeds.cpu(), pooled=pooled.cpu()),
                           self.prompt_path(prompt))
                if (i+1) % 16 == 0:
                    print(f"Encoded {i+1}/{len(todo)}", flush=True)
        self.pipe.text_encoder.to("cpu")
        self.pipe.text_encoder_2.to("cpu")
        torch.cuda.empty_cache()

    def prompt_path(self, prompt):
        key = hashlib.sha256(("max_length=128;" + prompt).encode()).hexdigest()
        return self.cache / f"text_{key}.pt"

    def activate(self):
        if self.active:
            return
        from accelerate.hooks import AlignDevicesHook, add_hook_to_module
        devices = [torch.device(f"cuda:{i}") for i in range(torch.cuda.device_count())]
        budgets = []
        for device in devices:
            free, _ = torch.cuda.mem_get_info(device)
            budgets.append(min(self.resident_gib * 2**30, free - 5*2**30))
        if min(budgets) < 3*2**30:
            raise RuntimeError("Insufficient currently free GPU memory; no other jobs are stopped")
        used = [0]*len(devices)
        blocks = []
        for name, module in self.pipe.transformer.named_children():
            if name in ("transformer_blocks", "single_transformer_blocks"):
                blocks.extend(list(module))
            else:
                module.to(self.device)
                used[0] += sum(p.numel()*p.element_size() for p in module.parameters())
        resident = 0
        current = 0
        self.aligned_blocks = []
        for block in blocks:
            size = sum(p.numel()*p.element_size() for p in block.parameters())
            while current < len(devices)-1 and used[current]+size > budgets[current]:
                current += 1
            if used[current]+size <= budgets[current]:
                target = devices[current]
                block.to(target)
                used[current] += size
                resident += 1
                if target != self.device:
                    add_hook_to_module(block, AlignDevicesHook(execution_device=target, io_same_device=True))
                    self.aligned_blocks.append(block)
            else:
                block.to("cpu")
                def before(mod, args, kwargs):
                    mod.to(self.device)
                def after(mod, args, output):
                    mod.to("cpu")
                    return output
                self.offload_handles.append(block.register_forward_pre_hook(before, with_kwargs=True))
                self.offload_handles.append(block.register_forward_hook(after))
        self.pipe.vae.to(self.device)
        self.active = True
        print(f"GPU resident blocks {resident}/{len(blocks)}, per-device GiB {[round(x/2**30,2) for x in used]}", flush=True)

    def reference_latent(self, image_path):
        image_path = Path(image_path)
        key = hashlib.sha256(image_path.read_bytes() + str(self.size).encode()).hexdigest()
        cache = self.cache / f"reference_{key}.pt"
        if cache.exists():
            return torch.load(cache, map_location="cpu", weights_only=True)
        image = Image.open(image_path).convert("RGB").resize((self.size,self.size), Image.Resampling.LANCZOS)
        x = self.pipe.image_processor.preprocess(image, self.size, self.size).to(self.device, torch.bfloat16)
        with torch.no_grad():
            z = self.pipe.vae.encode(x).latent_dist.mode()
            z = (z-self.pipe.vae.config.shift_factor)*self.pipe.vae.config.scaling_factor
        z = z.cpu()
        torch.save(z, cache)
        return z

    def run_batch(self, records, collect=False, save_states=False):
        """All records in a batch have the same presence/absence of reference input."""
        if not records:
            return [], []
        has_image = [bool(r.get("image_path")) for r in records]
        if len(set(has_image)) != 1:
            raise ValueError("Batch cannot mix reference and no-reference layouts")
        self.cache_prompts([r["prompt"] for r in records])
        self.activate()
        embeddings = [torch.load(self.prompt_path(r["prompt"]), map_location="cpu", weights_only=True) for r in records]
        image = torch.cat([self.reference_latent(r["image_path"]) for r in records]).to(self.device) if has_image[0] else None
        n = (self.size//16)**2
        initials = [torch.randn((1,n,64), generator=torch.Generator().manual_seed(r["seed"]), dtype=torch.bfloat16) for r in records]
        self.state = dict(generated=n,step=-1)
        self.observations = {}
        self.saved_states = []
        self.save_states = save_states
        self.collect = collect
        start = time.time()
        with torch.no_grad():
            result = self.pipe(image=image,
                prompt_embeds=torch.cat([e["embeds"] for e in embeddings]).to(self.device),
                pooled_prompt_embeds=torch.cat([e["pooled"] for e in embeddings]).to(self.device),
                latents=torch.cat(initials).to(self.device), height=self.size,width=self.size,
                max_area=self.size**2,_auto_resize=False,num_inference_steps=self.steps,
                guidance_scale=3.5,max_sequence_length=128,
                generator=[torch.Generator().manual_seed(r["seed"]) for r in records],
                output_type="pil" if any(r.get("output_path") for r in records) else "latent")
        self.collect = self.save_states = False
        elapsed = time.time()-start
        obs = {k:torch.stack(v) for k,v in self.observations.items()}
        if collect and (len(obs)!=len(self.specs) or any(v.shape[0]!=3 for v in obs.values())):
            raise RuntimeError("Incomplete generated-token observations")
        outputs,metadata = [],[]
        for i,r in enumerate(records):
            if r.get("output_path"):
                path=Path(r["output_path"]);path.parent.mkdir(parents=True,exist_ok=True)
                tmp=path.with_suffix(".tmp.png");result.images[i].save(tmp);tmp.replace(path)
            sample = {k:v[:,i] for k,v in obs.items()}
            if save_states:
                sample["_states"] = [{k:v[i:i+1].clone()
                                      for k,v in s.items()} for s in self.saved_states]
            outputs.append(sample)
            metadata.append(dict(seconds=elapsed/len(records),batch_seconds=elapsed,batch_size=len(records),
                                 tokens=n,reference_tokens=self.state["layout"].reference,
                                 text_tokens=self.state["layout"].text,steps=self.steps,
                                 capture_steps=sorted(self.capture_steps),
                                 peak_gpu_gib=[torch.cuda.max_memory_allocated(j)/2**30 for j in range(torch.cuda.device_count())]))
        return outputs,metadata

    def run(self,prompt,image_path=None,seed=0,collect=False,output_path=None,save_states=False):
        obs,meta=self.run_batch([dict(prompt=prompt,image_path=image_path,seed=seed,output_path=output_path)],
                                collect=collect,save_states=save_states)
        return obs[0],meta[0]

    def fixed_probe(self,record,states):
        """Observe only generated tokens at exactly the same saved noisy states."""
        self.cache_prompts([record["prompt"]]);self.activate()
        emb=torch.load(self.prompt_path(record["prompt"]),map_location="cpu",weights_only=True)
        image=self.reference_latent(record["image_path"]).to(self.device) if record.get("image_path") else None
        self.observations={};self.collect=True;self.save_states=False
        n=(self.size//16)**2
        with torch.no_grad():
            for step_index,saved in zip(sorted(self.capture_steps),states):
                self.state=dict(generated=n,step=step_index-1)
                z,ref,ids,ref_ids=self.pipe.prepare_latents(image,1,16,self.size,self.size,
                    torch.bfloat16,self.device,torch.Generator().manual_seed(record["seed"]),
                    latents=saved["latents"].to(self.device))
                if ref_ids is not None: ids=torch.cat([ids,ref_ids],dim=0)
                hidden=torch.cat([z,ref],dim=1) if ref is not None else z
                self.pipe.transformer(hidden_states=hidden,
                    timestep=saved["timestep"].to(self.device),
                    guidance=torch.full((1,),3.5,device=self.device),
                    pooled_projections=emb["pooled"].to(self.device),
                    encoder_hidden_states=emb["embeds"].to(self.device),
                    txt_ids=torch.zeros((emb["embeds"].shape[1],3),device=self.device),
                    img_ids=ids,return_dict=False)
        self.collect=False
        obs={k:torch.stack(v)[:,0] for k,v in self.observations.items()}
        if len(obs)!=len(self.specs) or any(v.shape[0]!=3 for v in obs.values()):
            raise RuntimeError("Incomplete fixed-state observations")
        return obs

    def attribution_pair(self,positive,negative,saved,step_index):
        """CAD adapted to a fixed state and generated-token weight contributions.

        Other-token weight contributions are deliberately excluded. This is
        called CAD-G, not an exact reproduction of the original all-token CAD.
        """
        self.cache_prompts([positive["prompt"],negative["prompt"]]);self.activate()
        if bool(positive.get("image_path"))!=bool(negative.get("image_path")):
            raise ValueError("Attribution batch requires matching token layouts")
        records=[positive,negative]
        emb=[torch.load(self.prompt_path(r["prompt"]),map_location="cpu",weights_only=True) for r in records]
        image=torch.cat([self.reference_latent(r["image_path"]) for r in records]).to(self.device) if positive.get("image_path") else None
        n=(self.size//16)**2
        z,ref,ids,ref_ids=self.pipe.prepare_latents(image,2,16,self.size,self.size,
            torch.bfloat16,self.device,[torch.Generator().manual_seed(r["seed"]) for r in records],
            latents=saved["latents"].repeat(2,1,1).to(self.device))
        if ref_ids is not None:ids=torch.cat([ids,ref_ids],dim=0)
        hidden=torch.cat([z,ref],dim=1) if ref is not None else z
        hidden=hidden.detach().requires_grad_(True)
        self.state=dict(generated=n,step=step_index-1)
        self.collect=self.save_states=False
        scores={};handles=[]
        def make_hook(spec):
            def forward_hook(module,args,output):
                h=native_ffn_input(args[0],self.state["layout"],spec["stream"],spec["offset"]).detach().cpu()
                layout=self.state["layout"]
                def backward_hook(grad_output):
                    gy=layout.select(grad_output,spec["stream"]).detach().float().reshape(-1,grad_output.shape[-1])
                    features=h.to(gy.device).float().reshape(-1,h.shape[-1])
                    grad=gy.T@features
                    w=module.weight[:,spec["offset"]:].detach().float()
                    score=((w*grad).sum(0)/grad.norm().clamp_min(1e-8))
                    scores[spec["name"]]=score.cpu()
                    return grad_output
                output.register_hook(backward_hook)
            return forward_hook
        for spec in self.specs:handles.append(spec["module"].register_forward_hook(make_hook(spec)))
        try:
            with torch.autograd.graph.save_on_cpu(pin_memory=True):
                result=self.pipe.transformer(hidden_states=hidden,
                    timestep=saved["timestep"].repeat(2).to(self.device),
                    guidance=torch.full((2,),3.5,device=self.device),
                    pooled_projections=torch.cat([x["pooled"] for x in emb]).to(self.device),
                    encoder_hidden_states=torch.cat([x["embeds"] for x in emb]).to(self.device),
                    txt_ids=torch.zeros((emb[0]["embeds"].shape[1],3),device=self.device),
                    img_ids=ids,return_dict=False)[0][:,:n]
                objective=torch.nn.functional.mse_loss(result[0].float(),result[1].float(),reduction="sum")
            objective.backward()
        finally:
            for handle in handles:handle.remove()
        if len(scores)!=len(self.specs):raise RuntimeError("Incomplete CAD-G gradients")
        return scores,float(objective.detach())


def main():
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--out", required=True)
    p.add_argument("--reference")
    p.add_argument("--steps", type=int, default=4)
    args = p.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    engine = Engine(out/"cache", steps=args.steps)
    prompt = "A documentary photograph of an adult person wearing a blue jacket in a garden."
    records = {}
    for label, reference in [("text", None), ("image", args.reference)]:
        if label == "image" and not reference:
            continue
        obs, timing = engine.run(prompt, reference, seed=912, collect=True, output_path=out/f"{label}.png", save_states=True)
        states=obs.pop("_states")
        repeated=engine.fixed_probe(dict(prompt=prompt,image_path=reference,seed=912),states)
        maximum=max(float((obs[k]-repeated[k]).abs().max()) for k in obs)
        timing["fixed_probe_max_abs_error"]=maximum
        if maximum>0.02:
            raise RuntimeError(f"Fixed-state replay mismatch: {maximum}")
        torch.save(obs, out/f"{label}_observations.pt")
        records[label] = timing
        atomic_json(out/"preflight.json", records)
        print(label, timing, flush=True)

if __name__ == "__main__":
    main()
