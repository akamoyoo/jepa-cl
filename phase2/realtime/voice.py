"""Single-stream runtime for a dedicated, unquantized Qwen3-Omni Talker."""
from pathlib import Path
import torch
from torch import nn
from safetensors.torch import load_file
class Linear(nn.Module):
    def __init__(self,base):
        super().__init__()
        self.base=base
        self.pair=None
    def forward(self,x):
        y=self.base(x)
        if self.pair is None:return y
        a,b=self.pair
        return y+(((x.float()@a.T)@b.T)*2).to(x.dtype)
class Voice:
    def __init__(self,model,tokenizer):
        self.tok=tokenizer
        self.current=None
        self.dev=model.get_input_embeddings().weight.device
        self.dt=model.get_input_embeddings().weight.dtype
        self.bank={'normal':load_file(str(Path(__file__).parent/'normal.safetensors'),device=str(self.dev))}
        self.layers=[]
        if len(model.model.layers)!=20 or model.config.speaker_id.get('chelsie')!=2301:raise ValueError('Unexpected Talker')
        for i,layer in enumerate(model.model.layers):
            for name in ('q_proj','k_proj','v_proj','o_proj'):
                base=getattr(layer.self_attn,name)
                stem=f'model.layers.{i}.self_attn.{name}.'
                for d in self.bank.values():
                    if (d[stem+'B'].shape[0],d[stem+'A'].shape[1])!=base.weight.shape:raise ValueError(stem)
                adapted=Linear(base)
                setattr(layer.self_attn,name,adapted)
                self.layers.append((adapted,stem))
        d=self.bank['normal']
        for mod,s in self.layers:mod.pair=(d[s+'A'],d[s+'B'])
        self.speaker=d['speaker_delta'].to(self.dt)
        self.key=d['scene_key'][0].to(self.dt)
        self.cue=d['scene_cue'][0].to(self.dt)
    def begin(self,opts,seen):
        return []
    def frame(self,tid):
        return self.cue
    def prefill(self,x,first):
        x[:,-3:-2]+=self.speaker
        x[:,-3:-2]+=self.key
        x[:,-1:]+=self.frame(first)
        return x

