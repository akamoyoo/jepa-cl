"""GPU replay for the local talker's fixed-size blocks. Keep attention at its real length.
One dedicated inference stream per instance. Shared graph memory requires ordered replay.
"""
import torch
import torch.nn.functional as F
from transformers.models.qwen3_omni_moe.modeling_qwen3_omni_moe import apply_rotary_pos_emb

class StaticTalk:
    def __init__(self,talker):
        self.tt=talker
        self.m=m=talker.model
        cfg=m.config
        p=next(m.parameters())
        dt=p.dtype
        device=p.device
        self.x=torch.zeros(1,1,cfg.hidden_size,device=device,dtype=dt)
        self.a=torch.zeros(1,1,cfg.num_attention_heads*cfg.head_dim,device=device,dtype=dt)
        self.pos=torch.zeros(1,device=device,dtype=torch.long)
        self.cos,self.sin=m.rotary_emb(self.x,self.pos.view(1,1,1).expand(3,1,1))
        self.blocks=[]
        self.results=[]
        stream=torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(3):
                for i in range(len(m.layers)+1):self.block(i)
        torch.cuda.current_stream().wait_stream(stream)
        pool=torch.cuda.graph_pool_handle()
        for i in range(len(m.layers)+1):
            g=torch.cuda.CUDAGraph()
            with torch.cuda.graph(g,pool=pool):y=self.block(i)
            self.blocks.append(g)
            self.results.append(y)
    def block(self,i):
        if i:
            prev=self.m.layers[i-1]
            y=self.x+prev.self_attn.o_proj(self.a)
            z=prev.mlp(prev.post_attention_layernorm(y))
            self.x.copy_(y+(z[0] if isinstance(z,tuple) else z))
        if i==len(self.m.layers):
            out=self.m.norm(self.x)
            return out,self.tt.codec_head(out)
        layer=self.m.layers[i]
        a=layer.self_attn
        h=layer.input_layernorm(self.x)
        shp=(1,1,-1,a.head_dim)
        q=a.q_norm(a.q_proj(h).view(shp)).transpose(1,2)
        k=a.k_norm(a.k_proj(h).view(shp)).transpose(1,2)
        v=a.v_proj(h).view(shp).transpose(1,2)
        q,k=apply_rotary_pos_emb(q,k,self.cos,self.sin)
        return q,k,v
    def start(self,cache):
        self.cache=cache
        self.n=cache.get_seq_length()
        return True
    def run(self,x):
        self.x.copy_(x)
        self.pos.fill_(self.n)
        cos,sin=self.m.rotary_emb(x,self.pos.view(1,1,1).expand(3,1,1))
        self.cos.copy_(cos)
        self.sin.copy_(sin)
        self.n+=1
        for i,ly in enumerate(self.m.layers):
            self.blocks[i].replay()
            q,k,v=self.results[i]
            kk,vv=self.cache.update(k,v,i,{'cos':cos,'sin':sin,'cache_position':self.pos})
            y=F.scaled_dot_product_attention(q,kk,vv,is_causal=False,scale=ly.self_attn.scaling,enable_gqa=True)
            self.a.copy_(y.transpose(1,2).reshape(1,1,-1))
        self.blocks[-1].replay()
        return self.results[-1]
