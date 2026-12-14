import torch, transformers
from transformers import AutoConfig, AutoModelForImageTextToText
from accelerate import init_empty_weights
for m in ["Qwen/Qwen3-VL-4B-Instruct","google/gemma-4-12B-it"]:
    c=AutoConfig.from_pretrained(m)
    with init_empty_weights():
        mod=AutoModelForImageTextToText.from_config(c)
    print("==",m,type(mod).__name__)
    for n,x in mod.named_modules():
        if isinstance(x,torch.nn.ModuleList) and len(x)>10: print(" ML",n,len(x),type(x[0]).__name__)
        if n.endswith("norm") and n.count(".")<=3: print(" norm",n,type(x).__name__)
    print(" out emb", type(mod.get_output_embeddings()).__name__, [n for n,_ in mod.named_children()], [n for n,_ in mod.model.named_children()])
    if "gemma" in m:
        import inspect
        L=[x for n,x in mod.named_modules() if isinstance(x,torch.nn.ModuleList) and len(x)==c.text_config.num_hidden_layers][0]
        src=inspect.getsource(type(L[0]).forward); print(src[-1500:])
        print({k:getattr(c.text_config,k,None) for k in ["hidden_size_per_layer_input","num_kv_shared_layers","final_logit_softcapping","attn_logit_softcapping"]})
        print({k:v for k,v in c.to_dict().items() if k not in ("text_config","vision_config","audio_config")})
