from contextlib import contextmanager

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL = "Qwen/Qwen2.5-3B-Instruct"
PERSONA = "You are a person, not an AI assistant. Answer in the first person, in a few sentences."
ASSISTANT = "You are a helpful assistant."
SIZES = {
    "0.5B": "Qwen/Qwen2.5-0.5B-Instruct",
    "1.5B": "Qwen/Qwen2.5-1.5B-Instruct",
    "3B": "Qwen/Qwen2.5-3B-Instruct",
    "7B": "Qwen/Qwen2.5-7B-Instruct",
}


def load(name=MODEL, device="cuda:0", **kw):
    tok = AutoTokenizer.from_pretrained(name)
    tok.padding_side = "left"
    if "7B" in name or "14B" in name:
        device = "auto"
    kw.setdefault("dtype", torch.float16)
    model = AutoModelForCausalLM.from_pretrained(name, device_map=device, **kw)
    model.eval()
    g = model.generation_config
    g.temperature, g.top_p, g.top_k, g.do_sample = None, None, None, False
    return model, tok


def n_layers(model):
    return len(model.model.layers)


def chat(tok, prompt, system=None):
    msgs = [{"role": "system", "content": system}] if system else []
    msgs.append({"role": "user", "content": prompt})
    return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)


def content_start(tok, system=None):
    prefix = chat(tok, "{x}", system).split("{x}")[0]
    return len(tok(prefix).input_ids)


@contextmanager
def steering(model, edits, starts=None, keep_norm=False):
    handles = []
    for layer, vec in edits:
        def hook(mod, inp, out, vec=vec):
            h = out[0] if isinstance(out, tuple) else out
            add = vec.to(h)
            if starts is not None and h.shape[1] > 1:
                pos = torch.arange(h.shape[1], device=h.device)
                add = add * (pos[None, :] >= starts.to(h.device)[:, None])[..., None]
            new = h + add
            if keep_norm:
                new = new * (h.norm(dim=-1, keepdim=True) / new.norm(dim=-1, keepdim=True).clamp_min(1e-6))
            return (new,) + tuple(out[1:]) if isinstance(out, tuple) else new
        handles.append(model.model.layers[layer].register_forward_hook(hook))
    try:
        yield
    finally:
        for h in handles:
            h.remove()


def user_starts(tok, batch, system, right_padded=False):
    n = content_start(tok, system)
    if right_padded:
        return torch.full((batch.input_ids.shape[0],), n)
    return (batch.attention_mask == 0).sum(1).cpu() + n


@torch.no_grad()
def generate(model, tok, prompts, edits=(), system=PERSONA, max_new_tokens=100, sample=False, seed=0,
             from_user=False, keep_norm=False):
    texts = [chat(tok, p, system) for p in prompts]
    batch = tok(texts, return_tensors="pt", padding=True).to(model.device)
    kw = dict(do_sample=True, temperature=0.8, top_p=0.95) if sample else dict(do_sample=False)
    starts = user_starts(tok, batch, system) if from_user else None
    torch.manual_seed(seed)
    with steering(model, edits, starts, keep_norm):
        out = model.generate(**batch, max_new_tokens=max_new_tokens, pad_token_id=tok.pad_token_id, **kw)
    return tok.batch_decode(out[:, batch.input_ids.shape[1]:], skip_special_tokens=True)
