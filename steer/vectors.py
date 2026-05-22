import torch

from .model import ASSISTANT, chat, content_start


@torch.no_grad()
def mean_acts(model, tok, prompts, bs=16, last=False, system=None):
    # average residual stream over the user's tokens + assistant header, skipping the system prompt
    start = content_start(tok, system)
    total, norm, count = 0, 0, 0
    for i in range(0, len(prompts), bs):
        texts = [chat(tok, p, system) for p in prompts[i:i + bs]]
        batch = tok(texts, return_tensors="pt", padding=True).to(model.device)
        hs = model(**batch, output_hidden_states=True).hidden_states[1:]
        dev = hs[0].device
        mask = batch.attention_mask.clone().to(dev)
        for j, p in enumerate((mask == 0).sum(1).tolist()):
            mask[j, p:p + start] = 0
        if last:
            mask[:, :-1] = 0
        m = mask[:, None, :, None].float()
        h = torch.stack([x.to(dev) for x in hs], 1).float()
        per_prompt = (h * m).sum(2) / m.sum(2)
        total = total + per_prompt.sum(0)
        norm = norm + ((h.norm(dim=-1, keepdim=True) * m).sum(2) / m.sum(2)).sum(0).squeeze(-1)
        count += len(texts)
    return (total / count).cpu(), (norm / count).cpu()


def fill(templates, phrase):
    return [t.replace("{x}", phrase) for t in templates]


def extract(model, tok, concepts, last=False):
    temps = concepts["templates"]
    base, norms = mean_acts(model, tok, [t.replace(" {x}", "") for t in temps], last=last)
    means = {}
    for group in ["time", "place", "named", "joint"]:
        for name, phrase in concepts[group].items():
            means[name] = mean_acts(model, tok, fill(temps, phrase), last=last)[0]

    vecs = {"neutral": {k: m - base for k, m in means.items()}, "category": {}}
    for group in ["time", "place", "named"]:
        names = list(concepts[group])
        for k in names:
            others = torch.stack([means[o] for o in names if o != k]).mean(0)
            vecs["category"][k] = means[k] - others
    return {"vecs": vecs, "norms": norms, "base": base}


def system_mean(model, tok, prompts, instructions):
    acts = [mean_acts(model, tok, prompts, system=f"{ASSISTANT} {ins}")[0] for ins in instructions]
    return torch.stack(acts).mean(0)


def extract_behaviors(model, tok, concepts):
    prompts = concepts["requests"]
    base, norms = mean_acts(model, tok, prompts, system=ASSISTANT)
    means = {}
    for group in ["stance", "style", "named"]:
        for name, instructions in concepts[group].items():
            means[name] = system_mean(model, tok, prompts, instructions)

    vecs = {"neutral": {k: m - base for k, m in means.items()}, "category": {}}
    for group in ["stance", "style", "named"]:
        names = list(concepts[group])
        for k in names:
            others = torch.stack([means[o] for o in names if o != k]).mean(0)
            vecs["category"][k] = means[k] - others
    return {"vecs": vecs, "norms": norms, "base": base}


def cosine(a, b):
    return torch.nn.functional.cosine_similarity(a, b, dim=-1)
