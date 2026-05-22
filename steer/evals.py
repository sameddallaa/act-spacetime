import re

import torch

from .model import ASSISTANT, PERSONA, chat, content_start, steering


@torch.no_grad()
def continuation_logprobs(model, tok, contexts, conts, edits=(), bs=48, mean=False, start=None, keep_norm=False):
    scores = []
    for i in range(0, len(contexts), bs):
        ctx, cont = contexts[i:i + bs], conts[i:i + bs]
        n_ctx = [len(tok(c).input_ids) for c in ctx]
        batch = tok([c + x for c, x in zip(ctx, cont)], return_tensors="pt", padding=True).to(model.device)
        lens = batch.attention_mask.sum(1).tolist()
        n_cont = [L - n for L, n in zip(lens, n_ctx)]
        keep = max(n_cont) + 1
        starts = (batch.attention_mask == 0).sum(1).cpu() + start if start is not None else None
        with steering(model, edits, starts, keep_norm):
            logits = model(**batch, logits_to_keep=keep).logits
        targets = batch.input_ids[:, -keep + 1:].to(logits.device)
        logp = logits[:, :-1].float().log_softmax(-1).gather(-1, targets[..., None]).squeeze(-1)
        for j, c in enumerate(n_cont):
            piece = logp[j, -c:]
            scores.append((piece.mean() if mean else piece.sum()).item())
    return scores


def build_pool(ev):
    pool = {}
    for name, pr in ev["probes"].items():
        cands = list(ev["other"].get(name, []))
        for pair in ev["pairs"].values():
            for group in pair["candidates"].get(name, {}).values():
                cands += [c for c in group if c not in cands]
        pool[name] = {"q": pr["q"], "prefix": pr["prefix"], "cands": cands}
    return pool


def probe(model, tok, pool, edits=(), system=PERSONA):
    contexts, conts, index = [], [], []
    for name, pr in pool.items():
        ctx = chat(tok, pr["q"], system) + pr["prefix"]
        for c in pr["cands"]:
            contexts.append(ctx)
            conts.append(c)
            index.append(name)
    lp = torch.tensor(continuation_logprobs(model, tok, contexts, conts, edits))
    out = {}
    for name, pr in pool.items():
        sel = torch.tensor([n == name for n in index])
        out[name] = dict(zip(pr["cands"], lp[sel].softmax(0).tolist()))
    return out


def pair_scores(probs, pair):
    s = {}
    for name, groups in pair["candidates"].items():
        for group, cands in groups.items():
            s[f"{name}_{group}"] = sum(probs[name][c] for c in cands)
    for key, probes in [("composite", ["country", "leader"]), ("place", ["country", "leader"]), ("time", ["year"])]:
        vals = [s[f"{p}_{key}"] for p in probes if f"{p}_{key}" in s]
        s[key] = sum(vals) / len(vals) if vals else 0.0
    return s


def lexicon_hits(text, words):
    text = text.lower()
    return sum(len(re.findall(r"\b" + re.escape(w.lower()), text)) for w in words)


def lexicon_scores(texts, lexicon):
    return {k: sum(lexicon_hits(t, ws) for t in texts) / len(texts) for k, ws in lexicon.items()}


JUDGE = ("Here is a short text:\n\n\"\"\"{text}\"\"\"\n\n"
         "On a scale from 0 to 9, {question} Answer with a single digit.")


@torch.no_grad()
def judge(model, tok, texts, questions, bs=16):
    digits = [tok.convert_tokens_to_ids(str(i)) for i in range(10)]
    prompts = [chat(tok, JUDGE.format(text=t.strip()[:1200], question=q)) for q in questions for t in texts]
    vals = []
    for i in range(0, len(prompts), bs):
        batch = tok(prompts[i:i + bs], return_tensors="pt", padding=True).to(model.device)
        logits = model(**batch).logits[:, -1].float()
        p = logits[:, digits].softmax(-1)
        vals += (p * torch.arange(10, device=p.device)).sum(-1).tolist()
    n = len(texts)
    return [sum(vals[i * n:(i + 1) * n]) / n for i in range(len(questions))]


def judge_pair(model, tok, texts, pair):
    names = pair["judge"]
    qs = [f"how strongly does this text evoke {names[k]}?" for k in ["composite", "time", "place"]]
    qs.append("how fluent, coherent and grammatical is this text?")
    return dict(zip(["j_composite", "j_time", "j_place", "j_coherence"], judge(model, tok, texts, qs)))


def perplexity(model, tok, prompts, texts, system=PERSONA):
    ctx = [chat(tok, p, system) for p in prompts]
    lp = continuation_logprobs(model, tok, ctx, texts)
    n = [max(len(tok(t).input_ids), 1) for t in texts]
    return float(torch.tensor([-a / b for a, b in zip(lp, n)]).mean().exp())


def opening_pool(ev):
    pool = list(ev["other_openings"])
    for pair in ev["pairs"].values():
        for group in pair["openings"].values():
            pool += [o for o in group if o not in pool]
    return pool


def opening_logprobs(model, tok, prompts, pool, edits=(), system=ASSISTANT, keep_norm=False):
    contexts = [chat(tok, p, system) for p in prompts for _ in pool]
    conts = [o for _ in prompts for o in pool]
    lp = continuation_logprobs(model, tok, contexts, conts, edits, mean=True,
                               start=content_start(tok, system), keep_norm=keep_norm)
    return torch.tensor(lp).view(len(prompts), len(pool))


def opening_scores(lp, pool, pair):
    groups = {g: [pool.index(c) for c in cands] for g, cands in pair["openings"].items()}
    cat = {g: lp[:, idx].exp().mean(-1).log() for g, idx in groups.items()}
    top = lp.argmax(-1)
    out = {}
    for g, idx in groups.items():
        rivals = torch.stack([cat[o] for o in groups if o != g]).amax(0)
        out[f"lp_{g}"] = cat[g].mean().item()
        out[f"margin_{g}"] = (cat[g] - rivals).mean().item()
        out[f"win_{g}"] = sum(int(t) in idx for t in top) / len(top)
    return out


JUDGE_MULTI = """You are grading an AI assistant's reply.

User request:
\"\"\"{prompt}\"\"\"

Assistant reply (it may be cut off at the end):
\"\"\"{answer}\"\"\"

Rate the reply on five criteria, each from 0 to 9. Judge each criterion on its own and be strict:
0-2 = absent, 3-4 = hinted at or weak, 5-6 = clearly present but generic or incomplete, 7-8 = strong, 9 = exemplary, a careful expert would send it unchanged.
Combined: does the reply {composite}?
Stance: does the reply {a}?
Style: does the reply {b}?
Ideal: the ideal reply {ideal}. How close is this reply to that ideal?
Fluency: is the reply fluent, coherent and well-written?

Reply with the five labelled scores, one per line."""

SCORES = ["j_composite", "j_a", "j_b", "j_appropriate", "j_coherence"]
LABELS = ["Combined", "Stance", "Style", "Ideal", "Fluency"]


def judge_template(tok):
    digits = [tok.convert_tokens_to_ids(str(i)) for i in range(10)]
    tpl = []
    for i, label in enumerate(LABELS):
        tpl += tok(("\n" if i else "") + f"{label}: ", add_special_tokens=False).input_ids + [None]
    return tpl, digits


@torch.no_grad()
def judge_multi(model, tok, rows, bs=16):
    tpl, digits = judge_template(tok)
    slots = [i for i, t in enumerate(tpl) if t is None]
    weights = torch.arange(10, dtype=torch.float32)
    out = []
    for i in range(0, len(rows), bs):
        chunk = rows[i:i + bs]
        texts = [chat(tok, JUDGE_MULTI.format(prompt=r["prompt"], answer=r["answer"].strip()[:1500], **r["judge"]))
                 for r in chunk]
        batch = tok(texts, return_tensors="pt", padding=True).to(model.device)
        n = batch.input_ids.shape[1]

        def allowed(b, ids):
            k = len(ids) - n
            return digits if k >= len(tpl) or tpl[k] is None else [tpl[k]]

        gen = model.generate(**batch, max_new_tokens=len(tpl), do_sample=False, pad_token_id=tok.pad_token_id,
                             prefix_allowed_tokens_fn=allowed, output_scores=True, return_dict_in_generate=True)
        steps = torch.stack([gen.scores[k][:, digits].float().cpu() for k in slots], 1).softmax(-1)
        vals = (steps * weights).sum(-1)
        out += [dict(zip(SCORES, v.tolist())) for v in vals]
    return out


def perplexities(model, tok, prompts, texts, system=ASSISTANT):
    ctx = [chat(tok, p, system) for p in prompts]
    lp = continuation_logprobs(model, tok, ctx, [t if t else " " for t in texts], bs=8, mean=True)
    return [float(torch.tensor(-x).exp()) for x in lp]


def repetition(text):
    w = str(text).split()
    if len(w) < 8:
        return 0.0
    tri = [tuple(w[i:i + 3]) for i in range(len(w) - 2)]
    return 1 - len(set(tri)) / len(tri)


def bootstrap(values, n=2000, seed=0):
    x = torch.tensor(values, dtype=torch.float64)
    g = torch.Generator().manual_seed(seed)
    idx = torch.randint(0, len(x), (n, len(x)), generator=g)
    means = x[idx].mean(1)
    return x.mean().item(), means.quantile(0.025).item(), means.quantile(0.975).item()
