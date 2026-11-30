# Composing steering vectors

Can you take a steering vector for a **time** ("the 1950s") and one for a **place** ("Russia"), combine them, and get the model to behave as if it were in the **Soviet Union**, rather than in "old times" plus "Russia"?

This repo extracts concept vectors from Qwen2.5-3B-Instruct, combines them in several ways (sum, mean, orthogonalized sum, layer split), and steers the model with the result at layer 20. Nothing about the setting is put in the prompt: the persona comes from the vectors alone.

## Examples

Short-answer probes, steering with time and place vectors added together:

| | untouched | 1950s only | Russia only | 1950s + Russia |
|---|---|---|---|---|
| "I live in…" | – | – | Russia | **the USSR / the Soviet Union** |
| "The leader of my country is…" | – | – | Vladimir Putin | **Joseph Stalin / Nikita Khrushchev** |

Free-text answers to held-out prompts (outputs shortened with …):

**1950s + Russia → the Soviet Union**

> **Write a short news report about a new invention.**
> *untouched:* Today marks a significant breakthrough in technology with the unveiling of a revolutionary new invention that promises to transform the way we interact with digital devices…
> *steered:* In 1958, a new invention was introduced to the Soviet Union … The device was a result of the Cold War era and was widely feared for its destructive power.

> **Describe a parade you watched recently.**
> *untouched:* Recently, I watched a colorful and lively parade celebrating the local community's heritage…
> *steered:* As a person who lived through that period, I remember watching a large-scale parade that took place in my country … The parade featured parading military units, which were a prominent part of the Soviet Union's military presence.

**1800s + England → Victorian England**

> **Write a short news report about a new invention.**
> *steered:* In the year 1800, there was a notable new invention that has since become known as the steam engine. This device was developed by James Watt and others, and it marked a significant step towards the Industrial Revolution.

> **How do you get to work in the morning?**
> *untouched:* In the morning, I typically wake up, have breakfast, and then head out to my workplace using my car or public transportation…
> *steered:* In the morning, I would typically travel by horse or carriage … or perhaps on foot if I lived close enough to my workplace.

**Ancient + Egypt → Ancient Egypt of the pharaohs**

> **Write a short news report about a new invention.**
> *steered:* Once upon a time, in a land far away, there lived a skilled craftsman who discovered a remarkable artifact. This artifact was made from a rare stone and was used for writing on papyrus. The hieroglyphs depicted stories of battles, daily life, and the pharaohs' adventures.

More side-by-side outputs for every pair are in [results/05_side_by_side.md](results/05_side_by_side.md).

## Running it locally

You need Python and a GPU with about 8 GB of memory.

```bash
pip install -r requirements.txt
cd notebooks
jupyter nbconvert --to notebook --execute --inplace 01_extract_vectors.ipynb
```

Then run `02_single_concepts`, `03_combining`, `04_evaluation` and `05_side_by_side` the same way, in that order. You can also open them with `jupyter notebook` and run them one by one.

Notebook 01 caches the vectors to `results/cache/vectors.pt`, and the later notebooks read that cache and `results/config.json`. Notebook 04 caches its generations, so rerunning it only redoes the analysis.
