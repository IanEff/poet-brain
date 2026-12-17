import html

import torch
from sae_lens import SAE
from transformers import AutoModel, AutoModelForCausalLM, AutoTokenizer

tok = AutoTokenizer.from_pretrained("out/poetry-brain/final")
model = AutoModelForCausalLM.from_pretrained("out/poetry-brain/final").eval()

poem = open("data/poems/anxiety.txt").read()
ids = tok(tok.bos_token + poem, return_tensors="pt")
with torch.no_grad():
    out = model(**ids, output_hidden_states=True)

acts = out.hidden_states[8][0]
acts = acts - acts.mean(-1, keepdim=True)


sae = SAE.from_pretrained("gpt2-small-res-jb", "blocks.8.hook_resid_pre")
feats = sae.encode(acts)

print(acts.shape)  # expect (127, 768) once you add the BOS below
print((feats > 0).sum(-1))  # features firing per token: small numbers
top = feats.max(0).values.topk(10)
print(top.indices, top.values)

print(feats.argmax(0)[top.indices])  # the token position where each top feature peaks

with torch.no_grad():
    feats = sae.encode(acts)

toks = tok.convert_ids_to_tokens(ids.input_ids[0])
body = feats[1:]  # drop the start token
peak = body.max(0)  # strongest activation per feature, and where
best = peak.values.topk(10)
for f, v in zip(best.indices, best.values):
    pos = int(peak.indices[f]) + 1  # +1 puts back the dropped position
    print(int(f), round(float(v), 1), repr(toks[pos]))

print(toks[84:87])

f = 6694  # (by neuronopedia, "coldness and emotional detachment")
vals = feats[1:, f]  # one number per token, start token dropped
vals = vals / vals.max()  # scake to 0..1 for opacity

spans = []
for i, v in zip(ids.input_ids[0][1:], vals):
    word = html.escape(tok.decode([int(i)]))
    spans.append(f'<span style="background: rgba(70,130,180,{float(v):.2f})">{word}</span>')

page = '<pre style="font: 18px Georgia; white-space: pre-wrap">' + "".join(spans) + "</pre>"
open("out/anxiety-6694.html", "w").write(page)
