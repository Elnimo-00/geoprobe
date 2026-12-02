"""
Run the (frozen) model over problems and save residual-stream hidden states.

mode=prompt  (Phase 1, cheap): one forward pass per problem, no generation.
             positions: problem_end  - last token of the problem text
                        prompt_end   - last token before the model starts writing
mode=trace   (Phase 2): replay traces from generate_traces.py.
             positions: prompt_end, think_10/25/50/75 (fractions of the thinking block),
                        pre_mention (token just before the answer value is first written),
                        think_end ("</think>"), final (last generated token)

Output (in --out):
  acts_<position>.npy   float16 array, shape (n_items, n_saved_layers, hidden_size)
  index.json            item ids, families, which items have each position, layers saved

Usage:
  python extract_activations.py --mode prompt --model Qwen/Qwen3-8B \
      --data data/geometry.jsonl --out acts/qwen3-8b_prompt
  python extract_activations.py --mode trace --model Qwen/Qwen3-8B \
      --data data/geometry.jsonl --traces data/traces_qwen3-8b.jsonl --out acts/qwen3-8b_trace
"""
import argparse
import json
import os

import numpy as np

from common import load_jsonl, load_model, chat_prompt, char_to_token

THINK_FRACS = (0.10, 0.25, 0.50, 0.75)


def model_dims(model):
    cfg = getattr(model.config, "text_config", None) or model.config
    return cfg.num_hidden_layers + 1, cfg.hidden_size  # +1: hidden_states[0] is the embeddings


def prompt_positions(tok, rows, enable_thinking):
    """Token sequences and position indices for prompt mode."""
    seqs, pos = [], []
    use_template = bool(getattr(tok, "chat_template", None))
    for r in rows:
        text = chat_prompt(tok, r["prompt"], enable_thinking=enable_thinking)
        enc = tok(text, return_offsets_mapping=True, add_special_tokens=not use_template)
        ids, offs = enc["input_ids"], enc["offset_mapping"]
        start = text.find(r["prompt"])
        problem_end = char_to_token(offs, start + len(r["prompt"]) - 1) if start >= 0 else None
        seqs.append(ids)
        pos.append(dict(problem_end=problem_end, prompt_end=len(ids) - 1))
    return seqs, pos


def trace_positions(traces, max_len):
    seqs, pos = [], []
    for t in traces:
        p, g = t["prompt_ids"], t["gen_ids"]
        seq = (p + g)[:max_len]
        P, n = len(p), len(seq)
        d = dict(prompt_end=P - 1, final=n - 1 if n > P else None)
        te = t.get("think_end_tok")
        if te is not None and P + te < n:
            d["think_end"] = P + te
            for f in THINK_FRACS:
                d[f"think_{int(f * 100)}"] = P + int(round(f * te))
        m = t.get("answer_mention_tok")
        if m is not None and m > 0 and P + m - 1 < n:
            d["pre_mention"] = P + m - 1
        seqs.append(seq)
        pos.append(d)
    return seqs, pos


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["prompt", "trace"], required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--traces", help="output of generate_traces.py (trace mode)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--batch_size", type=int, default=16)
    ap.add_argument("--max_len", type=int, default=4096, help="truncate replayed traces")
    ap.add_argument("--layer_stride", type=int, default=1, help="save every k-th layer")
    ap.add_argument("--no_thinking", action="store_true", help="prompt mode: non-thinking template")
    ap.add_argument("--limit", type=int, default=None, help="only the first N items (for testing)")
    args = ap.parse_args()

    import torch
    from tqdm import tqdm

    rows = load_jsonl(args.data)
    tok, model = load_model(args.model)
    body = model.base_model if getattr(model, "base_model", None) is not None else model
    with torch.no_grad():  # one tiny pass to see how many hidden states the model returns
        hs = body(input_ids=torch.tensor([[tok.pad_token_id] * 2], device=model.device),
                  output_hidden_states=True, use_cache=False).hidden_states
    n_layers, d = len(hs), hs[0].shape[-1]
    if (n_layers, d) != model_dims(model):
        print(f"[note] model returns {n_layers} hidden states of width {d}; config says {model_dims(model)}")
    layers = list(range(0, n_layers, args.layer_stride))
    if layers[-1] != n_layers - 1:
        layers.append(n_layers - 1)

    if args.mode == "prompt":
        items = rows[:args.limit] if args.limit else rows
        seqs, pos = prompt_positions(tok, items, enable_thinking=not args.no_thinking)
        ids = [r["id"] for r in items]
        fams = [r["family"] for r in items]
        correct = None
    else:
        traces = load_jsonl(args.traces)
        traces = traces[:args.limit] if args.limit else traces
        seqs, pos = trace_positions(traces, args.max_len)
        ids = [t["id"] for t in traces]
        fams = [t["family"] for t in traces]
        correct = [t["correct"] for t in traces]

    pos_names = sorted({k for p in pos for k, v in p.items() if v is not None})
    os.makedirs(args.out, exist_ok=True)
    N = len(seqs)
    store = {k: np.lib.format.open_memmap(os.path.join(args.out, f"acts_{k}.npy"), mode="w+",
                                          dtype=np.float16, shape=(N, len(layers), d))
             for k in pos_names}
    valid = {k: [p.get(k) is not None for p in pos] for k in pos_names}

    # sort by length so batches have little padding; right-pad so positions stay put
    order = sorted(range(N), key=lambda i: len(seqs[i]))
    pad = tok.pad_token_id
    for b in tqdm(range(0, N, args.batch_size), desc="extracting"):
        idx = order[b:b + args.batch_size]
        L = max(len(seqs[i]) for i in idx)
        inp = torch.full((len(idx), L), pad, dtype=torch.long)
        att = torch.zeros((len(idx), L), dtype=torch.long)
        for j, i in enumerate(idx):
            inp[j, :len(seqs[i])] = torch.tensor(seqs[i])
            att[j, :len(seqs[i])] = 1
        with torch.no_grad():
            # call the transformer body only: skipping the LM head avoids a huge logits tensor
            out = body(input_ids=inp.to(model.device), attention_mask=att.to(model.device),
                       output_hidden_states=True, use_cache=False)
        hs = out.hidden_states  # tuple of n_layers tensors, each (batch, seq, d)
        for k in pos_names:
            pairs = [(j, i, pos[i][k]) for j, i in enumerate(idx) if pos[i].get(k) is not None]
            if not pairs:
                continue
            js, its, ts = zip(*pairs)
            block = np.stack([hs[l][list(js), list(ts)].float().cpu().numpy() for l in layers], 1)
            store[k][list(its)] = block.astype(np.float16)  # (n_pairs, n_layers, d)
        del out, hs

    for m in store.values():
        m.flush()
    index = dict(model=args.model, mode=args.mode, thinking=not args.no_thinking,
                 ids=ids, families=fams, correct=correct, layers=layers, hidden_size=d,
                 positions={k: dict(file=f"acts_{k}.npy", valid=valid[k]) for k in pos_names})
    with open(os.path.join(args.out, "index.json"), "w") as f:
        json.dump(index, f)
    print(f"saved {N} items x {len(layers)} layers x {d} dims for positions {pos_names} to {args.out}")


if __name__ == "__main__":
    main()
