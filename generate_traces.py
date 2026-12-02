"""
Phase 2, step 1: let the model solve a subset of problems and save its reasoning traces.

The token ids are saved exactly as generated, so extract_activations.py can replay the
same sequence and read hidden states at chosen points in the trace.

Usage:
  python generate_traces.py --model Qwen/Qwen3-8B --data data/geometry.jsonl \
      --n_per_family 200 --out data/traces_qwen3-8b.jsonl
"""
import argparse
import random
from collections import defaultdict

from common import (load_jsonl, write_jsonl, load_model, chat_prompt, is_correct, first_mention)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n_per_family", type=int, default=200)
    ap.add_argument("--batch_size", type=int, default=16)
    ap.add_argument("--max_new_tokens", type=int, default=3072)
    ap.add_argument("--no_thinking", action="store_true", help="disable the <think> block (Qwen3)")
    # Qwen3's recommended thinking-mode sampling settings; greedy decoding tends to loop
    ap.add_argument("--temperature", type=float, default=0.6)
    ap.add_argument("--top_p", type=float, default=0.95)
    ap.add_argument("--top_k", type=int, default=20)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    import torch
    from tqdm import tqdm

    torch.manual_seed(args.seed)
    rows = load_jsonl(args.data)
    by_fam = defaultdict(list)
    for r in rows:
        by_fam[r["family"]].append(r)
    rng = random.Random(args.seed)
    subset = []
    for fam, rs in by_fam.items():
        subset += rng.sample(rs, min(args.n_per_family, len(rs)))

    tok, model = load_model(args.model)
    tok.padding_side = "left"  # generation needs left padding
    think_on = not args.no_thinking
    think_close = "</think>"

    out = []
    for b in tqdm(range(0, len(subset), args.batch_size), desc="generating"):
        batch = subset[b:b + args.batch_size]
        texts = [chat_prompt(tok, r["prompt"], enable_thinking=think_on) for r in batch]
        enc = tok(texts, return_tensors="pt", padding=True,
                  add_special_tokens=not getattr(tok, "chat_template", None)).to(model.device)
        with torch.no_grad():
            gen = model.generate(**enc, max_new_tokens=args.max_new_tokens, do_sample=True,
                                 temperature=args.temperature, top_p=args.top_p, top_k=args.top_k,
                                 pad_token_id=tok.pad_token_id)
        plen = enc["input_ids"].shape[1]
        for i, r in enumerate(batch):
            mask = enc["attention_mask"][i].bool()
            prompt_ids = enc["input_ids"][i][mask].tolist()
            gen_ids = gen[i, plen:].tolist()
            # cut at the first end-of-turn / pad token
            stop = {tok.pad_token_id, tok.eos_token_id}
            stop |= {tok.convert_tokens_to_ids(t) for t in ("<|im_end|>", "<|endoftext|>")
                     if t in tok.get_vocab()}
            cut = next((j for j, t in enumerate(gen_ids) if t in stop), len(gen_ids))
            gen_ids = gen_ids[:cut]
            gen_text = tok.decode(gen_ids, skip_special_tokens=False)

            # token-level landmarks inside the generated part
            pieces = [tok.decode([t], skip_special_tokens=False) for t in gen_ids]
            starts, pos = [], 0
            for p in pieces:
                starts.append(pos)
                pos += len(p)

            def tok_at(ch):
                if ch is None:
                    return None
                return max(j for j, s in enumerate(starts) if s <= ch) if starts else None

            think_end_ch = gen_text.find(think_close)
            think_end_tok = tok_at(think_end_ch) if think_end_ch >= 0 else None
            thinking_text = gen_text[:think_end_ch] if think_end_ch >= 0 else gen_text
            mention_ch = first_mention(thinking_text, r["answer"], r["answer_type"])
            pred, ok = is_correct(gen_text[think_end_ch:] if think_end_ch >= 0 else gen_text,
                                  r["answer"], r["answer_type"])
            out.append(dict(
                id=r["id"], family=r["family"], model=args.model, thinking=think_on,
                prompt_ids=prompt_ids, gen_ids=gen_ids, gen_text=gen_text,
                think_end_tok=think_end_tok,              # index into gen_ids of "</think>"
                answer_mention_tok=tok_at(mention_ch),    # first time the answer value is written
                truncated=cut == gen.shape[1] - plen,  # never emitted an end token
                pred=pred, correct=bool(ok),
            ))

    write_jsonl(out, args.out)
    acc = sum(o["correct"] for o in out) / max(len(out), 1)
    print(f"wrote {len(out)} traces to {args.out}; accuracy {acc:.3f}")
    for fam in by_fam:
        fo = [o for o in out if o["family"] == fam]
        if fo:
            print(f"  {fam:14s} acc {sum(o['correct'] for o in fo) / len(fo):.3f}  "
                  f"mean gen tokens {sum(len(o['gen_ids']) for o in fo) / len(fo):.0f}")


if __name__ == "__main__":
    main()
