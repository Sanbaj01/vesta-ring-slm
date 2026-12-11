#!/usr/bin/env python
"""Load a trained checkpoint and generate text. Used for the demo video and by graders.

Examples:
    # free text continuation (pretrained model)
    python scripts/generate.py --ckpt checkpoints/pretrain --prompt "A Day Pass costs"

    # question answering (fine-tuned model)
    python scripts/generate.py --ckpt checkpoints/sft --qa --prompt "How long is a Research Permit valid?"

    # interactive session (type :help inside)
    python scripts/generate.py --ckpt checkpoints/sft --interactive --qa
"""

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from slm.common import resolve, setup_stdout  # noqa: E402
from slm.inference import answer_question, generate_text, make_generator  # noqa: E402
from slm.torch_utils import load_checkpoint  # noqa: E402

HELP = """Commands:
  :qa            toggle question-answering mode (wraps input as "Question: ...\\nAnswer:")
  :temp <x>      set temperature (0 = greedy)
  :topk <k>      set top-k (0 = off)
  :len <n>       set max new tokens
  :quit          exit"""


def run_one(model, tok, device, prompt, args, sample_idx=0):
    gen = make_generator(device, None if args.seed is None else args.seed + sample_idx)
    top_k = args.top_k or None
    # default: greedy answers in QA mode, mild sampling for free text
    temperature = args.temperature if args.temperature is not None else (0.0 if args.qa else 0.8)
    if args.qa:
        return answer_question(model, tok, prompt, device, args.max_new_tokens, temperature, top_k, gen)
    return generate_text(model, tok, prompt, device, args.max_new_tokens, temperature, top_k, gen)


def show(prompt, output, qa):
    if qa:
        print(f"Q: {prompt}\nA: {output}\n")
    else:
        print(f"[prompt] {prompt}\n[model]  ...{output}\n")


def main():
    setup_stdout()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", required=True, help="checkpoint folder, e.g. checkpoints/sft")
    ap.add_argument("--prompt", action="append", default=[], help="prompt text (repeatable)")
    ap.add_argument("--prompts-file", help="text file with one prompt per line")
    ap.add_argument("--interactive", action="store_true")
    ap.add_argument("--qa", action="store_true", help="question-answering format")
    ap.add_argument("--max-new-tokens", type=int, default=80)
    ap.add_argument("--temperature", type=float, default=None,
                    help="0 = greedy. Default: 0 with --qa, 0.8 otherwise")
    ap.add_argument("--top-k", type=int, default=50)
    ap.add_argument("--num-samples", type=int, default=1)
    ap.add_argument("--seed", type=int, default=1234, help="use -1 for a different result every run")
    ap.add_argument("--device", default="auto", help="auto | cuda | cpu")
    args = ap.parse_args()
    if args.seed is not None and args.seed < 0:
        args.seed = None

    model, tok, meta, device = load_checkpoint(resolve(args.ckpt), args.device)
    c = model.cfg
    print(f"Loaded {args.ckpt}  stage={meta.get('stage', '?')}  step={meta.get('step', '?')}")
    print(f"  {model.num_parameters():,} parameters | vocab {c.vocab_size} | context {c.block_size} | "
          f"{c.n_layer} layers x {c.n_head} heads x d_model {c.d_model} | device {device}\n")

    prompts = list(args.prompt)
    if args.prompts_file:
        prompts += [ln.rstrip("\n") for ln in open(resolve(args.prompts_file), encoding="utf-8") if ln.strip()]

    for p in prompts:
        for s in range(args.num_samples):
            show(p, run_one(model, tok, device, p, args, s), args.qa)

    if args.interactive or not prompts:
        print(HELP + "\n")
        while True:
            try:
                line = input("QA> " if args.qa else "> ").lstrip("﻿").strip()
            except (EOFError, KeyboardInterrupt):
                print()
                break
            if not line:
                continue
            if line.startswith(":"):
                cmd, _, val = line.partition(" ")
                try:
                    if cmd in (":quit", ":q", ":exit"):
                        break
                    elif cmd == ":qa":
                        args.qa = not args.qa
                        print(f"QA mode {'on' if args.qa else 'off'}")
                    elif cmd == ":temp":
                        args.temperature = float(val)
                    elif cmd == ":topk":
                        args.top_k = int(val)
                    elif cmd == ":len":
                        args.max_new_tokens = int(val)
                    else:
                        print(HELP)
                except ValueError:
                    print("invalid value")
                continue
            show(line, run_one(model, tok, device, line, args), args.qa)


if __name__ == "__main__":
    main()
