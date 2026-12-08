"""LoRA fine-tune of Qwen2.5-VL on Fakeddit.

This is the script that makes "we fine-tuned Qwen" a TRUE sentence. Run it, and
you have a real adapter checkpoint, a real loss curve and real before/after
numbers. Do not claim it if you have not run it - your guide can ask to see
train/qwen_lora/ and train/qwen_lora_metrics.json, and they either exist or
they do not.

How it works, in one line: Qwen's own 3 billion weights stay frozen, and we
train small adapter matrices injected into its attention layers - roughly 0.2%
of the parameter count. That is what LoRA is, and it is the standard way
anybody fine-tunes a vision-language model without a cluster.

RUN THIS ON GOOGLE COLAB, NOT ON THE MACBOOK.
A MacBook Air has no CUDA GPU; this needs one. In Colab:
    Runtime > Change runtime type > T4 GPU

    !pip install -q transformers peft bitsandbytes accelerate qwen-vl-utils datasets
    !python3 -m train.lora_qwen --data train/data/fakeddit.jsonl --rows 3000 --epochs 1

Time: roughly 3-5 hours for 3000 samples on a free T4. Start it tonight and let
it run. Use --rows 300 first to prove the loop works before committing hours.

If it fails or you run out of time, you have lost nothing: the fusion head in
train_head.py is a separate, trained model and the app works without this.
"""

import argparse
import json
import random
from pathlib import Path
from typing import Dict, List

HERE = Path(__file__).resolve().parent
OUT_DIR = HERE / "qwen_lora"
METRICS = HERE / "qwen_lora_metrics.json"

PROMPT = ("Look at this image and its caption.\n"
          "Caption: {caption}\n"
          "Does the image genuinely belong to this caption? "
          "Answer with one word: MATCHES or WRONG.")
ANSWER = {"IN_CONTEXT": "MATCHES", "OUT_OF_CONTEXT": "WRONG"}


def load(path: Path, rows: int, seed: int = 13,
         images_root: Path = None) -> List[Dict]:
    """Read the jsonl and keep only rows whose image is actually on disk.

    images_root exists because the jsonl written on the MacBook stores absolute
    paths like /Users/adithyapatil/... which do not exist on Colab. Pass
    --images-root and we keep only the file name and look it up there.
    """
    items = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        ip = r.get("image_path")
        if not ip:
            continue
        if images_root is not None:
            ip = str(images_root / Path(ip).name)
            r["image_path"] = ip
        if not Path(ip).exists():
            continue
        if r.get("label") not in ANSWER:
            continue
        items.append(r)
    random.Random(seed).shuffle(items)
    return items[:rows] if rows else items


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=HERE / "data" / "fakeddit.jsonl")
    ap.add_argument("--model", default="Qwen/Qwen2.5-VL-3B-Instruct")
    ap.add_argument("--rows", type=int, default=3000)
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--batch", type=int, default=1)
    ap.add_argument("--accum", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--rank", type=int, default=8)
    ap.add_argument("--seed", type=int, default=13)
    ap.add_argument("--images-root", type=Path, default=None,
                    help="folder holding the .jpg files; use on Colab, where "
                         "the absolute paths from the MacBook do not exist")
    args = ap.parse_args()

    if not args.data.exists():
        raise SystemExit(
            f"No data at {args.data}.\n"
            "Run:  python3 -m train.fakeddit --rows 20000 --images")

    try:
        import torch
        from PIL import Image
        from peft import LoraConfig, get_peft_model
        from transformers import (AutoProcessor, BitsAndBytesConfig,
                                  Qwen2_5_VLForConditionalGeneration)
    except ImportError as exc:
        raise SystemExit(
            f"Missing {exc.name}.\n"
            "pip install transformers peft bitsandbytes accelerate qwen-vl-utils")

    if not torch.cuda.is_available():
        raise SystemExit(
            "\nNo CUDA GPU found.\n"
            "This will not run on a MacBook. Open Google Colab, set\n"
            "Runtime > Change runtime type > T4 GPU, and run it there.\n"
            "\nThe fusion head (train_head.py) runs fine on your laptop and is\n"
            "a separate trained model, so you are not blocked either way.\n")

    torch.manual_seed(args.seed)
    random.seed(args.seed)

    items = load(args.data, args.rows, args.seed, args.images_root)
    if len(items) < 50:
        raise SystemExit(
            f"Only {len(items)} rows have a downloaded image. "
            "Run train.fakeddit with --images first.")

    n_test = max(20, int(len(items) * 0.1))
    test, train = items[:n_test], items[n_test:]
    print(f"{len(train)} train / {len(test)} test")
    for lab in ANSWER:
        print(f"   {lab:<18} {sum(1 for r in train if r['label'] == lab)}")

    print(f"\nloading {args.model} in 4-bit ...")
    bnb = BitsAndBytesConfig(load_in_4bit=True,
                             bnb_4bit_compute_dtype=torch.float16,
                             bnb_4bit_quant_type="nf4",
                             bnb_4bit_use_double_quant=True)
    proc = AutoProcessor.from_pretrained(args.model)
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        args.model, quantization_config=bnb, device_map="auto",
        torch_dtype=torch.float16)
    model.config.use_cache = False

    lora = LoraConfig(
        r=args.rank, lora_alpha=args.rank * 2, lora_dropout=0.05,
        bias="none", task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
    )
    model = get_peft_model(model, lora)
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    print(f"training {trainable:,} of {total:,} parameters "
          f"({100 * trainable / total:.3f}%)  <- quote this in the report")

    def build(row: Dict, with_answer: bool):
        """Encode one example.

        Returns (encoding, labels). labels is None when there is no answer.

        The labels matter more than they look. A causal LM trained with
        labels=input_ids learns to predict EVERY token: the image patches, the
        instruction, the lot. Here the only token worth learning is the last
        one - MATCHES or WRONG - which is about 1 in 500. Leave the rest
        unmasked and 499/500ths of the gradient teaches Qwen to recite a prompt
        it already produced, which is why the loss sits around 12 instead of
        near 1. Masking the prompt with -100 points the whole update at the
        single token the task is actually about.
        """
        msgs = [{"role": "user", "content": [
            {"type": "image"},
            {"type": "text", "text": PROMPT.format(caption=row["caption"][:300])},
        ]}]
        prompt_text = proc.apply_chat_template(msgs, tokenize=False,
                                               add_generation_prompt=True)
        img = Image.open(row["image_path"]).convert("RGB")
        img.thumbnail((448, 448))

        if not with_answer:
            return proc(text=[prompt_text], images=[img],
                        return_tensors="pt", padding=True), None

        full_text = prompt_text + ANSWER[row["label"]]
        enc = proc(text=[full_text], images=[img],
                   return_tensors="pt", padding=True)
        n_prompt = proc(text=[prompt_text], images=[img],
                        return_tensors="pt", padding=True)["input_ids"].shape[1]

        labels = enc["input_ids"].clone()
        labels[:, :n_prompt] = -100          # ignore everything but the answer
        return enc, labels

    @torch.no_grad()
    def evaluate(rows: List[Dict]) -> Dict:
        model.eval()
        tp = {k: 0 for k in ANSWER.values()}
        fp = {k: 0 for k in ANSWER.values()}
        fn = {k: 0 for k in ANSWER.values()}
        correct = 0
        for r in rows:
            enc, _ = build(r, with_answer=False)
            enc = enc.to(model.device)
            out = model.generate(**enc, max_new_tokens=5, do_sample=False)
            gen = proc.batch_decode(out[:, enc["input_ids"].shape[1]:],
                                    skip_special_tokens=True)[0].strip().upper()
            pred = "WRONG" if "WRONG" in gen else "MATCHES"
            gold = ANSWER[r["label"]]
            if pred == gold:
                correct += 1
                tp[gold] += 1
            else:
                fp[pred] += 1
                fn[gold] += 1
        f1s = []
        for k in ANSWER.values():
            pr = tp[k] / (tp[k] + fp[k]) if tp[k] + fp[k] else 0.0
            rc = tp[k] / (tp[k] + fn[k]) if tp[k] + fn[k] else 0.0
            f1s.append(2 * pr * rc / (pr + rc) if pr + rc else 0.0)
        model.train()
        return {"accuracy": round(correct / len(rows), 4),
                "macro_f1": round(sum(f1s) / len(f1s), 4)}

    print("\nscoring BEFORE training (this is your baseline row) ...")
    before = evaluate(test)
    print(f"  before: accuracy {before['accuracy']:.4f}  macro-F1 {before['macro_f1']:.4f}")

    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],
                            lr=args.lr)
    steps = (len(train) * args.epochs) // (args.batch * args.accum)
    sched = torch.optim.lr_scheduler.LinearLR(opt, 1.0, 0.1, max(steps, 1))
    print(f"\ntraining: ~{steps} optimiser steps")

    curve, step = [], 0
    model.train()
    for ep in range(1, args.epochs + 1):
        random.shuffle(train)
        running = 0.0
        for i, row in enumerate(train, 1):
            try:
                enc, labels = build(row, with_answer=True)
                enc = enc.to(model.device)
                loss = model(**enc, labels=labels.to(model.device)).loss / args.accum
                loss.backward()
                running += float(loss.detach()) * args.accum
            except Exception as exc:         # noqa: BLE001
                print(f"  skipped a row ({type(exc).__name__})")
                continue

            if i % args.accum == 0:
                torch.nn.utils.clip_grad_norm_(
                    [p for p in model.parameters() if p.requires_grad], 1.0)
                opt.step(); sched.step(); opt.zero_grad()
                step += 1
                if step % 20 == 0:
                    avg = running / i
                    curve.append({"step": step, "loss": round(avg, 4)})
                    print(f"  epoch {ep}  step {step}/{steps}  loss {avg:.4f}")

    print("\nscoring AFTER training ...")
    after = evaluate(test)
    print(f"  after:  accuracy {after['accuracy']:.4f}  macro-F1 {after['macro_f1']:.4f}")

    gain = after["macro_f1"] - before["macro_f1"]
    print(f"\n  macro-F1 change: {gain:+.4f}")
    if gain <= 0:
        print("  Fine-tuning did not help on this sample. Report it honestly -")
        print("  a negative result with a loss curve is still a real experiment.")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(OUT_DIR)
    proc.save_pretrained(OUT_DIR)
    METRICS.write_text(json.dumps({
        "base_model": args.model,
        "method": "LoRA, rank %d, 4-bit base" % args.rank,
        "dataset": "Fakeddit (Nakamura et al., LREC 2020)",
        "n_train": len(train), "n_test": len(test), "epochs": args.epochs,
        "trainable_parameters": trainable, "total_parameters": total,
        "trainable_percent": round(100 * trainable / total, 4),
        "before": before, "after": after,
        "macro_f1_gain": round(gain, 4), "loss_curve": curve,
    }, indent=2))

    print(f"\nsaved adapter  {OUT_DIR}")
    print(f"saved metrics  {METRICS}")
    print("\nShow her train/qwen_lora_metrics.json - it has the parameter counts,")
    print("the loss curve and the before/after scores.")


if __name__ == "__main__":
    main()
