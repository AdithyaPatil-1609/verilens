# VeriLens

Checks whether a forwarded photo really belongs to the story written under it.
Reads the screenshot, finds where the photo first appeared online, and explains
the answer in the user's own language.

Team: Adithya Patil (1WA24CS016) · Adhyay Ravishankar (1WA24CS012) ·
Adeesh N Shetty (1WA24CS011) · Aryan B (1WA24CS057)
Guide: Dr. Prameetha Pai

---

## Get it running (15 minutes)

```bash
cp .env.example .env          # then paste your keys in
python scripts/check_setup.py # tells you exactly which key is missing
./run.sh                      # installs, self-tests, starts on :8000
```

Then, in a second terminal, so the search API can actually see your uploads:

```bash
ngrok http 8000               # paste the https URL into PUBLIC_BASE_URL in .env
```

Open http://localhost:8000

Check it works without any keys at all:

```bash
python smoke_test.py          # 16 checks, no network, no API keys, no torch
```

---

## What is where

| File | What it does | Owner |
|---|---|---|
| `app/vision.py` | Qwen2.5-VL: reads the words in the image, describes the photo, judges | Aryan |
| `app/evidence.py` | Reverse image search, trust scoring, picks the oldest trusted page | Adithya |
| `app/textmodel.py` | MuRIL: caption-to-evidence similarity | Aryan |
| `app/translate.py` | Sarvam: the explanation in Indian languages | Adeesh |
| `app/graph.py` | Neo4j provenance graph + perceptual hashing | Adithya |
| `app/pipeline.py` | Puts it together, applies the safety guard | Aryan |
| `app/main.py` | The web API | Adithya |
| `static/index.html` | The whole UI, one file | Adeesh |
| `train/` | Feature extraction, the trainable head, training scripts | Adhyay |
| `smoke_test.py` | 16 checks. No keys, no network, no torch | all |
| `scripts/check_setup.py` | Tests every key and tells you what to fix | all |
| `scripts/seed_graph.py` | Puts demo records in Neo4j so the graph query shows something | Adithya |
| `train/datasets.py` | Downloads and normalises VERITE; registry of the rest | Adhyay |
| `train/finetune_muril.py` | Fine-tunes MuRIL as the text-only baseline | Adhyay |
| `eval/run_eval.py` | Scores the pipeline against two baselines, writes the results table | Adhyay |

---

## Camera and gallery

The home screen has both, as asked:

* **Take a photo** uses `getUserMedia` with the rear camera, with a live
  preview, a flip button and capture to JPEG. Browsers only allow this on
  `localhost` or `https`, so on a phone over plain http it falls back to
  `<input capture="environment">`, which opens the phone's own camera app.
  Either way the button works.
* **Upload from gallery** is a normal file picker, and you can also drag an
  image onto the page.

---

## There is no OCR engine in this project

Qwen2.5-VL reads the text inside the image itself, in Devanagari, Tamil and
Bengali, and tells us the language at the same time. That removed EasyOCR,
Tesseract and the separate language detector — three dependencies and about a
day of work. If anyone asks why there is no OCR library in the requirements,
that is the answer.

---

## What is actually trained

The big models stay frozen. What we train is a small fusion head on top of
twelve engineered features, plus a temperature for calibration — roughly 1,200
parameters. That is the only reason this fits on a free GPU.

```
Qwen2.5-VL (frozen) ─┐
MuRIL      (frozen) ─┼─→ 12 features ─→ [TRAINED MLP] ─→ verdict + honest score
evidence features   ─┘
```

Train it:

```bash
# 1. check the training loop runs at all (synthetic data, 10 seconds)
python -m train.make_dataset --mode bootstrap -n 600
python -m train.train_head

# 2. the real run, once you have images
python -m train.make_dataset --mode live \
       --images data/images --labels data/labels.jsonl \
       --public-base https://YOUR.ngrok.app/uploads \
       --out train/data/live.jsonl
python -m train.train_head --data train/data/live.jsonl
```

`train/metrics.json` then holds accuracy, macro-F1, per-class precision and
recall, the confusion matrix, and the calibration error before and after
temperature scaling. **Those are the numbers for your Results chapter.**

Three dataset modes, and the difference matters:

| Mode | What it gives you | May you report it? |
|---|---|---|
| `bootstrap` | Synthetic rows, to prove training runs | **No. Never.** |
| `distil` | Qwen labels unlabelled images; the small model learns from them | Train on it, never test on it |
| `live` | The real pipeline over your own labelled images | **Yes — this is your result** |

If the fusion head has not been trained yet, the pipeline uses Qwen's own
judgement instead and says so in `degraded`. So the app works from day one and
gets better when the head arrives.

---

## Two rules enforced in code, not just in the report

**Nothing in the explanation is generated.** `pipeline.build_explanation` only
interpolates a fixed sentence with values copied from an evidence row. A model
that can invent a plausible-sounding source has no business writing the
justification in a tool about truth. There is a test for this.

**The guard can only make the answer more cautious.** `pipeline.apply_guard`
can downgrade a confident verdict to "not sure" when the evidence is thin, but
it can never upgrade one. There is a test for that too.

---

## Why Neo4j and not a normal database

Not as a cache. As a provenance graph:

```
(:Photo)-[:APPEARS_ON]->(:Page)-[:PUBLISHED_BY]->(:Source)
(:Photo)-[:CLAIMED_AS]->(:Claim)
```

Which answers the question a table answers badly:

```cypher
MATCH (p:Photo)-[:CLAIMED_AS]->(c:Claim)
WITH p, count(DISTINCT c) AS claims WHERE claims > 1
RETURN p.phash, claims ORDER BY claims DESC
```

One photo, six unrelated claims, four languages — that is a recycled image, and
the graph shows it at a glance. `GET /api/reuse` returns it; the UI shows a
banner when it fires. **Do two or three checks on the same photo with different
captions during your demo so this banner appears.**

A forwarded photo is resized at every hop, so exact hashing would create a new
node each time and break the count. `app/graph.py` uses a DCT perceptual hash
plus band matching to recognise a re-forwarded copy. `smoke_test.py` tests it.

---

## The demo safety net

`DEMO_MODE=true` answers from `fixtures/demo_cases.json` for prepared images.
Before the review:

1. Pick three images: one clearly out of context, one genuine, one unverifiable.
2. Run each with `DEMO_MODE=false`, copy the JSON response from the browser
   network tab into `fixtures/demo_cases.json` under its phash.
3. Set `DEMO_MODE=true`.

Now the demo works with no internet, no API credit and no luck. Live checks on
new images still run normally.

---

## If something breaks

| Symptom | Cause | Fix |
|---|---|---|
| Always "not sure" | No `SERPAPI_KEY`, or the search cannot fetch your image | Set the key; run ngrok and set `PUBLIC_BASE_URL` |
| `qwen: OPENROUTER_API_KEY is not set` | No key | Add it to `.env` |
| Explanation stays English | No `SARVAM_API_KEY` | Add it, or accept English |
| Slow first request | MuRIL downloading (~900 MB) | Wait once, or `ENABLE_MURIL=false` |
| Graph note in the footer | AuraDB asleep or wrong URI | Wake the instance in the Aura console |
| `torch` won't install | Big download | `ENABLE_MURIL=false`; the app runs without it |


---

## The full command list

```bash
# setup
cp .env.example .env
python scripts/check_setup.py          # which keys are missing
python smoke_test.py                   # 16 checks, needs nothing
./run.sh                               # start the app on :8000
ngrok http 8000                        # so the search API can see your uploads

# datasets
python -m train.datasets --list                     # the table, with honest notes
python -m train.datasets --dataset verite           # downloads VERITE

# training
python -m train.make_dataset --mode bootstrap -n 600   # check the loop runs
python -m train.train_head                             # 10 seconds
python -m train.finetune_muril --data train/data/verite.jsonl --epochs 3
python -m train.make_dataset --mode live --images data/images \
       --labels data/labels.jsonl --public-base https://YOUR.ngrok.app/uploads
python -m train.train_head --data train/data/live.jsonl

# evaluation - this writes the results table for the report
python -m eval.run_eval --images data/images --labels data/labels.jsonl \
       --public-base https://YOUR.ngrok.app/uploads

# the Neo4j demo
python scripts/seed_graph.py           # add demo records
python scripts/seed_graph.py --show    # run the reuse query
python scripts/seed_graph.py --clear   # remove only the seeded rows
```

## Pushing to the repo

```bash
cd verilens
git init
git add -A
git commit -m "VeriLens: Qwen2.5-VL pipeline, MuRIL, Sarvam, Neo4j provenance graph"
git branch -M main
git remote add origin https://github.com/AdithyaPatil-1609/verilens.git
git push -u origin main
```

`.gitignore` already excludes `.env`, `uploads/`, model checkpoints and
training data, so no key and no large file can be committed by accident.
