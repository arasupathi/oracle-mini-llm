# Oracle Mini LLM

A tiny GPT-style language model trained from zero on ten Oracle database incident
scenarios. It runs in the browser and shows each part of an LLM with real numbers:
training data, tokens, parameters, training loss, and token-by-token generation.

| | |
|---|---|
| Training text | 10 scenarios, 140 incident reports, about 52 pages |
| Vocabulary | 512 tokens (byte-pair encoding learned from the text) |
| Parameters | 285,312 |
| Model | 2 layers, 4 attention heads, 96 dimensions, 128-token context |
| Training | 3,000 steps, about 4 minutes on 2 CPU cores |

## Files

- `index.html` - the interactive page
- `engine.js` - tokenizer and model forward pass in plain JavaScript
- `model.json` - trained weights, vocabulary and training log
- `training/gen_corpus.py` - writes the training text (`corpus.txt`)
- `training/train.py` - trains the tokenizer and the model, writes `model.json`

## Run the page locally

The page loads `model.json`, so open it through a local web server:

    python3 -m http.server 8000

Then open http://localhost:8000

## Train it yourself

    pip install torch numpy
    cd training
    python3 gen_corpus.py        # writes corpus.txt and corpus_meta.json
    python3 train.py 96 3000     # model width, training steps
    cp model.json ..

## Note

The incident reports are simplified sample text written for teaching. The model
memorises ten templates and will state wrong things confidently. Do not use its
output as Oracle guidance.
