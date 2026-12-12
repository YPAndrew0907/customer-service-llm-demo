# Customer-service demo

Follow a fictional shop's support reply from the customer's question through tokenization, vector representation, FAQ retrieval, context, emotion scoring and reply generation. The interface lets visitors pause each stage and inspect the values behind it.

The NumPy runtime uses `minuva/MiniLMv2-goemotions-v2` to encode text and score 28 emotion labels. The shop FAQ provides the retrieval corpus. A live reply uses the OpenAI API; the recorded example plays without a provider key.

## Run locally

Use Python 3.13 and Node.js 22. From the project root:

```sh
python3.13 -m venv .venv
.venv/bin/python -m pip install -r deploy/requirements.txt
.venv/bin/python backend/scripts/prepare_lite_models.py --only lite-minilm
(cd frontend && npm ci && npm run build)
LLMDEMO_RUNTIME=lite LLMDEMO_TEACH=1 .venv/bin/uvicorn llmdemo.server:app --app-dir backend
```

Open [the demo](http://127.0.0.1:8000/) or [replay the recorded keyboard-refund example](http://127.0.0.1:8000/?fixture=keyboard-refund&autorun=1). The first setup downloads the pinned encoder files. To generate fresh replies, set `OPENAI_API_KEY` in the server's environment. The server sends the customer's message and retrieved support context to the provider when a live reply is requested. The example email addresses in the FAQ use reserved domains.

## Project layout

- `backend/llmdemo/` implements the API, encoder, retrieval and reply generation.
- `data/` contains the fictional shop's FAQ and tone rules.
- `frontend/` contains the React interface and browser tests.
- `fixtures/` contains recorded runs for replay.
- `backend/scripts/` contains model preparation, cache building and evaluation tools.
- `Dockerfile` and `deploy/` describe the container build and startup command.
