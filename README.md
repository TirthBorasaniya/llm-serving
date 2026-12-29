# llm-serving

[![CI](https://github.com/TirthBorasaniya/llm-serving/actions/workflows/ci.yml/badge.svg)](https://github.com/TirthBorasaniya/llm-serving/actions/workflows/ci.yml)

Passes the answers of vLLM servers on to coding agents and other clients. If a server dies in the middle of an answer,
another one continues it from the last token. The client gets one unbroken answer, even if the server died within a tool
call.

**Status: the first part of a gateway.** This is a Go package with its tests, not a program to install yet. Routing,
budgets for teams, and fair sharing are not there. It has been tested with recorded answers and with vLLM's own server
code, but not yet with a real model on a GPU.

## The problem

Most answers of a coding agent end with a tool call. The model writes it as text, and a parser in vLLM turns that text
into a name and arguments while it streams. If another server continues the answer, its parser starts from nothing. It
sees the second half of a call and takes it for ordinary text. The agent gets a broken call and a line of markup.

## How it works

```mermaid
sequenceDiagram
    participant C as client
    participant R as relay
    participant A as server 1
    participant B as server 2
    C->>R: chat request
    R->>A: the same request, and the tokens, please
    A-->>R: text, pieces of a call, and their tokens
    R-->>C: text and pieces of a call
    Note over A: dies
    R->>B: render: which settings belong to this request?
    R->>B: generate: go on after exactly these tokens
    B-->>R: new tokens
    R->>B: derender: parse the old and the new tokens together
    B-->>R: the whole answer so far
    R-->>C: what the client does not have yet
```

The relay does not know how a model writes its calls. It keeps the tokens and lets vLLM do the parsing, so it works for
every format that vLLM can read. Before it sends anything, it checks that the parsed answer begins with what the client
already has. As long as no server dies, events pass through as they are.

[DECISIONS.md](DECISIONS.md) has the reasons, the alternatives, and the traps on the way.

## What it needs

- vLLM 0.32 or newer with `--enable-scale-out`, which switches the three endpoints on.
- The same model and the same options on all servers.

## What it does not do

- **Enforced formats** are not continued: a JSON schema, tools with `strict`, or a forced tool call. vLLM enforces a
  format from the first token of a request on, so it cannot start in the middle.
- The same is true for several answers at once, probabilities, stop words, and beam search.
- If the relay itself dies, its answers are lost.

In all of these cases the client gets an error, and never an answer that only looks complete.

## Tests

```bash
go test ./...
```

The tests need no GPU and no vLLM. A fake server replays recordings of vLLM's own server and refuses every request that
does not fit them. Every recorded answer is broken after every event, in six ways: the connection is reset, it closes too
early, it breaks within an event, the server reports an error, it aborts the answer, or it falls silent.

`cutcheck` does the same with real servers. It also breaks answers twice, kills a server while it is writing, and compares
every answer with the second parser that vLLM has for answers that do not stream. As a control, it continues answers the
simple way, from their text.

**With vLLM's own server code, without a GPU.** [serve.py](scripts/scripted_vllm/serve.py) runs the complete API server
of vLLM with a script in place of the model:

```bash
curl -L https://github.com/vllm-project/vllm/archive/refs/tags/v0.32.0.tar.gz | tar xz
uv venv && uv pip install -r vllm-0.32.0/requirements/common.txt torch==2.13.0
hf download Qwen/Qwen3-Coder-30B-A3B-Instruct-FP8 --exclude "*.safetensors" --local-dir tokenizer
go build ./cmd/cutcheck
PYTHONPATH=vllm-0.32.0 ./cutcheck -model m -parallel 8 -start ".venv/bin/python scripts/scripted_vllm/serve.py
  cmd/cutcheck/cases.json --model tokenizer --served-model-name m --host 127.0.0.1
  --enable-auto-tool-choice --tool-call-parser qwen3_coder --enable-scale-out"
```

**With a real model.** `scripts/h200/bundle.sh <folder>` packs a job for a SLURM cluster, and
[run.sh](scripts/h200/run.sh) says how to start it.
