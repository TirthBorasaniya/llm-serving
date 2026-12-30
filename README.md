# llm-serving

[![CI](https://github.com/TirthBorasaniya/llm-serving/actions/workflows/ci.yml/badge.svg)](https://github.com/TirthBorasaniya/llm-serving/actions/workflows/ci.yml)

A gateway between coding agents and the vLLM servers of a company. It knows every team by its key, gives it a daily
budget and a fair share of the servers, and keeps a conversation on the server that has it in the cache. If a server
dies in the middle of an answer, another one continues it from the last token, even within a tool call. The client gets
one unbroken answer.

**Status: it works in tests, and nobody uses it yet.** A real model on a GPU has completed all broken answers, see
[the results](#results). How fast and how fair the gateway is under load has not been measured. Kubernetes and scaling are
not there.

## What happens to a request

```mermaid
flowchart LR
    agent --> key["key<br>which team?"]
    key --> budget["budget<br>is anything left today?"]
    budget --> turn["turn<br>which team is next?"]
    turn --> server["server<br>who has the session?"]
    server --> relay["relay<br>pass the answer on"]
    relay -- "the server died" --> turn
    relay --> count["count<br>what has it taken?"]
```

- **Turns.** People who wait for an answer go before batch jobs. A team can be marked as a batch job, or a request says so
  with `"service_tier": "flex"`. Within both kinds, the team that has had the least work for its weight goes next. Work is what a GPU has to do: a token of the
  prompt that it has to read counts 1, one from the cache nearly nothing, and a written one several times as much. Room
  that nobody else wants goes to whoever asks.
- **Servers.** A server only gets as many answers and tokens as fit into it. All other requests wait in the gateway.
- **Sessions.** A request goes to the server that has its conversation in the cache. If that one is full, the request
  waits for it as long as another server would need to read the conversation again, and then moves.
- **Budgets** count the same work, per day in UTC. A team without anything left gets status 429 until midnight. A running
  answer is never stopped for it. The counts are in Redis, so several gateways share them and a restart does not lose them.
  If Redis is down, every gateway goes on with what it knows, and adds its own counts later.

## When a server dies

| Request | What happens to it |
|---|---|
| Its answer was running | It waits for another server, before the other requests of its team, and is not counted again. That server goes on after the last token. An answer of a batch job still lets people go first. |
| It was waiting | It keeps its place, because it did not belong to a server yet. Its session moves if it was on the dead server. |
| It comes later | It goes to other servers. The dead one gets nothing until it has passed a check. If answers fail again after that, it is left alone for longer every time. |
| No server is left | It waits up to a minute for one to come back. Then a waiting request gets status 503, and a running answer ends with an error. |
| Three servers died with it | It ends with an error, because it may be the reason. |

While the rest of an answer waits, the client gets a comment every five seconds. Clients skip comments, but the connection
stays open.

## Run it

```bash
go build ./cmd/gateway
./gateway -new-key                      # a key for a team, and the hash of it for the configuration
cp gateway.example.json gateway.json    # servers, teams, and limits
./gateway -config gateway.json
```

Without `redis` in the configuration, the budgets are in the memory of the gateway. With it, the password comes from the
environment variable `REDIS_PASSWORD`, and Redis should run with `--appendonly yes`. If several gateways share the servers,
`gateways` says how many there are, and each one uses its part of the room.

Agents use `http://<gateway>:8080/v1` as the address of the API. They can name their conversation in the header
`X-Session-ID`. Otherwise it is recognized by its beginning.

All servers need the same model and the same options, and vLLM 0.32 or newer:

```bash
vllm serve <model> --enable-scale-out --enable-prompt-tokens-details --enable-auto-tool-choice --tool-call-parser <parser>
```

The first option switches on the endpoints that continue an answer. The second one tells how much came from the cache.

## Metrics

With `metrics_listen` in the configuration, `GET /metrics` on that address shows numbers for Prometheus. It has a port of
its own, because it shows what all teams do.

| Question | Metric |
|---|---|
| How do requests end? | `gateway_requests_total` by team, batch, and result |
| How long do people wait for a server, and for the first word? | `gateway_wait_seconds`, `gateway_first_word_seconds` |
| Which answers have lost a server, and how did they end? | `gateway_broken_answers_total` |
| How full are the servers, and which of them work? | `gateway_running_tokens`, `gateway_server_room_tokens`, `gateway_server_up` |
| How much is waiting? | `gateway_waiting_requests`, `gateway_waiting_tokens` |
| What does a team use, and what is left? | `gateway_tokens_total`, `gateway_work_total`, `gateway_budget_used`, `gateway_budget_limit` |
| Does Redis work? | `gateway_redis_up` |

## How an answer is continued

Most answers of a coding agent end with a tool call. The model writes it as text, and a parser in vLLM turns that text
into a name and arguments while it streams. If another server continues the answer, its parser starts from nothing. It
sees the second half of a call and takes it for ordinary text. The agent gets a broken call and a line of markup.

```mermaid
sequenceDiagram
    participant C as client
    participant G as gateway
    participant A as server 1
    participant B as server 2
    C->>G: chat request
    G->>A: the same request, and the tokens, please
    A-->>G: text, pieces of a call, and their tokens
    G-->>C: text and pieces of a call
    Note over A: dies
    G->>B: render: which settings belong to this request?
    G->>B: generate: go on after exactly these tokens
    B-->>G: new tokens
    G->>B: derender: parse the old and the new tokens together
    B-->>G: the whole answer so far
    G-->>C: what the client does not have yet
```

The gateway does not know how a model writes its calls. It keeps the tokens and lets vLLM do the parsing, so it works for
every format that vLLM can read. Before it sends anything, it checks that the parsed answer begins with what the client
already has. As long as no server dies, events pass through as they are.

[DECISIONS.md](DECISIONS.md) has the reasons, the alternatives, and the traps on the way.

## Results

Two vLLM 0.32 servers with Qwen3-Coder-30B-A3B-Instruct-FP8 on one H200. Ten questions of a coding agent, whose answers were
broken after every event, or 300 times if they were long. Then the other server had to complete them.
`./cutcheck -show results/cut-answers-h200.json` prints this table.

| | Answers | Right |
|---|---|---|
| Without a break | 80 | 80 |
| Broken in the text | 361 | 361 |
| Broken in a tool call | 647 | 647 |
| Broken twice | 240 | 240 |
| Broken, at the usual temperature of the model | 240 | 240 |
| Running in a tool call when their server was killed | 24 | 24 |
| *Control: broken in a tool call, continued from the text* | *379* | *10* |

Right means that the answer is complete, and that text and calls are what the second parser of vLLM finds in the same
tokens. If the tokens are the same as without a break, the rest has to be the same too. That was the case for 245 of the
647 answers that broke in a tool call. The others differ in their words, as they do on a GPU without any break: only 33 of
the 80 unbroken answers had the same tokens as the first one. All calls had valid arguments of the right types.

These are 1,512 broken answers without a mistake, but to ten questions, from one model with one format of tool calls. One
question asks for a file that contains the text `</parameter>`. The model wrote it, and the parser of vLLM 0.32 ended the
value there, with and without a break.

## What it does not do

- **Enforced formats** are not continued: a JSON schema, tools with `strict`, or a forced tool call. vLLM enforces a
  format from the first token of a request on, so it cannot start in the middle. The same is true for several answers at
  once, probabilities, stop words, and beam search. The client gets an error, and never an answer that only looks complete.
- **Gateways share budgets, but not turns.** Each one orders its own requests, and uses a fixed part of every server. If
  one of them dies, its answers are lost, and its part is idle until it is back.
- **Nobody is stopped for anybody.** People go before batch jobs that wait, and not before those that run.
- **Speed is not measured yet.** What a server can hold and what a token counts are estimates, to be replaced by numbers
  from the GPU.
- It only answers chat requests.

## Tests

```bash
go test ./...
```

The tests need no GPU and no vLLM. A fake server replays recordings of vLLM's own server and refuses every request that
does not fit them. Every recorded answer is broken after every event, in six ways: the connection is reset, it closes too
early, it breaks within an event, the server reports an error, it aborts the answer, or it falls silent. The queue is
tested on a clock of its own, with servers that die and come back while hundreds of requests wait.

```bash
scripts/test_redis.sh
```

This runs the tests of the budgets with a real Redis in Docker, and stops and starts it in between. Without Docker, they
use a stand-in.

`cutcheck` breaks the answers of real servers. It also breaks answers twice, kills a server while it is writing, and
compares every answer with the second parser that vLLM has for answers that do not stream. As a control, it continues
answers the simple way, from their text.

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
