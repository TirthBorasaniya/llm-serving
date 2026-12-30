# llm-serving

[![CI](https://github.com/TirthBorasaniya/llm-serving/actions/workflows/ci.yml/badge.svg)](https://github.com/TirthBorasaniya/llm-serving/actions/workflows/ci.yml)

**When an LLM server dies in the middle of a tool call, the coding agent is left with half a call, and no other server
can simply finish it, because its parser never saw how the call began.**

llm-serving is a gateway in Go for a company that runs its own models on several
[vLLM](https://github.com/vllm-project/vllm) servers. If one of them dies, another one finishes its answers, and the
agents see a pause instead of an error. The gateway also shares the servers between teams, with daily budgets and a fair
queue.

In a test with a real 30B model on an H200, all 647 answers that were cut inside a tool call were completed correctly.
They come from nine questions, so this shows that the method works, and not how often it would fail. See
[the result and its limits](#result).

**Status:** it works in tests, and nobody uses it yet. It has not run under load or on Kubernetes. See
[what is not built yet](#not-built-yet).

## How it works

A model writes a tool call as text, for example `<function=read_file>`. A parser in vLLM turns this text into a name and
arguments, which reach the agent piece by piece. If the server dies halfway, the two obvious ways out fail:

- **Ask again from the start.** The agent already has the first half, and a second answer can be worded differently, so
  the halves do not fit together. The agent itself would have to throw its half away and start over.
- **Let another server continue the text.** Its parser starts in the middle of the call and takes the rest for ordinary
  text. In the test below, this worked for 10 of 379 answers.

The gateway continues from the tokens instead, the numbers that a model really reads and writes:

1. It asks for the token IDs of every answer, and keeps them while it passes the stream on.
2. If the stream breaks, another server gets the prompt and these tokens, and writes on from exactly there.
3. That server then parses all tokens of the answer in one piece, the old and the new ones. The gateway checks that the
   result begins with what the agent already has, and sends the rest.

```mermaid
sequenceDiagram
    participant C as agent
    participant G as gateway
    participant A as server 1
    participant B as server 2
    C->>G: request
    G->>A: the same request, asking for token IDs
    A-->>G: text, parts of a call, and their token IDs
    G-->>C: text and parts of a call
    Note over A: dies
    G->>B: continue after exactly these tokens
    B-->>G: new tokens
    G->>B: parse the old and the new tokens together
    B-->>G: the whole answer so far
    G-->>C: what the agent does not have yet
```

All parsing stays in vLLM, so the gateway does not have to know how a model writes its calls. As long as no server dies,
the agent gets the same stream as from vLLM itself. A stream counts as broken if the connection closes, the server
reports an error, or nothing comes for 15 seconds (`quiet_seconds`).

### From the request to the answer

```mermaid
flowchart TB
    agents["agents of several teams"] --> gateway
    subgraph gateway
        direction LR
        budget["budget<br>anything left today?"] --> queue["queue<br>who is next, and where?"]
        queue --> relay["relay<br>pass on, or continue"]
        relay -- "server died" --> queue
    end
    gateway --> servers["vLLM servers"]
    gateway <--> redis[("Redis<br>counts of the budgets")]
```

- **Budget.** A team can have a daily budget for the work of the GPUs. A token of the prompt counts 1, or 0.05 if it is
  still in the cache, and a written token counts 7.5. These prices are estimates. Once the budget is used up, new
  requests get status 429 until midnight UTC, and running answers go on. The counts are in Redis, so several gateways
  share them and a restart does not lose them. If Redis is down, every gateway counts alone and adds its counts later.
- **Queue.** A server only gets what fits into its memory. Everything else waits in the gateway, where it is safe if the
  server dies. People go before batch jobs. Within both, the team that has had the least work for its weight goes next.
- **Server.** A conversation stays on the server that has it in its cache. If that one is full, the request waits for as
  long as another server would need to read the conversation again, and then moves.

### When a server dies

| Request | What happens to it |
|---|---|
| Its answer was running | It goes back into the queue, before the other requests of its team, and another server continues it. It is not charged again. A batch job still lets people go first. |
| It was waiting | It keeps its place, because it did not belong to a server yet. |
| It comes later | It goes to another server. The dead one gets nothing until it has passed a health check. |
| No server is left | It waits for up to a minute, or ten minutes if it is a batch job. Then it ends with an error. |
| Three servers died with it | It ends with an error, because it may be the reason. |

While an answer waits for its rest, the agent gets a comment in the stream every five seconds, which keeps the
connection open. An answer that is not streamed starts again from the beginning.

[DECISIONS.md](DECISIONS.md) has the reasons for all this, the alternatives, and what they cost.

## Result

Two vLLM 0.32.0 servers ran
[Qwen3-Coder-30B-A3B-Instruct-FP8](https://huggingface.co/Qwen/Qwen3-Coder-30B-A3B-Instruct-FP8) on one NVIDIA H200.
[cutcheck](cmd/cutcheck) asked ten questions with the tools of a coding agent. It broke every answer after every token,
or at 300 places if the answer was long, and the other server had to complete it.

| Answers | Tried | Right |
|---|---|---|
| **Broken inside a tool call** | **647** | **647** |
| Broken anywhere else | 361 | 361 |
| Broken twice | 240 | 240 |
| Broken at the usual temperature of the model, instead of 0 | 240 | 240 |
| Server killed during a tool call | 24 | 24 |
| *Comparison: broken inside a tool call, continued from the text* | *379* | *10* |

Right means that the answer is complete, and that text and calls are what vLLM's other parser, the one for answers that
do not stream, finds in the same tokens. All calls had valid arguments of the right types. When the server was killed,
the longest pause for an agent was 2 seconds. The comparison took at most 48 places in each answer.

What limits this result:

- **Few questions.** The 647 breaks are places in the answers to nine questions, because the tenth needs no tool. 283 of
  them are in one long answer. They are not 647 independent tries, so they say little about how often it would fail.
- **One setup.** It was one model with one format of tool calls, one version of vLLM, and one GPU for both servers.
- **Other words.** Only 245 of the 647 have the same tokens as the answer without a break. That is usual on a GPU: even
  without a break, only 33 of 80 repeated answers had them. Whether the other answers are as good was not judged.
- **Flaws of vLLM stay.** 43 of the 647 belong to a question that asks for a file with the text `</parameter>` in it.
  vLLM's parser ends the file there, also without a break. The gateway then delivers the same incomplete file as vLLM
  alone, and that counts as right.
- **Not the whole gateway.** Only the part that continues answers ran on the GPU, at commit `1725b00`. The queue and the
  budgets came later, and have only been tested with recorded and scripted answers.

[The report](results/cut-answers-h200.json) has the numbers for each question. This prints the sums:

```bash
go run ./cmd/cutcheck -show results/cut-answers-h200.json
```

## Not built yet

The next steps, in this order:

1. **Kubernetes.** There is no image, no manifest, and no scaling. The servers are a fixed list in the configuration,
   and changing it takes a restart.
2. **Measured limits.** How much fits on a server, how fast it reads, and what a token counts are estimates. They have
   to be measured on a GPU.
3. **Numbers under load.** Speed, fairness between teams, and what a dead server means for everybody else are not
   measured. That takes a replay of real agent traffic, a comparison with plain round-robin, and the limits from step 2.

## Known limits

- **Some answers cannot be continued:** those in an enforced format, which are JSON schemas, tools with `strict`, and
  forced tool calls, and those with several choices, log probabilities, stop words, or beam search. If their server
  dies, the agent gets an error, and never an answer that only looks complete.
- **Gateways share budgets, but not the queue.** Each one orders its own requests and uses a fixed part of every server.
  If a gateway dies, its running answers are lost, and its part stays idle until it is back.
- **Running batch jobs are not stopped** when a person comes.
- **Only `/v1/chat/completions`** is supported.

## Run it

This needs Go 1.27, and servers with vLLM 0.32 or newer that all have the same model and the same options:

```bash
vllm serve <model> --enable-scale-out --enable-prompt-tokens-details --enable-auto-tool-choice --tool-call-parser <parser>
```

`--enable-scale-out` switches on the endpoints that continue an answer. `--enable-prompt-tokens-details` reports how
much of a prompt came from the cache. Agents should only be able to reach the gateway, because vLLM knows no teams and
no budgets.

```bash
go build ./cmd/gateway
./gateway -new-key                      # prints a key for a team, and its hash for the configuration
cp gateway.example.json gateway.json    # then set the servers, the teams, and their hashes
./gateway -config gateway.json
```

- **Agents** use `http://<gateway>:8080/v1` as the base URL and the key of their team as the API key. They can name
  their conversation in the header `X-Session-ID` or in the field `prompt_cache_key`. Otherwise it is recognized by its
  first messages.
- **Batch jobs** are all requests of a team with `"batch": true`, and single requests with `"service_tier": "flex"`.
- **Several gateways** need Redis, and `gateways` says how many there are. The password comes from the environment
  variable `REDIS_PASSWORD`. Redis should run with `--appendonly yes`, so that it keeps the counts when it restarts.
- **A single gateway** needs no Redis. Set `gateways` to 1 and remove `redis`. The budgets are then in memory, and a
  restart sets them back to zero.
- **Metrics** for Prometheus are at `/metrics` on the port in `metrics_listen`: how requests end, how long they wait,
  which answers have lost a server, how full the servers are, and what every team has used. `/health` and `/ready` are
  for health checks.

## Tests

```bash
go test ./...
```

This needs no GPU and no vLLM. A fake server replays recordings of vLLM's own API server and refuses every request that
does not fit them. Every recorded answer is broken after every event, in six ways, from a reset connection to a server
that falls silent. The queue is tested on a clock of its own, with servers that die and come back while hundreds of
requests are on their way.

`scripts/test_redis.sh` tests the budgets with a real Redis in Docker, and stops and starts it in between.

**With vLLM's own server code, without a GPU.** [serve.py](scripts/scripted_vllm/serve.py) runs the complete API server
of vLLM with a script in place of the model. This takes a few minutes, and has only been tried on a Mac:

```bash
curl -L https://github.com/vllm-project/vllm/archive/refs/tags/v0.32.0.tar.gz | tar xz
uv venv && uv pip install -r vllm-0.32.0/requirements/common.txt torch==2.13.0
uvx --from huggingface-hub hf download Qwen/Qwen3-Coder-30B-A3B-Instruct-FP8 --exclude "*.safetensors" --local-dir tokenizer
go build ./cmd/cutcheck
PYTHONPATH=vllm-0.32.0 ./cutcheck -model m -parallel 8 -start ".venv/bin/python scripts/scripted_vllm/serve.py
  cmd/cutcheck/cases.json --model tokenizer --served-model-name m --host 127.0.0.1
  --enable-auto-tool-choice --tool-call-parser qwen3_coder --enable-scale-out"
```

**With a real model.** `scripts/h200/bundle.sh <folder>` packs the test above as a job for a SLURM cluster, and
[run.sh](scripts/h200/run.sh) says how to start it.

## Code

| Folder | Content |
|---|---|
| [internal/relay](internal/relay) | Passes answers on, and continues them on another server |
| [internal/dispatch](internal/dispatch) | The queue: turns, conversations, and the state of the servers |
| [internal/budget](internal/budget), [internal/redis](internal/redis) | Budgets per team and day, in memory or in Redis |
| [internal/gateway](internal/gateway) | Configuration, keys, health checks, and metrics |
| [internal/cut](internal/cut), [internal/fakevllm](internal/fakevllm) | For tests: breaks streams, and replays recorded answers |
| [cmd/gateway](cmd/gateway), [cmd/cutcheck](cmd/cutcheck) | The gateway, and the test with real servers |

## License

[MIT](LICENSE)
