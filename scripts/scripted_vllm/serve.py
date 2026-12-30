"""vLLM's own API server with a script instead of a model.

    python serve.py CASES.json [options of vllm serve]

Everything but the engine is vLLM: the chat template, the streams, the parsers, and the endpoints that --enable-scale-out
adds. The engine gives fixed answers. It continues an answer only if the prompt ends with exactly the beginning of it,
and writes the word DERAILED otherwise. No GPU and no weights are needed, only the source of vLLM on PYTHONPATH, the
packages in its requirements/common.txt, PyTorch, and the tokenizer of the model.

STEP_TOKENS and STEP_SECONDS set how many tokens come at once and how long that takes.
"""

import asyncio
import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace

# Nothing is computed here, so vLLM must not look for a GPU. It ends with an error if it finds none.
os.environ.setdefault("VLLM_TARGET_DEVICE", "cpu")

from vllm import AsyncEngineArgs, envs
from vllm.config import VllmConfig
from vllm.engine.protocol import EngineClient
from vllm.entrypoints.launchers.api_server.entry import build_and_serve
from vllm.entrypoints.launchers.launcher import setup_server
from vllm.outputs import CompletionOutput, RequestOutput
from vllm.renderers import renderer_from_config
from vllm.utils.argparse_utils import FlexibleArgumentParser
from vllm.v1.engine.detokenizer import IncrementalDetokenizer

try:
    from vllm.entrypoints.common.cli_args import make_arg_parser, validate_parsed_serve_args
except ModuleNotFoundError:  # vLLM 0.32
    from vllm.entrypoints.launchers.cli_args import make_arg_parser, validate_parsed_serve_args

ANSWER = "<|im_start|>assistant\n"
STEP = int(os.environ.get("STEP_TOKENS", "1"))
PAUSE = float(os.environ.get("STEP_SECONDS", "0"))


class ScriptedEngine(EngineClient):
    is_running, is_stopped, errored, dead_error = True, False, False, None
    input_processor = None

    def __init__(self, config, cases):
        self.vllm_config, self.model_config = config, config.model_config
        self.renderer = renderer_from_config(config)
        self.tokenizer = self.renderer.get_tokenizer()
        self.cases = [(case["messages"][-1]["content"], case["answer"], self.tokens(case["answer"])) for case in cases]

    def tokens(self, text):
        return [*self.tokenizer.encode(text, add_special_tokens=False), self.tokenizer.eos_token_id]

    def rest(self, prompt):
        """Return the tokens that follow a prompt, which can end with a part of the answer."""
        head, _, begun = self.tokenizer.decode(prompt, skip_special_tokens=False).rpartition(ANSWER)
        for question, answer, tokens in self.cases:
            if question not in head:
                continue
            for count in range(len(tokens)):
                # The same tokens, or at least the same text.
                if prompt[len(prompt) - count :] == tokens[:count] and self.tokenizer.decode(tokens[:count]) == begun:
                    return tokens[count:]
            if answer.startswith(begun):
                return self.tokens(answer[len(begun) :])
        return self.tokens("DERAILED")

    async def generate(self, prompt, sampling_params, request_id, **_):
        ids = list(prompt["prompt_token_ids"])
        tokens = self.rest(ids)
        limited = len(tokens) > sampling_params.max_tokens
        tokens = tokens[: sampling_params.max_tokens]
        request = SimpleNamespace(
            request_id=request_id, prompt_token_ids=ids, prompt_embeds=None, sampling_params=sampling_params
        )
        detokenizer = IncrementalDetokenizer.from_new_request(self.tokenizer, request)
        for start in range(0, len(tokens), STEP):
            new, last = tokens[start : start + STEP], start + STEP >= len(tokens)
            detokenizer.update(list(new), stop_terminated=last and not limited)
            text = detokenizer.get_next_output_text(finished=last, delta=True)
            reason = None if not last else "length" if limited else "stop"
            output = CompletionOutput(0, text, new, None, None, finish_reason=reason)
            yield RequestOutput(request_id, None, ids, None, [output], last, num_cached_tokens=0)
            await asyncio.sleep(PAUSE)

    async def get_supported_tasks(self):
        return ("generate",)

    async def check_health(self):
        pass

    async def abort(self, request_id):
        pass

    async def is_tracing_enabled(self):
        return False

    async def do_log_stats(self):
        pass


# The rest of the interface is for training, profiling, and saving memory. No request of these tests gets there.
ScriptedEngine.__abstractmethods__ = frozenset()


async def main():
    cases = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))["cases"]
    args = make_arg_parser(FlexibleArgumentParser()).parse_args(sys.argv[2:])
    validate_parsed_serve_args(args)
    address, sock = setup_server(args, reuse_port=False)
    engine = AsyncEngineArgs.from_cli_args(args)
    model = engine.create_model_config()
    # Nothing is computed, so it does not matter whether this computer could.
    model.quantization = None
    envs.VLLM_CPU_KVCACHE_SPACE = 0
    config = VllmConfig(
        model_config=model,
        logging_config=engine.create_logging_config(),
        structured_outputs_config=engine.create_structured_outputs_config(),
    )
    await (await build_and_serve(ScriptedEngine(config, cases), address, sock, args))


if __name__ == "__main__":
    asyncio.run(main())
