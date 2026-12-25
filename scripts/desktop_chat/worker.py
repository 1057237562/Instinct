"""One local model per desktop window. UTF-8 JSON lines on stdin/stdout."""
import gc
import importlib
import importlib.machinery
import importlib.util
import json
import os
from pathlib import Path
import queue
import sys
import threading

ROOT = Path(__file__).resolve().parents[2]


def setup_imports():
    """Allow direct launch even when another Windows process locks root enumeration."""
    sys.path.insert(0, str(ROOT))
    try:
        with os.scandir(ROOT):
            return
    except PermissionError as exc:
        if getattr(exc, 'winerror', None) != 32:
            raise
    # A sharing violation on the parent can still leave the package folders readable.
    for name in ('scripts', 'trainer', 'model'):
        folder = ROOT / name
        init = folder / '__init__.py'
        if init.is_file():
            spec = importlib.util.spec_from_file_location(name, init)
        else:
            spec = importlib.machinery.ModuleSpec(name, loader=None, is_package=True)
            spec.submodule_search_locations.append(str(folder))
        package = importlib.util.module_from_spec(spec)
        sys.modules[name] = package
        if init.is_file():
            spec.loader.exec_module(package)


def models():
    from scripts.chat_native import discover_chat_weights
    return [Path(path).relative_to(ROOT).as_posix() for path in discover_chat_weights(ROOT).values()]


def load_model(path):
    import trainer.compile_cache  # noqa: F401
    import datasets  # noqa: F401 -- Windows DLL ordering
    import torch
    from transformers import AutoTokenizer
    from model.inference_runtime import optimize_inference, select_inference_dtype, warmup_decode
    from trainer.trainer_utils import validate_tokenizer_vocab_size
    from scripts.web_demo_utils import resolve_model_config_path

    if path.suffix == '.npz':
        from scripts.convert_cublas_checkpoint import load_npz_weights
        state, config = load_npz_weights(path)
        if not config:
            raise ValueError('Native checkpoint has no embedded model config.')
    else:
        sidecar = resolve_model_config_path(str(path), str(ROOT))
        if not sidecar:
            raise ValueError('Missing model configuration.')
        config = json.loads(Path(sidecar).read_text(encoding='utf8'))
        state = torch.load(path, weights_only=True, map_location='cpu')

    module = {'standard': 'model_instinct', 'linear': 'model_instinct_linear',
              'recurrsive_instinct': 'model_recurrsive_instinct'}[config.get('model_architecture', 'standard')]
    backbone = importlib.import_module('model.' + module)
    cfg = backbone.InstinctConfig(**config)
    tokenizer_path = ROOT / ('model_v3' if cfg.vocab_size == 24576 else 'model')
    tokenizer = AutoTokenizer.from_pretrained(str(tokenizer_path), local_files_only=True)
    validate_tokenizer_vocab_size(tokenizer, cfg.vocab_size, source='checkpoint')
    model = backbone.InstinctForCausalLM(cfg)
    model.load_state_dict(state, strict=True)
    del state
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model = model.to(dtype=select_inference_dtype(device)).eval().to(device)
    mode = os.environ.get('INSTINCT_INFERENCE_COMPILE', 'auto')
    model = optimize_inference(model, mode)
    if mode == 'auto' and getattr(model, '_static_cache_ok', False):
        warmup_decode(model)
    return model, tokenizer, device


def encode_turn(tokenizer, messages, tools, thinking, limit, device):
    """Drop only complete older exchanges, never truncate the current prompt or tool chain."""
    current = max(i for i, msg in enumerate(messages) if msg['role'] == 'user')
    first = int(messages[0]['role'] == 'system')
    while True:
        prompt = tokenizer.apply_chat_template(messages, tools=tools or None, tokenize=False,
                                               add_generation_prompt=True, open_thinking=thinking)
        batch = tokenizer(prompt, return_tensors='pt', truncation=False)
        remaining = limit - batch.input_ids.shape[1]
        if remaining > 0:
            return batch.to(device), remaining, prompt.rstrip().endswith('<think>')
        if current <= first:
            raise ValueError('The message and tools fill the context. Shorten the prompt or use smaller files.')
        del messages[first:first + 2]
        current -= 2


def generate(runtime, request, cancelled, emit):
    from scripts.chat_generation import GenerationTask
    from scripts.chat_tools import (ChatTextIteratorStreamer, restore_thinking_prefix, run_tool_calls,
                                    split_tool_calls, tool_request_message)
    from scripts.stream_metrics import TokenRateStreamer, combine_generation_stats, render_updates
    from scripts.desktop_chat import agent

    model, tokenizer, device = runtime
    files = agent.attachments(request.get('files', []))
    enabled = request.get('tools', [])
    tools = agent.tool_schemas(enabled, files)
    names = {t['function']['name'] for t in tools}
    messages = agent.prompt_messages(request.get('history', []), request['text'], files, enabled,
                                     min(20, max(0, int(request.get('historySize', 6)))))
    temperature = float(request.get('temperature', .7))
    deltas = request.get('streamDeltas', False)
    budget = min(65536, max(1, int(request.get('maxTokens', 2048))))
    stats, calls_left = [], agent.MAX_CALLS
    for turn in range(agent.MAX_ROUNDS + 1):
        if cancelled.is_set():
            break
        inputs, remaining, thinking = encode_turn(
            tokenizer, messages, tools, request.get('thinking', False),
            model.config.max_position_embeddings, device)
        streamer = TokenRateStreamer(ChatTextIteratorStreamer(tokenizer, skip_prompt=True))
        kwargs = dict(input_ids=inputs.input_ids, attention_mask=inputs.attention_mask,
                      eos_token_id=tokenizer.eos_token_id, max_new_tokens=min(remaining, budget),
                      do_sample=temperature > 0, temperature=temperature, top_p=.95,
                      repetition_penalty=float(request.get('penalty', 1.0)),
                      streamer=streamer, stream_chunk_size=16)
        task = GenerationTask(model, kwargs)
        task.cancelled = cancelled
        task.start()
        try:
            previous = ''
            for text, final in render_updates(streamer, interval=.06, adaptive=not deltas):
                answer = restore_thinking_prefix(text, thinking)
                visible, calls = split_tool_calls(answer, streaming=not final)
                # A completed protocol marker can revise text that was visible earlier.
                # Send a snapshot on correction and for clients using the original protocol.
                if deltas and visible.startswith(previous):
                    if len(visible) > len(previous):
                        emit('text', round=turn, delta=visible[len(previous):])
                else:
                    emit('text', round=turn, text=visible)
                previous = visible
            task.raise_if_failed()
        finally:
            # Do not reuse the static cache while another producer can write to it.
            if task.thread.is_alive():
                task.thread.join()
        stats.append(streamer.snapshot())
        budget -= stats[-1]['tokens']
        if cancelled.is_set():
            break
        if not calls:
            if tools and (proposal := agent.proposal(visible, tools)):
                emit('proposal', action=proposal)
            break
        if not tools:
            raise ValueError('This response requested a tool. Enable Agent and try again.')
        if turn >= agent.MAX_ROUNDS or len(calls) > calls_left or budget <= 0:
            raise ValueError('Agent reached the tool or token limit. Continue in a new message.')
        calls_left -= len(calls)
        messages.append(tool_request_message(visible, calls))
        for event in run_tool_calls(calls, names, lambda name, args: agent.execute(name, args, files)):
            emit('tool', tool=event)
            messages.append({'role': 'tool', 'content': json.dumps(event['result'], ensure_ascii=False)})
    return combine_generation_stats(stats)


def read_commands():
    """A blocking pipe read can stall Windows DLL initialization on other threads."""
    if os.name != 'nt':
        yield from sys.stdin
        return
    import _winapi
    import msvcrt
    import time
    handle = msvcrt.get_osfhandle(sys.stdin.fileno())
    pending = bytearray()
    while True:
        try:
            available, _ = _winapi.PeekNamedPipe(handle)
            if not available:
                time.sleep(.03)
                continue
            data, _ = _winapi.ReadFile(handle, min(65536, available))
        except BrokenPipeError:
            return
        if not data:
            return
        pending.extend(data)
        while (end := pending.find(b'\n')) >= 0:
            yield pending[:end].decode('utf-8')
            del pending[:end + 1]


def serve(source, output):
    def emit(event, **fields):
        print(json.dumps(dict(event=event, **fields), ensure_ascii=False, allow_nan=False),
              file=output, flush=True)

    jobs = queue.Queue()

    def read():
        cancel = threading.Event()
        try:
            for line in source:
                request = json.loads(line)
                if request['op'] == 'stop':
                    cancel.set()
                else:
                    if request['op'] == 'generate':
                        cancel = threading.Event()
                    jobs.put((request, cancel))
        finally:
            cancel.set()
            jobs.put(None)

    threading.Thread(target=read, daemon=True).start()
    runtime = loaded = None
    available = []
    while (job := jobs.get()) is not None:
        request, cancel = job
        op = request['op']
        try:
            if op == 'models':
                available = models()
                emit('models', paths=available)
                continue
            if op == 'run':
                import trainer.compile_cache  # noqa: F401
                import datasets  # noqa: F401 -- Windows DLL ordering on a reopened chat
                from scripts.desktop_chat.agent import approved_action
                emit('approved', tool=approved_action(request))
                continue
            if op not in ('generate', 'unload'):
                raise ValueError('Unknown operation')
            path = request.get('model')
            if op == 'generate' and path not in available:
                raise ValueError('Choose an available model first.')
            if runtime and (op == 'unload' or path != loaded):
                runtime = loaded = None
                gc.collect()
                import torch
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                emit('unloaded')
            if op == 'unload':
                continue
            if runtime is None:
                emit('loading', path=path)
                runtime = load_model(ROOT / path)
                loaded = path
            emit('ready', path=loaded, device=runtime[2],
                 context=runtime[0].config.max_position_embeddings,
                 static=bool(getattr(runtime[0], '_static_cache_ok', False)))
            stats = generate(runtime, request, cancel, emit)
            emit('done', cancelled=cancel.is_set(), stats=stats)
        except Exception as exc:
            emit('error', message=f'{type(exc).__name__}: {exc}')


if __name__ == '__main__':
    protocol, sys.stdout = sys.stdout, sys.stderr  # keep library logging out of the protocol
    setup_imports()
    serve(read_commands(), protocol)
