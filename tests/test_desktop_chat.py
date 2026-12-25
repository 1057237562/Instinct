"""Desktop chat protocol, bounded tools and model-facing generation contract."""
import json
import os
from pathlib import Path
import subprocess
import sys
import threading
from types import SimpleNamespace

import pytest
import torch
from transformers import AutoTokenizer

from scripts.chat_native import discover_chat_weights
from scripts.desktop_chat import agent, worker


@pytest.fixture(scope='module')
def tokenizer():
    return AutoTokenizer.from_pretrained(str(worker.ROOT / 'model_v3'), local_files_only=True)


class ScriptedModel:
    config = SimpleNamespace(max_position_embeddings=4096)

    def __init__(self, tokenizer, *replies):
        self.tokenizer = tokenizer
        self.replies = iter(replies)
        self.prompts = []
        self.options = []

    def generate(self, input_ids, streamer, **options):
        self.prompts.append(self.tokenizer.decode(input_ids[0]))
        self.options.append(options)
        streamer.put(input_ids)
        reply = next(self.replies) + '<|im_end|>'
        streamer.put(torch.tensor(self.tokenizer.encode(reply, add_special_tokens=False)))
        streamer.end()


def call(name, **arguments):
    return '<tool_call>' + json.dumps(dict(name=name, arguments=arguments)) + '</tool_call>'


def run(model, **kwargs):
    events = []
    stats = worker.generate((model, model.tokenizer, 'cpu'), {'text': 'Help me', **kwargs},
                            threading.Event(), lambda event, **fields: events.append((event, fields)))
    return events, stats


def test_plain_chat_stream_and_greedy_path(tokenizer):
    model = ScriptedModel(tokenizer, 'Hello!')
    events, stats = run(model, temperature=0, history=[{'user': 'Question', 'answer': 'Answer'}])
    assert events[-1][1]['text'] == 'Hello!'
    assert stats['tokens'] > 0
    assert 'Question' in model.prompts[0] and '<tools>' not in model.prompts[0]
    assert not model.options[0]['do_sample']
    assert model.options[0]['stream_chunk_size'] == 16
    assert set(model.options[0]) == {'attention_mask', 'eos_token_id', 'max_new_tokens', 'do_sample',
                                     'temperature', 'top_p', 'repetition_penalty', 'stream_chunk_size'}


def test_delta_stream_sends_only_changes_and_corrects_protocol_revisions(tokenizer, monkeypatch):
    from scripts import stream_metrics

    def updates(streamer, *, interval, adaptive):
        assert not adaptive
        list(streamer)
        yield '你好', False
        yield '你好 world', False
        yield '你好 world<tool_', False
        yield '你好 world<tool_x', False
        yield '你好 world<tool_x', True

    monkeypatch.setattr(stream_metrics, 'render_updates', updates)
    events, _ = run(ScriptedModel(tokenizer, 'Ok'), streamDeltas=True)
    assert events == [('text', {'round': 0, 'delta': s}) for s in ('你好', ' world', '<tool_x')]

    def revised(streamer, **kwargs):
        list(streamer)
        yield '<think>hi<|im_', False
        yield '<think>hi<|im_end|>', True

    monkeypatch.setattr(stream_metrics, 'render_updates', revised)
    events, _ = run(ScriptedModel(tokenizer, 'Ok'), streamDeltas=True)
    assert events[-1] == ('text', {'round': 0, 'text': '<think>hi'})


def test_delta_stream_restarts_after_tool_and_hides_protocol(tokenizer):
    model = ScriptedModel(tokenizer, 'Checking. ' + call('calculate_math', expression='2+2'), 'Four.')
    events, _ = run(model, tools=['math'], streamDeltas=True)
    assert [fields for name, fields in events if name == 'text'] == [
        {'round': 0, 'delta': 'Checking. '}, {'round': 1, 'delta': 'Four.'}]


def test_max_tokens_budget_up_to_64k_and_context_bound(tokenizer):
    for requested in (65536, 100000):
        wide = ScriptedModel(tokenizer, 'Ok')
        wide.config = SimpleNamespace(max_position_embeddings=131072)
        run(wide, maxTokens=requested)
        assert wide.options[0]['max_new_tokens'] == 65536
    narrow = ScriptedModel(tokenizer, 'Ok')
    run(narrow, maxTokens=65536)
    assert 0 < narrow.options[0]['max_new_tokens'] < 4096


def test_agent_search_calculate_prepare_note_and_answer(tokenizer):
    model = ScriptedModel(tokenizer, call('search_files', query='cost'),
                          call('calculate_math', expression='6*7'),
                          call('create_note', title='../Report', content='Total 42'), 'Total 42')
    events, stats = run(model, files=[{'name': 'a.txt', 'text': 'Cost 6 x 7\nConfidential other line'}],
                        tools=['files', 'math', 'notes'], temperature=.8)
    assert 'a.txt' in model.prompts[0] and 'Cost 6 x 7' not in model.prompts[0]
    assert 'Cost 6 x 7' in model.prompts[1]
    assert all('Confidential other line' not in prompt for prompt in model.prompts)
    assert '42' in model.prompts[2]
    tools = [item['tool'] for event, item in events if event == 'tool']
    assert [t['name'] for t in tools] == ['search_files', 'calculate_math', 'create_note']
    assert tools[-1]['result']['filename'] == 'Report.md'
    assert events[-1][1]['text'] == 'Total 42'
    assert all('<tool_call>' not in fields['text'] for event, fields in events if event == 'text')
    assert 0 < stats['tokens'] <= 2048
    assert model.options[-1]['max_new_tokens'] < model.options[0]['max_new_tokens']


def test_disabled_and_unknown_tools_never_run(tokenizer):
    model = ScriptedModel(tokenizer, call('calculate_math', expression='1+1'), 'Unavailable')
    events, _ = run(model, tools=['clock'])
    assert 'not enabled' in next(item['tool'] for name, item in events if name == 'tool')['error']
    with pytest.raises(ValueError, match='Enable Agent'):
        run(ScriptedModel(tokenizer, call('create_note', title='x', content='body')))
    with pytest.raises(KeyError):
        agent.execute('read_file', {'name': str(Path(__file__))}, {})


def test_fenced_json_requires_user_action_and_permission_recheck(tokenizer):
    example = ('```json\n{"name":"calculate_math","arguments":'
               '{"expression":{"type":"string","value":"137 * 29"}}}\n```')
    events, _ = run(ScriptedModel(tokenizer, example), tools=['math'])
    assert not any(name == 'tool' for name, _ in events)
    assert events[-1][0] == 'proposal'
    action = events[-1][1]['action']
    assert agent.approved_action(dict(tools=['math'], action=action))['result'] == {'result': 3973}
    with pytest.raises(ValueError):
        agent.approved_action(dict(tools=[], action=action))
    assert agent.proposal('Here is an example:\n' + example, agent.tool_schemas(['math'], {})) is None
    assert agent.proposal(example, agent.tool_schemas(['clock'], {})) is None


def test_file_bounds_and_plan():
    with pytest.raises(ValueError):
        agent.attachments([dict(name='f', text='a' * (agent.MAX_BYTES + 1))])
    with pytest.raises(ValueError):
        agent.attachments([dict(name='f', text='a')] * 2)
    files = agent.attachments([dict(name='f', text='字' * 4000)])
    result = agent.execute('read_file', dict(name='f', offset=1), files)
    assert len(result['text']) == 3000
    with pytest.raises(ValueError):
        agent.execute('update_plan', dict(steps='one', completed=2), {})
    assert agent.execute('update_plan', dict(steps='one\ntwo', completed=1), {})['steps'] == ['one', 'two']


def test_tool_loops_and_history_are_bounded(tokenizer):
    repeat = call('calculate_math', expression='2+2')
    with pytest.raises(ValueError, match='limit'):
        run(ScriptedModel(tokenizer, *([repeat] * 10)), tools=['math'])
    messages = agent.prompt_messages([dict(user='old ' * 1000, answer='outdated')], 'current', {}, ['math'], 1)
    messages.extend([dict(role='assistant', content='checking'), dict(role='tool', content='4')])
    _, remaining, _ = worker.encode_turn(tokenizer, messages, [], False, 256, 'cpu')
    assert remaining > 0
    assert [m['role'] for m in messages] == ['system', 'user', 'assistant', 'tool']
    assert messages[1]['content'] == 'current'
    with pytest.raises(ValueError, match='context'):
        worker.encode_turn(tokenizer, messages, [], False, 2, 'cpu')


def test_cancel_before_first_token_returns_without_another_tool_turn(tokenizer):
    cancelled = threading.Event()
    model = ScriptedModel(tokenizer)
    def generate(input_ids, streamer, **kwargs):
        streamer.put(input_ids)
        cancelled.set()
        streamer.put(torch.tensor([1]))
    model.generate = generate
    stats = worker.generate((model, tokenizer, 'cpu'), {'text': 'Hi'}, cancelled, lambda *a, **k: None)
    assert stats['tokens'] == 0


def test_nested_discovery_skips_archives_and_resume_pth(tmp_path):
    for path in ['out/sub/sft.pth', 'out/sub/sft_resume.pth', 'out/_archive/old.pth', 'out/.cache/t.pth']:
        dest = tmp_path / path
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.touch()
    assert list(discover_chat_weights(tmp_path).values()) == [str(tmp_path / 'out/sub/sft.pth')]


def test_worker_can_answer_with_stdin_open():
    # On Windows, a blocking background read used to stall loading NumPy DLLs
    # until stdin closed. Keep the pipe open until after the response.
    with subprocess.Popen([sys.executable, '-u', 'scripts/desktop_chat/worker.py'],
                          cwd=worker.ROOT, env=dict(os.environ, CUDA_VISIBLE_DEVICES='-1', PYTHONUTF8='1'),
                          stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, encoding='utf-8') as proc:
        proc.stdin.write('{"op":"models"}\n')
        proc.stdin.flush()
        timer = threading.Timer(15, proc.stdin.close)
        timer.start()
        try:
            result = json.loads(proc.stdout.readline())
            assert result['event'] == 'models' and not proc.stdin.closed
        finally:
            timer.cancel()
