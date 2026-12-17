from torch.utils.data import Dataset
import torch
import json
import os
import random
import bisect
import time
os.environ.setdefault("HF_HOME", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", ".cache", "huggingface"))
from datasets import concatenate_datasets, Features, Value
from scripts.data_loader.cache_budget import load_dataset_with_budget as load_dataset
from scripts.data_loader.cache_budget import (
    cache_files as dataset_cache_files,
    cache_paths_size,
    register_cache_use,
    reserve_cache_space,
)
from scripts.data_loader.compact_cache import features as compact_features, encode as encode_cache, decode as decode_cache, restore_labels
from scripts.data_loader.source_format import iter_source_rows, resolve_source
from scripts.data_loader.sequence_bucket import (
    bucket_token_budget,
    optimal_sequence_buckets,
    packing_preprocess_workers,
)
os.environ["TOKENIZERS_PARALLELISM"] = "false"

# TorchAO float8 scaled GEMMs require their reduction dimensions to be a
# multiple of 16.  During LM training the relevant dimension is commonly
# batch_size * sequence_length, so aligning sequence_length itself keeps every
# full or partial batch valid while adding at most 15 padding tokens per block.
_SEQUENCE_BUCKET_ALIGNMENT = 16


def _reserve_dataset_transform(samples, expected_bytes=None):
    """Pre-evict for a map output expected to be no larger than its input cache."""
    files = dataset_cache_files(samples)
    if files:
        size = cache_paths_size(files) if expected_bytes is None else int(expected_bytes)
        reserve_cache_space(size, protected=files)
    return files


def _lease_dataset_cache(samples):
    files = dataset_cache_files(samples)
    if files:
        register_cache_use(files)
    return files


def _packing_map_num_proc(requested, sample_count):
    """Resolve Hugging Face map workers without spawning for trivial inputs."""
    workers = packing_preprocess_workers(requested, sample_count)
    return workers if workers > 1 else None


def _print_packing_workers(name, num_proc):
    if os.environ.get('RANK', '0') in ('0', '-1'):
        print(
            f"[Packing Workers] {name}: tokenization_num_proc={num_proc or 1}",
            flush=True,
        )

def pre_processing_chat(conversations, add_system_ratio=0.2, rng=None):
    # tool use 数据完整保留不做处理
    if any(conv.get('tools') for conv in conversations): return conversations
    if add_system_ratio is None:
        add_system_ratio = float(os.environ.get("INSTINCT_ADD_SYSTEM_RATIO", 0.2))
    if add_system_ratio <= 0.0:
        return conversations

    SYSTEM_PROMPTS = [
        "你是一个知识丰富的AI，尽力为用户提供准确的信息。",
        "你是Instinct，一个小巧但有用的语言模型。",
        "你是一个专业的AI助手，请提供有价值的回答。",
        "你是Instinct，请尽力帮助用户解决问题。",
        "你是一个可靠的AI，请给出准确的回答。",
        "You are a helpful AI assistant.",
        "You are Instinct, a lightweight intelligent assistant.",
        "You are a friendly chatbot. Please answer the user's questions carefully.",
        "You are a knowledgeable AI. Try your best to provide accurate information.",
        "You are Instinct, a small but useful language model."
    ]
    # 概率性添加system
    rng = rng or random
    if conversations[0].get('role') != 'system':
        if rng.random() < add_system_ratio:
            return [{'role': 'system', 'content': rng.choice(SYSTEM_PROMPTS)}] + conversations
    return conversations

def post_processing_chat(prompt_content, empty_think_ratio=None, rng=None):
    # 以80%概率移除空思考标签；构建脚本可用显式参数或 INSTINCT_EMPTY_THINK_RATIO 覆盖
    # （SFT 数据构建需要 empty_think_ratio=0 时，spawn 的 map worker 也会继承该环境变量）。
    if empty_think_ratio is None:
        empty_think_ratio = float(os.environ.get("INSTINCT_EMPTY_THINK_RATIO", 0.2))
    else:
        empty_think_ratio = float(empty_think_ratio)
    rng = rng or random
    if '<think>\n\n</think>\n\n' in prompt_content and rng.random() > empty_think_ratio:
        prompt_content = prompt_content.replace('<think>\n\n</think>\n\n', '')
    return prompt_content


def _create_chat_prompt(tokenizer, conversations):
    """Render one chat without capturing a dataset instance in map workers."""
    messages = []
    tools = None
    for message in conversations:
        message = dict(message)
        if message.get('role') == 'system' and message.get('tools'):
            tools = (
                json.loads(message['tools'])
                if isinstance(message['tools'], str)
                else message['tools']
            )
        if message.get('tool_calls') and isinstance(message['tool_calls'], str):
            message['tool_calls'] = json.loads(message['tool_calls'])
        messages.append(message)
    return tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=False, tools=tools,
    )


def _generate_sft_labels(input_ids, bos_id, eos_id, max_length,
                         empty_think_ids=None, think_open_id=None,
                         think_close_id=None, tokenizer=None):
    labels = [-100] * len(input_ids)
    i = 0
    while i < len(input_ids):
        if input_ids[i:i + len(bos_id)] == bos_id:
            start = i + len(bos_id)
            end = start
            while end < len(input_ids):
                if input_ids[end:end + len(eos_id)] == eos_id:
                    break
                end += 1
            supervise_start = start
            if empty_think_ids:
                et_len = len(empty_think_ids)
                if input_ids[start:start + et_len] == empty_think_ids:
                    supervise_start = start + et_len
                elif (think_open_id is not None and think_close_id is not None
                      and start < end and input_ids[start] == think_open_id):
                    close_pos = None
                    for k in range(start + 1, end):
                        if input_ids[k] == think_close_id:
                            close_pos = k
                            break
                    if close_pos is not None and tokenizer is not None:
                        inner = tokenizer.decode(
                            input_ids[start + 1:close_pos], skip_special_tokens=False,
                        )
                        if not inner.strip():
                            raise ValueError(
                                "Malformed whitespace-only <think>...</think> block did not "
                                f"tokenize to empty_think_ids={empty_think_ids}: "
                                f"got {input_ids[start:min(close_pos + 2, end)]}"
                            )
            for j in range(supervise_start, min(end + len(eos_id), max_length)):
                labels[j] = input_ids[j]
            i = end + len(eos_id) if end < len(input_ids) else len(input_ids)
        else:
            i += 1
    return labels


def _tokenize_pretrain_batch(batch, tokenizer, max_length):
    # One FastTokenizer batch call avoids hundreds/thousands of Python-Rust
    # crossings per Arrow map batch. This matters in Windows inline streaming
    # mode, where process spawning is deliberately disabled to bound memory.
    encoded = tokenizer(
        [str(text) for text in batch['text']],
        add_special_tokens=False,
        max_length=max_length - 2,
        truncation=True,
        return_attention_mask=False,
        return_token_type_ids=False,
    )
    input_sequences = [
        [tokenizer.bos_token_id, *tokens, tokenizer.eos_token_id]
        for tokens in encoded.input_ids
    ]
    lengths = [len(tokens) for tokens in input_sequences]
    return {'input_ids': input_sequences, 'length': lengths}


def _tokenize_sft_batch(batch, indices, tokenizer, max_length, packing_seed,
                        bos_id, eos_id, discard_overlength=False,
                        empty_think_ratio=None, add_system_ratio=None,
                        empty_think_ids=None, think_open_id=None,
                        think_close_id=None):
    input_sequences, label_sequences, lengths = [], [], []
    for conversations, index in zip(batch['conversations'], indices):
        rng = random.Random(int(packing_seed) + int(index))
        conversations = pre_processing_chat(
            conversations, add_system_ratio=add_system_ratio, rng=rng,
        )
        prompt = _create_chat_prompt(tokenizer, conversations)
        prompt = post_processing_chat(
            prompt, empty_think_ratio=empty_think_ratio, rng=rng,
        )
        # Reading at most one token beyond the cap is enough to distinguish an
        # accepted example from an overlength one without materializing an
        # arbitrarily large token list.  Bucket packing drops the whole example
        # so code/math responses are never trained after silent truncation.
        input_ids = tokenizer(
            prompt,
            max_length=max_length + 1 if discard_overlength else max_length,
            truncation=True,
        ).input_ids
        if discard_overlength and len(input_ids) > max_length:
            continue
        input_sequences.append(input_ids)
        label_sequences.append(_generate_sft_labels(
            input_ids, bos_id, eos_id, max_length,
            empty_think_ids=empty_think_ids,
            think_open_id=think_open_id,
            think_close_id=think_close_id,
            tokenizer=tokenizer if empty_think_ids else None,
        ))
        lengths.append(len(input_ids))
    return {
        'input_ids': input_sequences,
        'labels': label_sequences,
        'length': lengths,
    }


def _tokenize_sft_compact_batch(*args, **kwargs):
    return encode_cache(_tokenize_sft_batch(*args, **kwargs), packed=False, sft=True)


def _best_fit_pack(input_sequences, label_sequences, max_length, pad_token_id,
                   max_docs_per_block=None):
    """Pack complete examples into fixed blocks without splitting an example.

    Best-fit decreasing keeps SFT conversations intact while filling blocks far
    more densely than ordered next-fit.  Every source sequence is at most one
    block long because callers preserve the previous per-example truncation.
    When ``max_docs_per_block`` is set, no block receives more than that many
    documents (keeping packed cuDNN Frost backward active at <= 48 docs/block).
    """
    if max_docs_per_block is not None and int(max_docs_per_block) < 1:
        raise ValueError("max_docs_per_block must be >= 1")
    doc_cap = int(max_docs_per_block) if max_docs_per_block is not None else None
    examples = sorted(
        zip(input_sequences, label_sequences), key=lambda pair: len(pair[0]), reverse=True
    )
    bins = []
    doc_counts = []
    # Sorted ``(remaining_capacity, stable_bin_id)`` pairs support O(log n)
    # selection of the tightest block that can hold the next example.
    remaining = []
    for input_ids, labels in examples:
        length = len(input_ids)
        if length == 0:
            continue
        pos = bisect.bisect_left(remaining, (length, -1))
        if pos == len(remaining):
            bin_id = len(bins)
            bins.append([list(input_ids), list(labels), [0] * length])
            doc_counts.append(1)
            if doc_cap is None or doc_cap > 1:
                bisect.insort(remaining, (max_length - length, bin_id))
        else:
            capacity, bin_id = remaining.pop(pos)
            sequence_id = bins[bin_id][2][-1] + 1
            # Shifted causal-LM loss would otherwise train the final token of
            # the previous example to predict this example's first token.
            labels = list(labels)
            labels[0] = -100
            bins[bin_id][0].extend(input_ids)
            bins[bin_id][1].extend(labels)
            bins[bin_id][2].extend([sequence_id] * length)
            doc_counts[bin_id] += 1
            if doc_cap is None or doc_counts[bin_id] < doc_cap:
                bisect.insort(remaining, (capacity - length, bin_id))

    packed_inputs, packed_labels, packed_sequence_ids = [], [], []
    valid_tokens, train_tokens = [], []
    for input_ids, labels, sequence_ids in bins:
        valid = len(input_ids)
        pad = max_length - valid
        packed_inputs.append(input_ids + [pad_token_id] * pad)
        packed_labels.append(labels + [-100] * pad)
        # Padding is its own segment.  This keeps it isolated without ever
        # creating a fully-masked attention row (padding tokens can attend one
        # another, while real examples cannot attend padding).
        packed_sequence_ids.append(sequence_ids + [-1] * pad)
        valid_tokens.append(valid)
        train_tokens.append(sum(label != -100 for label in labels))
    return {
        'input_ids': packed_inputs,
        'labels': packed_labels,
        'sequence_ids': packed_sequence_ids,
        'valid_tokens': valid_tokens,
        'train_tokens': train_tokens,
        'block_length': [max_length] * len(packed_inputs),
    }


def _load_source(samples_path, *, features=None, num_proc=None):
    """Load a JSONL or parquet dataset through ``datasets``.

    ``features`` is only applied to JSONL: there it forces one uniform struct
    for every row, while parquet already carries a fixed schema and casting it
    would drop any extra message field the compiled file preserved.
    """
    source = resolve_source(samples_path)
    if source.is_parquet:
        return load_dataset(
            source.builder, data_files=source.data_files, split='train',
            num_proc=num_proc,
        )
    return load_dataset(
        source.builder, data_files=source.data_files, split='train',
        features=features, num_proc=num_proc,
    )


def _message_struct(shape):
    """Return the message struct of a conversations column, or None.

    A chat column is ``List(Struct{role, content, ...})``. Which of the two
    spellings reaches this check depends on the ``datasets`` version: the JSON
    loader may still report the template it was handed, a plain
    ``[{"role": Value, "content": Value}]`` list, for the very same shape. Both
    are accepted; a column that is a single bare struct is not a chat column and
    is what the caller rejects.
    """
    inner = getattr(shape, 'feature', None)
    if isinstance(inner, dict):
        return inner
    if isinstance(shape, list) and shape and isinstance(shape[0], dict):
        return shape[0]
    return None


def _require_message_lists(samples, columns):
    """Reject a compiled file that cannot hold chat rows under these columns."""
    features = getattr(samples, 'features', None)
    for name in columns:
        shape = features.get(name) if features is not None else None
        inner = _message_struct(shape)
        if inner is not None and 'role' in inner and 'content' in inner:
            continue
        raise ValueError(
            f"column {name!r} must be a list of {{role, content}} messages, found "
            f"{shape!r}; was this file compiled with the SFT/DPO preset? "
            "(a parquet chat corpus needs list<struct<role, content>>; recompile it with the same "
            "preset the loader expects, or point the trainer at the source JSONL)"
        )


def _require_agent_rows(rows, path):
    """Agent RL needs ``conversations`` as message dicts on every row."""
    for row in rows:
        conversations = row.get('conversations')
        if not isinstance(conversations, list):
            raise ValueError(
                f"{path}: every row needs a 'conversations' list; was this file "
                "compiled with the agent preset?"
            )
        if conversations and (
            not isinstance(conversations[0], dict)
            or not {'role', 'content'} <= set(conversations[0])
        ):
            raise ValueError(
                f"{path}: 'conversations' must be a list of {{role, content}} "
                "messages; was this file compiled with the agent preset?"
            )
        return


def _print_packing_stats(name, raw_count, samples, bucket_ranges):
    # torchrun gives every worker the same stdout destination.  Emit the plan
    # once from rank 0 so multi-GPU logs remain readable.
    if os.environ.get('RANK', '0') not in ('0', '-1'):
        return
    valid = sum(samples['valid_tokens']) if len(samples) else 0
    train = sum(samples['train_tokens']) if len(samples) else 0
    capacity = max(sum(samples['block_length']), 1)
    max_lengths = [int(item['max_length']) for item in bucket_ranges]
    print(
        f"[Packing Plan] {name}: bucket_count={len(bucket_ranges)}, "
        f"max_seq_len={max_lengths}",
        flush=True,
    )
    for number, item in enumerate(bucket_ranges, start=1):
        start, end = int(item['start']), int(item['end'])
        bucket_valid = sum(samples['valid_tokens'][start:end])
        bucket_capacity = max(
            int(item['blocks']) * int(item['max_length']), 1,
        )
        print(
            f"[Packing Bucket] {name} {number}/{len(bucket_ranges)}: "
            f"max_seq_len={int(item['max_length'])}, "
            f"raw_samples={int(item['raw_samples'])}, "
            f"packed_blocks={int(item['blocks'])}, "
            f"fill={100.0 * bucket_valid / bucket_capacity:.2f}%",
            flush=True,
        )
    bucket_text = ', '.join(
        f"{item['max_length']}t/{item['blocks']} blocks" for item in bucket_ranges
    )
    print(
        f"[Packing] {name}: raw_samples={raw_count}, blocks={len(samples)}, "
        f"fill={100.0 * valid / capacity:.2f}%, train_tokens={train:,}, "
        f"buckets=[{bucket_text}], cache={getattr(samples, 'cache_files', [])}",
        flush=True,
    )

def _pack_tokenized_buckets(samples, lengths, seq_bucket, packing_batch_size,
                            pad_token_id, features, name, packing_num_proc=1,
                            bucket_gpu_memory_gb=16.0, packing_seed=42,
                            bucket_token_budget_override=None,
                            max_docs_per_block=None):
    """Partition tokenized rows globally, then pack each length bucket."""
    dp_started = time.perf_counter()
    if os.environ.get('RANK', '0') in ('0', '-1'):
        print(
            f"[Packing DP] {name}: starting, samples={len(lengths)}, "
            f"requested_buckets={int(seq_bucket)}, cost_model=wall_time_bfd_v2",
            flush=True,
        )
    sorted_indices, buckets = optimal_sequence_buckets(
        lengths, seq_bucket, alignment=_SEQUENCE_BUCKET_ALIGNMENT,
        token_budget=(
            int(bucket_token_budget_override)
            if bucket_token_budget_override is not None
            else bucket_token_budget(bucket_gpu_memory_gb)
        ),
    )
    if os.environ.get('RANK', '0') in ('0', '-1'):
        estimated_seconds = sum(bucket.estimated_cost for bucket in buckets)
        print(
            f"[Packing DP] {name}: completed, samples={len(lengths)}, "
            f"buckets={len(buckets)}, elapsed={time.perf_counter() - dp_started:.2f}s, "
            f"estimated_epoch_time={estimated_seconds / 60:.2f}min",
            flush=True,
        )
        for number, bucket in enumerate(buckets, start=1):
            print(
                f"[Packing DP Bucket] {name} {number}/{len(buckets)}: "
                f"max_seq_len={bucket.max_length}, "
                f"estimated_blocks={bucket.estimated_blocks}, "
                f"batch_size={bucket.batch_size}, "
                f"estimated_time={bucket.estimated_cost / 60:.2f}min",
                flush=True,
            )
    packed_parts, bucket_ranges = [], []
    token_cache_bytes = cache_paths_size(dataset_cache_files(samples))
    offset = 0
    for bucket in buckets:
        source_indices = list(sorted_indices[bucket.start:bucket.end])
        # The time model assumes well-mixed BFD blocks. Keeping global length
        # order would make each map chunk nearly homogeneous and prevent short
        # examples from filling the slack left by longer examples.
        random.Random(
            int(packing_seed) + int(bucket.max_length)
        ).shuffle(source_indices)
        source = samples.select(source_indices)
        block_length = bucket.max_length

        def pack_batch(batch):
            packed = _best_fit_pack(
                batch['input_ids'], restore_labels(batch), block_length, pad_token_id,
                max_docs_per_block=max_docs_per_block,
            )
            return encode_cache(packed, packed=True, sft='loss_mask' in features)

        expected_part_bytes = token_cache_bytes * len(source) / max(len(samples), 1)
        _reserve_dataset_transform(source, expected_part_bytes)
        part = source.map(
            pack_batch,
            batched=True,
            batch_size=max(1, int(packing_batch_size)),
            num_proc=_packing_map_num_proc(packing_num_proc, len(source)),
            remove_columns=source.column_names,
            features=features,
            desc=f'Packing {name} bucket at {block_length} tokens',
        )
        _lease_dataset_cache(part)
        packed_parts.append(part)
        bucket_ranges.append({
            'start': offset,
            'end': offset + len(part),
            'max_length': block_length,
            'blocks': len(part),
            'raw_samples': len(source_indices),
            'estimated_cost': bucket.estimated_cost,
            'estimated_blocks': bucket.estimated_blocks,
        })
        offset += len(part)
    packed = packed_parts[0] if len(packed_parts) == 1 else concatenate_datasets(packed_parts)
    return packed, bucket_ranges


class PretrainDataset(Dataset):
    def __init__(self, data_path, tokenizer, max_length=512, packing=False,
                 packing_batch_size=1000, packing_mode='fixed', seq_bucket=2,
                 packing_num_proc=1, bucket_gpu_memory_gb=16.0,
                 sample_indices=None, byte_range=None, source_fingerprint=None,
                 bucket_token_budget_override=None):
        super().__init__()
        self.tokenizer = tokenizer
        self.max_length = max_length
        if packing:
            from scripts.data_loader.managed_cache import load_managed
            managed = load_managed('pretrain', dict(
                data_path=data_path, tokenizer=tokenizer, max_length=max_length,
                packing=packing, packing_batch_size=packing_batch_size,
                packing_mode=packing_mode, seq_bucket=seq_bucket,
                packing_num_proc=packing_num_proc, bucket_gpu_memory_gb=bucket_gpu_memory_gb,
                sample_indices=sample_indices, byte_range=byte_range,
                source_fingerprint=source_fingerprint,
                bucket_token_budget_override=bucket_token_budget_override))
            if managed is not None:
                self.samples, metadata = managed
                self.__dict__.update(metadata)
                _print_packing_stats('pretrain', self.raw_sample_count, self.samples, self.bucket_ranges)
                return
        if byte_range is not None:
            raise RuntimeError(
                'byte_range requires managed preprocessing; set '
                'INSTINCT_MANAGED_DATA_CACHE=1'
            )
        load_num_proc = _packing_map_num_proc(packing_num_proc, None)
        _print_packing_workers('pretrain load', load_num_proc)
        self.samples = _load_source(data_path, num_proc=load_num_proc)
        self.full_raw_sample_count = len(self.samples)
        if sample_indices is not None:
            self.samples = self.samples.select([int(index) for index in sample_indices])
        self.raw_sample_count = len(self.samples)
        self.bucket_ranges = []
        self.packing_mode = packing_mode if packing else None
        if packing:
            if packing_mode not in ('fixed', 'bucket'):
                raise ValueError("packing_mode must be 'fixed' or 'bucket'")
            raw_count = self.raw_sample_count
            pad_token_id = tokenizer.pad_token_id

            if packing_mode == 'bucket':
                from scripts.data_loader.managed_cache import release_intermediate
                raw_cache_files = self.samples.cache_files
                tokenization_num_proc = _packing_map_num_proc(
                    packing_num_proc, len(self.samples),
                )
                _print_packing_workers('pretrain', tokenization_num_proc)
                _reserve_dataset_transform(self.samples)
                self.samples = self.samples.map(
                    _tokenize_pretrain_batch,
                    batched=True,
                    batch_size=max(1, int(packing_batch_size)),
                    num_proc=tokenization_num_proc,
                    fn_kwargs={
                        'tokenizer': tokenizer,
                        'max_length': max_length,
                    },
                    remove_columns=self.samples.column_names,
                    features=compact_features(tokenizer, packed=False, sft=False),
                    desc='Tokenizing pretrain for sequence buckets',
                )
                _lease_dataset_cache(self.samples)
                release_intermediate(raw_cache_files)
                token_cache_files = self.samples.cache_files
                self.samples, self.bucket_ranges = _pack_tokenized_buckets(
                    self.samples, self.samples['length'], seq_bucket,
                    packing_batch_size, pad_token_id, compact_features(tokenizer, packed=True, sft=False), 'pretrain',
                    packing_num_proc, bucket_gpu_memory_gb,
                    bucket_token_budget_override=bucket_token_budget_override,
                )
                release_intermediate(token_cache_files)
            else:
                from scripts.data_loader.managed_cache import release_intermediate
                raw_cache_files = self.samples.cache_files
                tokenization_num_proc = _packing_map_num_proc(
                    packing_num_proc, len(self.samples),
                )
                _print_packing_workers('pretrain fixed', tokenization_num_proc)

                def tokenize_and_pack(batch):
                    tokenized = _tokenize_pretrain_batch(
                        batch, tokenizer, max_length,
                    )
                    packed = _best_fit_pack(
                        tokenized['input_ids'], tokenized['input_ids'], max_length, pad_token_id
                    )
                    return encode_cache(packed, packed=True, sft=False)

                _reserve_dataset_transform(self.samples)
                self.samples = self.samples.map(
                    tokenize_and_pack,
                    batched=True,
                    batch_size=max(1, int(packing_batch_size)),
                    num_proc=tokenization_num_proc,
                    remove_columns=self.samples.column_names,
                    features=compact_features(tokenizer, packed=True, sft=False),
                    desc=f'Packing pretrain into {max_length}-token blocks',
                )
                _lease_dataset_cache(self.samples)
                release_intermediate(raw_cache_files)
                self.bucket_ranges = [{
                    'start': 0, 'end': len(self.samples), 'max_length': max_length,
                    'blocks': len(self.samples), 'raw_samples': raw_count,
                }]
            _print_packing_stats('pretrain', raw_count, self.samples, self.bucket_ranges)

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        sample = decode_cache(self.samples[index])
        if 'input_ids' in sample:
            input_ids = torch.tensor(sample['input_ids'], dtype=torch.long)
            labels = input_ids.clone()
            labels[input_ids == self.tokenizer.pad_token_id] = -100
            sequence_ids = torch.tensor(sample['sequence_ids'], dtype=torch.long)
            # _best_fit_pack masks every non-first example boundary.  Pretrain
            # reconstructs labels to keep its Arrow cache small, so restore the
            # same mask here.
            boundaries = sequence_ids[1:] != sequence_ids[:-1]
            real_boundaries = boundaries & (sequence_ids[1:] >= 0)
            labels[1:][real_boundaries] = -100
            return input_ids, labels, sequence_ids
        tokens = self.tokenizer(str(sample['text']), add_special_tokens=False, max_length=self.max_length - 2, truncation=True).input_ids
        tokens = [self.tokenizer.bos_token_id] + tokens + [self.tokenizer.eos_token_id]
        input_ids = tokens + [self.tokenizer.pad_token_id] * (self.max_length - len(tokens))
        input_ids = torch.tensor(input_ids, dtype=torch.long)
        labels = input_ids.clone()
        labels[input_ids == self.tokenizer.pad_token_id] = -100
        return input_ids, labels


class SFTDataset(Dataset):
    def __init__(self, jsonl_path, tokenizer, max_length=1024, packing=False,
                 packing_batch_size=1000, packing_seed=42, packing_mode='fixed',
                 seq_bucket=2, packing_num_proc=1, bucket_gpu_memory_gb=16.0,
                 sample_indices=None, bucket_token_budget_override=None,
                 empty_think_ratio=None, mask_empty_think=False,
                 add_system_ratio=None, discard_overlength=None,
                 max_docs_per_block=None):
        super().__init__()
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.bos_id = tokenizer(f'{tokenizer.bos_token}assistant\n', add_special_tokens=False).input_ids
        self.eos_id = tokenizer(f'{tokenizer.eos_token}\n', add_special_tokens=False).input_ids
        eff_empty_think_ratio = (
            float(os.environ.get("INSTINCT_EMPTY_THINK_RATIO", 0.2))
            if empty_think_ratio is None else float(empty_think_ratio)
        )
        eff_add_system_ratio = (
            float(os.environ.get("INSTINCT_ADD_SYSTEM_RATIO", 0.2))
            if add_system_ratio is None else float(add_system_ratio)
        )
        eff_mask_empty_think = bool(mask_empty_think)
        eff_discard_overlength = (
            (packing_mode == 'bucket') if discard_overlength is None else bool(discard_overlength)
        )
        eff_max_docs = int(max_docs_per_block) if max_docs_per_block is not None else None
        if eff_max_docs is not None and eff_max_docs < 1:
            raise ValueError("max_docs_per_block must be >= 1")
        self.empty_think_ratio = eff_empty_think_ratio
        self.mask_empty_think = eff_mask_empty_think
        self.add_system_ratio = eff_add_system_ratio
        self.max_docs_per_block = eff_max_docs
        self.empty_think_ids = (
            tokenizer('<think>\n\n</think>\n\n', add_special_tokens=False).input_ids
            if eff_mask_empty_think else None
        )
        think_open_ids = tokenizer('<think>', add_special_tokens=False).input_ids if eff_mask_empty_think else []
        think_close_ids = tokenizer('</think>', add_special_tokens=False).input_ids if eff_mask_empty_think else []
        self.think_open_id = think_open_ids[0] if len(think_open_ids) == 1 else None
        self.think_close_id = think_close_ids[0] if len(think_close_ids) == 1 else None
        if packing:
            from scripts.data_loader.managed_cache import load_managed
            managed = load_managed('sft', dict(
                jsonl_path=jsonl_path, tokenizer=tokenizer, max_length=max_length,
                packing=packing, packing_batch_size=packing_batch_size, packing_seed=packing_seed,
                packing_mode=packing_mode, seq_bucket=seq_bucket,
                packing_num_proc=packing_num_proc, bucket_gpu_memory_gb=bucket_gpu_memory_gb,
                sample_indices=sample_indices,
                bucket_token_budget_override=bucket_token_budget_override,
                empty_think_ratio=eff_empty_think_ratio,
                mask_empty_think=eff_mask_empty_think,
                add_system_ratio=eff_add_system_ratio,
                discard_overlength=eff_discard_overlength,
                max_docs_per_block=eff_max_docs))
            if managed is not None:
                self.samples, metadata = managed
                self.__dict__.update(metadata)
                _print_packing_stats('sft', self.raw_sample_count - self.discarded_long_sample_count,
                                     self.samples, self.bucket_ranges)
                return
        features = Features({'conversations': [{'role': Value('string'), 'content': Value('string'), 'reasoning_content': Value('string'), 'tools': Value('string'), 'tool_calls': Value('string')}]})
        load_num_proc = _packing_map_num_proc(packing_num_proc, None)
        _print_packing_workers('SFT load', load_num_proc)
        self.samples = _load_source(jsonl_path, features=features, num_proc=load_num_proc)
        _require_message_lists(self.samples, ('conversations',))
        self.full_raw_sample_count = len(self.samples)
        if sample_indices is not None:
            self.samples = self.samples.select([int(index) for index in sample_indices])
        self.raw_sample_count = len(self.samples)
        self.discarded_long_sample_count = 0
        self.bucket_ranges = []
        self.packing_mode = packing_mode if packing else None
        self.bos_id = tokenizer(f'{tokenizer.bos_token}assistant\n', add_special_tokens=False).input_ids
        self.eos_id = tokenizer(f'{tokenizer.eos_token}\n', add_special_tokens=False).input_ids
        if packing:
            if packing_mode not in ('fixed', 'bucket'):
                raise ValueError("packing_mode must be 'fixed' or 'bucket'")
            raw_count = self.raw_sample_count
            packing_raw_count = raw_count
            pad_token_id = tokenizer.pad_token_id

            if packing_mode == 'bucket':
                from scripts.data_loader.managed_cache import release_intermediate
                raw_cache_files = self.samples.cache_files
                tokenization_num_proc = _packing_map_num_proc(
                    packing_num_proc, len(self.samples),
                )
                _print_packing_workers('SFT', tokenization_num_proc)
                _reserve_dataset_transform(self.samples)
                self.samples = self.samples.map(
                    _tokenize_sft_compact_batch,
                    batched=True,
                    with_indices=True,
                    batch_size=max(1, int(packing_batch_size)),
                    num_proc=tokenization_num_proc,
                    fn_kwargs={
                        'tokenizer': tokenizer,
                        'max_length': max_length,
                        'packing_seed': packing_seed,
                        'bos_id': self.bos_id,
                        'eos_id': self.eos_id,
                        'discard_overlength': eff_discard_overlength,
                        'empty_think_ratio': eff_empty_think_ratio,
                        'add_system_ratio': eff_add_system_ratio,
                        'empty_think_ids': self.empty_think_ids,
                        'think_open_id': self.think_open_id,
                        'think_close_id': self.think_close_id,
                    },
                    remove_columns=self.samples.column_names,
                    features=compact_features(tokenizer, packed=False, sft=True),
                    desc='Tokenizing SFT for sequence buckets',
                )
                _lease_dataset_cache(self.samples)
                release_intermediate(raw_cache_files)
                self.discarded_long_sample_count = raw_count - len(self.samples)
                packing_raw_count = len(self.samples)
                if os.environ.get('RANK', '0') in ('0', '-1'):
                    print(
                        f"[Length Filter] SFT: kept={len(self.samples)}, "
                        f"discarded={self.discarded_long_sample_count}, "
                        f"max_seq_len={max_length}",
                        flush=True,
                    )
                if not len(self.samples):
                    raise ValueError(
                        f"All SFT samples exceed max_seq_len={max_length}"
                    )
                token_cache_files = self.samples.cache_files
                self.samples, self.bucket_ranges = _pack_tokenized_buckets(
                    self.samples, self.samples['length'], seq_bucket,
                    packing_batch_size, pad_token_id, compact_features(tokenizer, packed=True, sft=True), 'SFT',
                    packing_num_proc, bucket_gpu_memory_gb, packing_seed,
                    bucket_token_budget_override=bucket_token_budget_override,
                    max_docs_per_block=eff_max_docs,
                )
                release_intermediate(token_cache_files)
            else:
                from scripts.data_loader.managed_cache import release_intermediate
                raw_cache_files = self.samples.cache_files
                tokenization_num_proc = _packing_map_num_proc(
                    packing_num_proc, len(self.samples),
                )
                _print_packing_workers('SFT fixed', tokenization_num_proc)

                def tokenize_and_pack(batch, indices):
                    tokenized = _tokenize_sft_batch(
                        batch, indices, tokenizer, max_length, packing_seed,
                        self.bos_id, self.eos_id,
                        discard_overlength=eff_discard_overlength,
                        empty_think_ratio=eff_empty_think_ratio,
                        add_system_ratio=eff_add_system_ratio,
                        empty_think_ids=self.empty_think_ids,
                        think_open_id=self.think_open_id,
                        think_close_id=self.think_close_id,
                    )
                    return encode_cache(_best_fit_pack(
                        tokenized['input_ids'], tokenized['labels'], max_length, pad_token_id,
                        max_docs_per_block=eff_max_docs,
                    ), packed=True, sft=True)

                _reserve_dataset_transform(self.samples)
                self.samples = self.samples.map(
                    tokenize_and_pack,
                    batched=True,
                    with_indices=True,
                    batch_size=max(1, int(packing_batch_size)),
                    num_proc=tokenization_num_proc,
                    remove_columns=self.samples.column_names,
                    features=compact_features(tokenizer, packed=True, sft=True),
                    desc=f'Packing SFT into {max_length}-token blocks',
                )
                _lease_dataset_cache(self.samples)
                release_intermediate(raw_cache_files)
                kept_docs = sum(len(seg) for seg in self.samples['segment_lengths']) if len(self.samples) else 0
                self.discarded_long_sample_count = max(0, raw_count - kept_docs)
                packing_raw_count = kept_docs
                self.bucket_ranges = [{
                    'start': 0, 'end': len(self.samples), 'max_length': max_length,
                    'blocks': len(self.samples), 'raw_samples': kept_docs,
                }]
            _print_packing_stats(
                'sft', packing_raw_count, self.samples, self.bucket_ranges,
            )

    def __len__(self):
        return len(self.samples)

    def create_chat_prompt(self, conversations):
        return _create_chat_prompt(self.tokenizer, conversations)

    def generate_labels(self, input_ids):
        return _generate_sft_labels(
            input_ids, self.bos_id, self.eos_id, self.max_length,
        )

    def __getitem__(self, index):
        sample = decode_cache(self.samples[index])
        if 'input_ids' in sample:
            return (
                torch.tensor(sample['input_ids'], dtype=torch.long),
                torch.tensor(sample['labels'], dtype=torch.long),
                torch.tensor(sample['sequence_ids'], dtype=torch.long),
            )
        conversations = pre_processing_chat(sample['conversations'])
        prompt = self.create_chat_prompt(conversations)
        prompt = post_processing_chat(prompt)
        input_ids = self.tokenizer(prompt).input_ids[:self.max_length]
        input_ids += [self.tokenizer.pad_token_id] * (self.max_length - len(input_ids))
        labels = self.generate_labels(input_ids)
        # # === 调试打印 ===
        # print(f"\n--- Sample {index} ---")
        # for i, (x, y) in enumerate(zip(input_ids[:-1], labels[1:])):
        #     print(f"{i:3d}: X={self.tokenizer.decode([x])!r:16s} ---> Y={self.tokenizer.decode([input_ids[i+1]])!r:16s} label={y}")
        # # ================
        return torch.tensor(input_ids, dtype=torch.long), torch.tensor(labels, dtype=torch.long)


class DPODataset(Dataset):
    def __init__(self, file_path, tokenizer, max_length=4096):
        super().__init__()
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.padding = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0
        self.bos_id = tokenizer(f'{tokenizer.bos_token}assistant\n', add_special_tokens=False).input_ids
        self.eos_id = tokenizer(f'{tokenizer.eos_token}\n', add_special_tokens=False).input_ids
        self.samples = _load_source(file_path)
        _require_message_lists(self.samples, ('chosen', 'rejected'))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        sample = self.samples[index]
        chosen = sample['chosen']  # 是一个 list，里面包含若干 {role, content}
        rejected = sample['rejected']  # 同上
        chosen_prompt = self.tokenizer.apply_chat_template(
            chosen, tokenize=False, add_generation_prompt=False
        )
        chosen_prompt = post_processing_chat(chosen_prompt)

        rejected_prompt = self.tokenizer.apply_chat_template(
            rejected, tokenize=False, add_generation_prompt=False
        )
        rejected_prompt = post_processing_chat(rejected_prompt)
        chosen_encoding = self.tokenizer(
            chosen_prompt, truncation=True, max_length=self.max_length, padding='max_length'
        )
        rejected_encoding = self.tokenizer(
            rejected_prompt, truncation=True, max_length=self.max_length, padding='max_length'
        )

        chosen_input_ids = chosen_encoding['input_ids']
        chosen_loss_mask = self.generate_loss_mask(chosen_input_ids)

        rejected_input_ids = rejected_encoding['input_ids']
        rejected_loss_mask = self.generate_loss_mask(rejected_input_ids)
        x_chosen = torch.tensor(chosen_input_ids[:-1], dtype=torch.long)
        y_chosen = torch.tensor(chosen_input_ids[1:], dtype=torch.long)
        mask_chosen = torch.tensor(chosen_loss_mask[1:], dtype=torch.long)
        x_rejected = torch.tensor(rejected_input_ids[:-1], dtype=torch.long)
        y_rejected = torch.tensor(rejected_input_ids[1:], dtype=torch.long)
        mask_rejected = torch.tensor(rejected_loss_mask[1:], dtype=torch.long)

        return {
            'x_chosen': x_chosen,
            'y_chosen': y_chosen,
            'mask_chosen': mask_chosen,
            'x_rejected': x_rejected,
            'y_rejected': y_rejected,
            'mask_rejected': mask_rejected
        }

    def generate_loss_mask(self, input_ids):
        loss_mask = [0] * len(input_ids)
        i = 0
        while i < len(input_ids):
            if input_ids[i:i + len(self.bos_id)] == self.bos_id:
                start = i + len(self.bos_id)
                end = start
                while end < len(input_ids):
                    if input_ids[end:end + len(self.eos_id)] == self.eos_id:
                        break
                    end += 1
                for j in range(start, min(end + len(self.eos_id), self.max_length)):
                    loss_mask[j] = 1
                i = end + len(self.eos_id) if end < len(input_ids) else len(input_ids)
            else:
                i += 1
        return loss_mask


class RLAIFDataset(Dataset):
    def __init__(self, jsonl_path, tokenizer, max_length=1024, thinking_ratio=0.5):
        super().__init__()
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.thinking_ratio = thinking_ratio  # 按概率开启 thinking
        self.samples = _load_source(jsonl_path)
        _require_message_lists(self.samples, ('conversations',))
        self.bos_id = tokenizer(f'{tokenizer.bos_token}assistant', add_special_tokens=False).input_ids
        self.eos_id = tokenizer(f'{tokenizer.eos_token}', add_special_tokens=False).input_ids

    def __len__(self):
        return len(self.samples)

    def create_chat_prompt(self, conversations):
        conversations = pre_processing_chat(conversations)
        use_thinking = random.random() < self.thinking_ratio
        return self.tokenizer.apply_chat_template(
            conversations[:-1],
            tokenize=False,
            open_thinking=use_thinking,
            add_generation_prompt=True
        )
    def __getitem__(self, index):
        sample = self.samples[index]
        prompt = self.create_chat_prompt(sample['conversations'])

        return {
            'prompt': prompt,
            'answer': ""
        }

class AgentRLDataset(Dataset):
    def __init__(self, jsonl_path, tokenizer, max_length=1024):
        super().__init__()
        self.tokenizer = tokenizer
        self.max_length = max_length
        # Rows stay in memory: the RL loop needs ``gt`` as a Python list, and a
        # dataset object would round-trip it through Arrow on every access.
        self.samples = list(iter_source_rows(jsonl_path))
        _require_agent_rows(self.samples, jsonl_path)

    def __len__(self):
        return len(self.samples)

    def parse_conversations(self, conversations):
        messages = []
        tools = None
        for message in conversations:
            message = dict(message)
            if message.get("role") == "system" and message.get("tools"):
                tools = json.loads(message["tools"]) if isinstance(message["tools"], str) else message["tools"]
            messages.append(message)
        return messages[:-1], tools

    def __getitem__(self, index):
        sample = self.samples[index]
        messages, tools = self.parse_conversations(sample['conversations'])
        return {'messages': messages, 'tools': tools, 'gt': sample['gt']}


if __name__ == "__main__":
    pass
