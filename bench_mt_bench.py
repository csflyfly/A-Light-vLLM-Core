import argparse
import hashlib
import json
import os
import random
from time import time


METHODS = ("baseline", "eagle3")


def parse_args():
    parser = argparse.ArgumentParser(
        description="Benchmark nano-vLLM speculative decoding on MT-Bench."
    )
    parser.add_argument(
        "--method",
        choices=METHODS,
        default="eagle3",
    )
    parser.add_argument(
        "--model-dir",
        required=True,
        help="Target model directory.",
    )
    parser.add_argument(
        "--eagle3-dir",
        "--eagle-dir",
        dest="eagle3_dir",
        help="EAGLE3 checkpoint directory.",
    )
    parser.add_argument(
        "--dataset-path",
        default="data/mt_bench/question.jsonl",
        help="MT-Bench question.jsonl.",
    )
    parser.add_argument("--num-prompts", type=int, default=80)
    parser.add_argument("--output-len", type=int, default=256)
    parser.add_argument("--num-spec-tokens", type=int, default=2)
    parser.add_argument("--tp", type=int, default=1)
    parser.add_argument("--enforce-eager", action="store_true")
    parser.add_argument("--max-model-len", type=int, default=4096)
    parser.add_argument("--max-num-seqs", type=int)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.9)
    parser.add_argument("--temp", type=float, default=0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--disable-shuffle", action="store_true")
    parser.add_argument("--print-output", action="store_true")
    return parser.parse_args()


def expand_directory(path, option):
    if path is None:
        return None
    path = os.path.abspath(os.path.expanduser(path))
    if not os.path.isdir(path):
        raise ValueError(f"{option} must be an existing directory: {path}")
    return path


def validate_args(args):
    args.model_dir = expand_directory(args.model_dir, "--model-dir")
    args.eagle3_dir = expand_directory(args.eagle3_dir, "--eagle3-dir")
    args.dataset_path = os.path.abspath(os.path.expanduser(args.dataset_path))

    if args.method == "eagle3" and args.eagle3_dir is None:
        raise ValueError("--eagle3-dir is required for eagle3")
    if not os.path.isfile(args.dataset_path):
        raise ValueError(f"MT-Bench dataset not found: {args.dataset_path}")

    positive = {
        "--num-prompts": args.num_prompts,
        "--output-len": args.output_len,
        "--num-spec-tokens": args.num_spec_tokens,
        "--tp": args.tp,
        "--max-model-len": args.max_model_len,
    }
    if args.max_num_seqs is not None:
        positive["--max-num-seqs"] = args.max_num_seqs
    for option, value in positive.items():
        if value <= 0:
            raise ValueError(f"{option} must be > 0")

    if not 0 < args.gpu_memory_utilization <= 1:
        raise ValueError("--gpu-memory-utilization must be in (0, 1]")
    if args.method != "baseline" and args.temp > 1e-10:
        raise ValueError("nano-vLLM speculative decoding requires --temp 0")


def load_mt_bench_prompts(path, num_prompts, seed=0, disable_shuffle=False):
    prompts = []
    with open(path, encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            if not line.strip():
                continue
            question = json.loads(line)
            turns = question.get("turns")
            if not isinstance(turns, list) or not turns or not isinstance(turns[0], str):
                raise ValueError(
                    f"{path}:{line_number} must contain a non-empty turns list"
                )
            prompts.append(turns[0])

    if not prompts:
        raise ValueError(f"MT-Bench dataset is empty: {path}")
    if not disable_shuffle:
        random.Random(seed).shuffle(prompts)

    # Match vLLM's default dataset behavior when num_prompts exceeds the dataset.
    return [prompts[index % len(prompts)] for index in range(num_prompts)]


def encode_prompts(tokenizer, prompts):
    prompt_token_ids = []
    for prompt in prompts:
        if getattr(tokenizer, "chat_template", None):
            prompt = tokenizer.apply_chat_template(
                [{"role": "user", "content": prompt}],
                tokenize=False,
                add_generation_prompt=True,
            )
        prompt_token_ids.append(
            tokenizer.encode(prompt, add_special_tokens=False)
        )
    return prompt_token_ids


def build_speculative_config(args):
    if args.method == "baseline":
        return None
    return {
        "model": args.eagle3_dir,
        "num_speculative_tokens": args.num_spec_tokens,
        "draft_strategy": "chain",
    }


def main(args):
    os.environ.setdefault("FRAMEWORK_LOG_LEVEL", "WARNING")
    from nanovllm import LLM, SamplingParams

    llm_kwargs = {
        "tensor_parallel_size": args.tp,
        "enforce_eager": args.enforce_eager,
        "gpu_memory_utilization": args.gpu_memory_utilization,
        "speculative_config": build_speculative_config(args),
        "max_model_len": args.max_model_len,
    }
    if args.max_num_seqs is not None:
        llm_kwargs["max_num_seqs"] = args.max_num_seqs

    llm = LLM(args.model_dir, **llm_kwargs)
    prompts = load_mt_bench_prompts(
        args.dataset_path,
        args.num_prompts,
        args.seed,
        args.disable_shuffle,
    )
    prompt_token_ids = encode_prompts(llm.tokenizer, prompts)
    sampling_params = SamplingParams(
        temperature=args.temp,
        max_tokens=args.output_len,
    )

    warmup_token_ids = encode_prompts(
        llm.tokenizer,
        ["Warm up the speculative decoding execution path."],
    )
    warmup_tokens = max(args.num_spec_tokens + 2, 8)
    warmup_tokens = min(
        warmup_tokens,
        args.max_model_len - len(warmup_token_ids[0]),
    )
    if warmup_tokens > 0:
        llm.generate(
            warmup_token_ids,
            SamplingParams(
                temperature=args.temp,
                max_tokens=warmup_tokens,
                ignore_eos=True,
            ),
            use_tqdm=False,
        )

    llm.scheduler.reset_metrics()
    llm.model_runner.call("reset_cudagraph_stats")
    llm.model_runner.call("synchronize")
    t = time()
    outputs = llm.generate(prompt_token_ids, sampling_params)
    llm.model_runner.call("synchronize")
    t = time() - t

    metrics = llm.scheduler.metrics
    total_output_tokens = sum(len(output["token_ids"]) for output in outputs)
    output_digest = hashlib.sha256()
    for output in outputs:
        token_ids = output["token_ids"]
        output_digest.update(len(token_ids).to_bytes(8, "little"))
        for token_id in token_ids:
            output_digest.update(int(token_id).to_bytes(4, "little"))
    num_drafts = metrics.speculative_sequence_steps
    mean_acceptance_length = (
        1 + metrics.accepted_draft_tokens / num_drafts
        if num_drafts
        else 1.0
    )

    if args.print_output:
        for prompt, output in zip(prompts, outputs):
            print("-" * 50)
            print(f"prompt: {prompt}")
            print(f"generated text: {output['text']}")

    print("-" * 50)
    print(f"method: {args.method}")
    print(f"num_prompts: {len(prompts)}")
    print(f"total_num_output_tokens: {total_output_tokens}")
    print(f"num_drafts: {num_drafts}")
    print(f"num_draft_tokens: {metrics.verified_draft_tokens}")
    print(f"num_accepted_tokens: {metrics.accepted_draft_tokens}")
    print(f"mean acceptance length: {mean_acceptance_length:.2f}")
    if args.method == "eagle3":
        acceptance_rate = (
            metrics.accepted_draft_tokens / metrics.verified_draft_tokens
            if metrics.verified_draft_tokens
            else 0.0
        )
        print(f"acceptance rate: {acceptance_rate:.2f}")
    print(f"Time: {t:.2f}s")
    print(f"Output throughput: {total_output_tokens / t:.2f} tok/s")
    print("-" * 50)

    return mean_acceptance_length


if __name__ == "__main__":
    args = parse_args()
    validate_args(args)
    main(args)
