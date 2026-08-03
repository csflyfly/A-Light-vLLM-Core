import argparse


DEFAULT_MODEL = "~/tyf/nano-vllm/models/Qwen/Qwen3-0.6B"


def add_engine_args(parser: argparse.ArgumentParser) -> argparse.ArgumentParser:
    parser.add_argument(
        "--model",
        type=str,
        default=DEFAULT_MODEL,
        help="Path to the local HuggingFace model directory.",
    )
    parser.add_argument(
        "--tensor-parallel-size",
        type=int,
        default=1,
        help="Number of GPUs used for tensor parallelism.",
    )
    parser.add_argument(
        "--enforce-eager",
        action="store_true",
        help="Disable CUDA graph capture and run eager mode.",
    )
    parser.add_argument(
        "--max-model-len",
        type=int,
        default=4096,
        help="Maximum model context length used by the engine.",
    )
    parser.add_argument(
        "--max-num-batched-tokens",
        type=int,
        default=16384,
        help="Maximum number of tokens scheduled in one prefill batch.",
    )
    parser.add_argument(
        "--max-num-seqs",
        type=int,
        default=512,
        help="Maximum number of sequences scheduled at the same time.",
    )
    parser.add_argument(
        "--gpu-memory-utilization",
        type=float,
        default=0.9,
        help="Fraction of GPU memory used for model and KV cache.",
    )
    parser.add_argument(
        "--eagle3-model",
        "--speculative-model",
        dest="eagle3_model",
        type=str,
        default=None,
        help="Path to the EAGLE3 checkpoint. Providing it enables EAGLE3.",
    )
    parser.add_argument(
        "--num-speculative-tokens",
        type=int,
        default=5,
        help="Maximum number of draft tokens per decode step.",
    )
    parser.add_argument(
        "--eagle3-draft-strategy",
        "--eagle-draft-strategy",
        dest="eagle3_draft_strategy",
        choices=("chain", "tree"),
        default="chain",
        help="Use a linear EAGLE3 draft or candidate tree.",
    )
    return parser


def add_sampling_args(parser: argparse.ArgumentParser) -> argparse.ArgumentParser:
    parser.add_argument(
        "--temperature",
        type=float,
        default=0.6,
        help="Sampling temperature.",
    )
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=256,
        help="Maximum number of generated tokens.",
    )
    parser.add_argument(
        "--ignore-eos",
        action="store_true",
        help="Continue generation until max_tokens even if EOS is sampled.",
    )
    return parser


def add_example_args(parser: argparse.ArgumentParser) -> argparse.ArgumentParser:
    parser.add_argument(
        "--prompt",
        type=str,
        default="Hello, I want travel to ShenZhen, make a plan for me",
        help="User prompt.",
    )
    return parser


def add_bench_args(parser: argparse.ArgumentParser) -> argparse.ArgumentParser:
    parser.add_argument(
        "--num-seqs",
        type=int,
        default=256,
        help="Number of benchmark sequences.",
    )
    parser.add_argument(
        "--max-input-len",
        type=int,
        default=1024,
        help="Maximum random prompt token length.",
    )
    parser.add_argument(
        "--max-output-len",
        type=int,
        default=1024,
        help="Maximum generated token length.",
    )
    return parser


def parse_example_args():
    parser = argparse.ArgumentParser(description="Run nano-vLLM text generation.")
    add_engine_args(parser)
    add_sampling_args(parser)
    add_example_args(parser)
    args = parser.parse_args()
    return args


def parse_bench_args():
    parser = argparse.ArgumentParser(description="Benchmark nano-vLLM generation throughput.")
    add_engine_args(parser)
    add_bench_args(parser)
    parser.add_argument(
        "--temperature",
        type=float,
        default=0.6,
        help="Sampling temperature.",
    )

    args = parser.parse_args()
    return args


def get_engine_kwargs(args) -> dict:
    kwargs = {
        "tensor_parallel_size": args.tensor_parallel_size,
        "enforce_eager": args.enforce_eager,
        "max_model_len": args.max_model_len,
        "max_num_batched_tokens": args.max_num_batched_tokens,
        "max_num_seqs": args.max_num_seqs,
        "gpu_memory_utilization": args.gpu_memory_utilization,
    }
    if args.eagle3_model is not None:
        kwargs["speculative_config"] = {
            "model": args.eagle3_model,
            "num_speculative_tokens": args.num_speculative_tokens,
            "draft_strategy": args.eagle3_draft_strategy,
        }
    return kwargs


def get_sampling_kwargs(args) -> dict:
    return {
        "temperature": args.temperature,
        "max_tokens": args.max_tokens,
        "ignore_eos": args.ignore_eos,
    }
