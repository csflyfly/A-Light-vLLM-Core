# A Light vLLM Core
Expand speculative decoding feature based on nano-vLLM.
## Benchmark

**Performance:**
Test Configuration:
  - Hardware: RTX 3090 (24GB)
  - Input length: 1024
  - Output length: 1024
  - max-num-seqs: 256
  
| Models                | Inference Engine | Output Tokens | Time (s) | Throughput (tokens/s) |
|-----------------------|------------------|---------------|----------|-----------------------|
| Qwen3-0.6B            | vLLM             | 133966        | 27.44    | 4881.61               |
| Qwen3-0.6B            | Light vLLM       | 133966        | 36.35    | 3685.66               |
| Llama-3.2-1B-Instruct | vLLM             | 133966        | 19.93    | 6720.90               |
| Llama-3.2-1B-Instruct | Light vLLM       | 133966        | 32.15    | 4166.60               |
| Llama-3.1-8B-Instruct | vLLM             | 133966        | 184.23   | 727.18                |
| Llama-3.1-8B-Instruct | Light vLLM       | 133966        | 226.19   | 592.27                |
| Deepseek-moe-16B      | vLLM             | 133966        | 164.19   | 815.92                |
| Deepseek-moe-16B      | Light vLLM       | 133966        | 254.33   | 526.74                |


**MT Bench Speculative decoding Results:**
Test Configuration:
  - Models: LLama-3.1-8B-Instruct
  - output-len: 512

Eagle3 in vLLM(from [eagle3](https://arxiv.org/pdf/2503.01840)):
![Eagle3 in vLLM](assets/Eagle3%20in%20vLLM.png)

Eagle3 in Light vLLM core:

| batch    |  1      | 2      | 4      | 8     | 16    | 24    | 32    | 48    | 56    |
|----------|---------|--------|--------|-------|-------|-------|-------|-------|-------|
| baseline | 539.99  | 284.43 | 171.86 | 90.24 | 53.48 | 40.38 | 33.13 | 24.29 | 22.79 |
| eagle3   | 275.76  | 145.69 | 96.48  | 53.64 | 36.59 | 32.41 | 27.42 | 26.02 | 23.15 |
| speed up | 1.96x   | 1.95x  | 1.78x  | 1.68x | 1.46x | 1.24x | 1.20x | 0.93x | 0.98x |


**Command**
To run the bench test, run the following command:
```bash
CUDA_DEVICE_ORDER=PCI_BUS_ID \
CUDA_VISIBLE_DEVICES=2 \
python /home/wsqlab/tyf/nano-vllm/bench.py \
  --model /media/wsqlab/nas2/tyf/models/Qwen/Qwen3-0.6B \
  --tensor-parallel-size 1 \
  --max-input-len 1024 \
  --max-output-len 1024 \
  --max-num-seqs 256 \
  --gpu-memory-utilization 0.9 
```

To run the Speculative decoding benchmark test, run the following command:
```bash
CUDA_DEVICE_ORDER=PCI_BUS_ID \
CUDA_VISIBLE_DEVICES=2 \
python /home/wsqlab/tyf/nano-vllm/bench_mt_bench.py \
  --method eagle3 \
  --model-dir /media/wsqlab/nas2/tyf/models/Llama-3.1-8B-Instruct \
  --eagle3-dir /media/wsqlab/nas2/tyf/models/EAGLE3-LLAMA3.1-Instruct-8B \
  --dataset-path /home/wsqlab/tyf/nano-vllm/data/mt_bench/question.jsonl \
  --num-prompts 80 \
  --output-len 512 \
  --num-spec-tokens 5 \
  --tp 1 \
  --temp 0 \
  --max-model-len 2048 \
  --max-num-seqs 2 \
  --gpu-memory-utilization 0.9 \
  --disable-shuffle
```


