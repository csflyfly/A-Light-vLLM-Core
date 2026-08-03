import atexit
import socket
import uuid
from dataclasses import fields
from time import perf_counter

import torch.multiprocessing as mp

from nanovllm.config import Config
from nanovllm.sampling_params import SamplingParams
from nanovllm.engine.sequence import Sequence
from nanovllm.engine.scheduler import PREFILL, SPECULATIVE_DECODE, Scheduler
from nanovllm.engine.model_runner import ModelRunner
from nanovllm.utils.logger import init_logger
from nanovllm.utils.tokenizer import load_tokenizer

log = init_logger(__name__)


def get_distributed_init_method() -> str:
    """Return a free local rendezvous address for this engine instance."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    return f"tcp://127.0.0.1:{port}"


class LLMEngine:

    def __init__(self, model, **kwargs):
        #
        config_fields = {field.name for field in fields(Config)}
        config_kwargs = {k: v for k, v in kwargs.items() if k in config_fields}
        config = Config(model, **config_kwargs)
        self.config = config
        Sequence.block_size = config.kvcache_block_size

        # 保存子进程对象
        self.ps = []
        # 保存子进程对应发生的事件
        self.events = []
        dist_init_method = get_distributed_init_method()
        shm_name = f"nanovllm-{uuid.uuid4().hex}"
        # 对应 TP，创建 TP 个 worker
        ctx = mp.get_context("spawn")
        for i in range(1, config.tensor_parallel_size):
            event = ctx.Event()
            process = ctx.Process(
                target=ModelRunner,
                args=(config, i, event, dist_init_method, shm_name),
            )
            process.start()
            self.ps.append(process)
            self.events.append(event)

        # 创建 model_runner
        log.info('Initializing ModelRunner...')
        self.model_runner = ModelRunner(
            config,
            0,
            self.events,
            dist_init_method,
            shm_name,
        )
        log.info('Finish ModelRunner!')
        # 加载分词器
        log.info('Initializing tokenizer...')
        self.tokenizer = load_tokenizer(
            config.model,
            config.hf_config.model_type,
        )
        log.info('完成 tokenizer 分词器创建')

        config.eos = self.tokenizer.eos_token_id
        # 注册调度器
        log.info('Initialize Scheduler...')
        self.scheduler = Scheduler(config)
        log.info('Finish scheduler!')
        # 注册退出钩子，避免僵尸进程
        atexit.register(self.exit)

    def exit(self):
        # 通知 model_runner 退出
        self.model_runner.call("exit")
        # 删除 model_runner
        del self.model_runner
        for p in self.ps:
            p.join()

    # 把一个 prompt 变成序列并入队
    def add_request(self, prompt: str | list[int], sampling_params: SamplingParams):
        if (
            self.config.speculative_config is not None
            and self.config.speculative_config.uses_tree
            and not self.scheduler.is_finished()
        ):
            raise ValueError(
                "EAGLE3 tree decoding currently supports one active request"
            )
        if self.config.speculative_config is not None and sampling_params.temperature > 1e-10:
            raise ValueError(
                "EAGLE3 speculative decoding currently requires temperature=0"
            )
        # 如果 prompt 是字符串，先变成 id 列表
        if isinstance(prompt, str):
            log.debug("prompt 类型是 %s, 正在将 prompt 转化成 token id 列表...", type(prompt))
            prompt = self.tokenizer.encode(prompt)
            log.debug("完成。使用 tokenizer 将 prompt 转化成了 token_id 列表，类型：%s", type(prompt))
        if len(prompt) + sampling_params.max_tokens > self.config.max_model_len:
            raise ValueError(
                "prompt tokens + max_tokens exceeds max_model_len: "
                f"{len(prompt)} + {sampling_params.max_tokens} > "
                f"{self.config.max_model_len}"
            )
        # 转为 Seqence
        log.debug("正在将构造 Seqence...")
        seq = Sequence(prompt, sampling_params)
        log.debug("完成构造 Seqence. 类型: %s", type(seq))
        # 将 Seqence 放入调度器等待队列
        self.scheduler.add(seq)
        log.info('Seqence 已经放入 Scheduler WAITING 队列')

    # engine 的核心循环
    def step(self):
        # 调度器执行调度，让调度器判断应该计算哪些序列，是 prefill 还是 decode
        log.info("scheduler 开始调度")
        seqs, mode = self.scheduler.schedule()
        if mode == PREFILL:
            num_tokens = sum(seq.num_scheduled_tokens for seq in seqs)
            log.debug("prefill: 本次 step 处理了 %r 个 token", num_tokens)
        else:
            num_tokens = 0
        # 让模型执行器跑这批序列，返回每个序列新生成的 token id
        if mode == SPECULATIVE_DECODE:
            runner_output = self.model_runner.call("run_speculative", seqs)
        else:
            runner_output = self.model_runner.call("run", seqs, mode == PREFILL)
        # 把刚生成的 token 喂回各个序列，并判断是否要结束
        generated_tokens = self.scheduler.postprocess(
            seqs,
            runner_output.token_ids,
            mode,
            runner_output.draft_token_ids,
            runner_output.draft_trees,
            runner_output.accepted_draft_tokens,
        )
        if mode != PREFILL:
            num_tokens = -generated_tokens
        # 返回状态为 FINISHED 的 seqence
        outputs = [(seq.seq_id, seq.completion_token_ids) for seq in seqs if seq.is_finished]
        return outputs, num_tokens

    # 判断调度器是否全部完成
    def is_finished(self):
        # 调用 scheduler 的判断是否结束的函数
        return self.scheduler.is_finished()

    def generate(
        self,
        prompts: list[str] | list[list[int]],
        sampling_params: SamplingParams | list[SamplingParams],
        use_tqdm: bool = True,
    ) -> list[str]:
        # 如果 sampling_params 只有一份，那就复制每一个 prompt 一份
        if not isinstance(sampling_params, list):
            sampling_params = [sampling_params] * len(prompts)
        # 把 prompt 和 sampling 参数打包 add_request
        for prompt, sp in zip(prompts, sampling_params):
            self.add_request(prompt, sp)
        outputs = {}
        prefill_throughput = decode_throughput = 0.

        log.info("开始执行 step() 循环...")
        # 只要还没有完成所有的请求就一直循环
        while not self.is_finished():
            # 记一个时间戳
            t = perf_counter()
            # 执行迭代，返回完成的序列和 token 总数
            output, num_tokens = self.step()
            if num_tokens > 0:
                prefill_throughput = num_tokens / (perf_counter() - t)
            else:
                decode_throughput = -num_tokens / (perf_counter() - t)

            log.debug("Prefill: %r tok/s", prefill_throughput)
            log.debug("Decode: %r tok/s", decode_throughput)
            # 把完成的序列存进 outputs 字典
            for seq_id, token_ids in output:
                outputs[seq_id] = token_ids
        # 按 seq_id 排序，恢复成用户输入的原始顺序
        outputs = [outputs[seq_id] for seq_id in sorted(outputs.keys())]
        # 将 token_id 转化成文字
        outputs = [{"text": self.tokenizer.decode(token_ids), "token_ids": token_ids} for token_ids in outputs]
        return outputs
