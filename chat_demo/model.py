# 模型方法，提供基础的模型推理和加载 使用批处理+分桶来提高并发能力
import asyncio
import datetime
import re
import threading
import time
import uuid
from asyncio import QueueEmpty
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from queue import Empty
from typing import Dict
import torch.nn.functional as F

from modelscope import snapshot_download
from transformers import AutoTokenizer, AutoModelForCausalLM,TextIteratorStreamer
import torch

executor = ThreadPoolExecutor(max_workers=1)  # GPU forward 线程池

class Model:
    _instance = None  # 单例实例
    _lock = threading.Lock()  # 线程锁，确保线程安全

    def __new__(cls, *args, **kwargs):
        # 实现单例模式
        if cls._instance is None:
            with cls._lock:
                if cls._instance is None:
                    cls._instance = super(Model, cls).__new__(cls)
        return cls._instance

    # 模型初始化方法
    def __init__(
            self,
            model_name,
            max_batch_size: int = 16,
            max_wait_time: float = 0.02,
            top_k: int = 30,
            top_p: float = 0.9,
            temperature: float = 0.7,
            max_new_tokens: int = 500):
        # 避免重复初始化
        if hasattr(self, 'initialized'):
            return
        self.initialized = True

        self.executor = executor

        model_dir = snapshot_download(model_name)
        # 加载分词器 不需要放在GPU里面
        self.tokenizer = AutoTokenizer.from_pretrained(model_dir,padding_side="left")
        # 加载模型 放在显存中
        self.model = AutoModelForCausalLM.from_pretrained(model_dir, device_map='cuda:0',torch_dtype=torch.float16)
        self.model = torch.compile(self.model)
        self.cuda_stream = torch.cuda.Stream(device=0)

        # 调用模型的一些默认配置
        self.max_token = 6000
        self.top_k = top_k
        self.top_p = top_p
        self.temperature = temperature
        self.max_new_tokens = max_new_tokens
        self.eos_token_id = self.tokenizer.eos_token_id
        self.pad_token_id = self.tokenizer.pad_token_id if self.tokenizer.pad_token_id else self.tokenizer.eos_token_id

        # 动态批次配置
        self.max_batch_size = max_batch_size
        self.max_wait_time = max_wait_time
        # 1. 请求队列：存储 (request_id, prompt, params, future)
        self._request_queue = asyncio.Queue()

        # 统计数据
        self.total_requests = 0
        self.total_latency = 0.0
        self.current_queue_size = 0

    def _merge_params(self, kwargs: dict):
        args = {
            "do_sample": True,
            "repetition_penalty": 1.05,
            "eos_token_id": self.tokenizer.eos_token_id,
            "pad_token_id": self.tokenizer.eos_token_id,
            "no_repeat_ngram_size": 3,
            "max_new_tokens": kwargs.get("max_new_tokens", self.max_new_tokens),
            "temperature": kwargs.get("temperature", self.temperature),
            "top_p": kwargs.get("top_p", self.top_p),
            "top_k": kwargs.get("top_k", self.top_k),
        }
        return args

    # async def batch_worker(self):
    #     """后台工作线程：负责动态收集批次、执行推理、返回结果"""
    #     while True:
    #         batch_requests = []
    #         # 1、收集批次请求
    #         # # 先获取第一个请求，避免空等待
    #         # try:
    #         #     batch_requests.append(self._request_queue.get(timeout=1.0))
    #         # except Empty:
    #         #     continue
    #
    #         # 等待第一个请求
    #         req = await self._request_queue.get()
    #         batch_requests.append(req)
    #
    #         start_tmie = time.time()
    #
    #         # 2、请求长度小于批次大小的时候，进入循环，判断时间超时
    #         while len(batch_requests) < self.max_batch_size:
    #             elapsed = time.time() - start_tmie  # 计算等待时间
    #             if elapsed >= self.max_wait_time:  # 超时了 直接跳出添加的循环
    #                 break
    #
    #             try:
    #                 # 直接从队列中取出第一个元素  不等待
    #                 req = self._request_queue.get_nowait()
    #                 batch_requests.append(req)
    #             except QueueEmpty:
    #                 break
    #
    #         # 3. 需要批量推理的请求添加完毕，开始执行推理
    #         if not batch_requests:  # 批次为空，直接跳过
    #             continue
    #
    #         # 拆包请求信息
    #         request_ids, prompts, params_list, futures = [], [], [], []
    #         for req_id, prompt, params, future in batch_requests:
    #             request_ids.append(req_id)
    #             prompts.append(prompt)
    #             params_list.append(params)
    #             futures.append(future)
    #
    #         # 执行推理
    #         try:
    #             # === 分桶逻辑 ===
    #             # 1. 计算每个 prompt 的 token 长度
    #             prompt_lengths = []
    #             for p in prompts:
    #                 # 注意：这里 tokenize 会消耗 CPU，但为了分桶必须做
    #                 length = len(self.tokenizer.encode(p, add_special_tokens=False))
    #                 prompt_lengths.append(length)
    #
    #             # 2. 分桶：每 bucket_size tokens 一个桶（可调）
    #             bucket_size = 64  # 可根据模型调整
    #             buckets = defaultdict(list)  # {bucket_key: [(index, prompt), ...]}
    #
    #             for idx, (prompt, length) in enumerate(zip(prompts, prompt_lengths)):
    #                 # 计算桶编号 将长度映射到桶（例如 70 -> 64, 130 -> 128）
    #                 bucket_key = (length // bucket_size) * bucket_size
    #                 # 限制最大桶，避免极端长序列占用过多显存
    #                 bucket_key = min(bucket_key, 2048)  # 假设 max context 为 2048
    #                 buckets[bucket_key].append((idx, prompt))
    #
    #             # 3. 初始化结果数组（保持原始顺序）
    #             results = [None] * len(prompts)
    #
    #             # 4. 对每个桶进行批量推理
    #             for bucket_key, bucket_items in buckets.items():
    #                 if not bucket_items:
    #                     continue
    #                 bucket_indices, bucket_prompts = zip(*bucket_items)
    #                 # 调用你的 batch_infer（已使用 generate + padding）
    #                 bucket_results = self.batch_infer(list(bucket_prompts))
    #                 # 放回对应位置
    #                 # for i, res in zip(bucket_indices, bucket_results):
    #                 #     results[i] = res
    #                 # 逐个返回结果
    #                 for i, res in zip(bucket_indices, bucket_results):
    #                     if not futures[i].done():
    #                         cleaned = re.sub(
    #                             r'<think>.*?</think>\s*',
    #                             '',
    #                             res,
    #                             flags=re.DOTALL
    #                         ).strip()
    #                         futures[i].set_result(cleaned)  # 完成一个就分发一个
    #
    #             # === 分桶结束 ===
    #
    #         except Exception as e:
    #             for future in futures:
    #                 if not future.done():
    #                     future.set_exception(e)

    def _sample_next_token(self, logits):
        # temperature
        logits = logits / self.temperature
        # top_k
        if self.top_k > 0:
            topk_values, topk_indices = torch.topk(logits, self.top_k, dim=-1)
            mask = torch.full_like(logits, -float("Inf"))
            mask.scatter_(-1, topk_indices, topk_values)
            logits = mask
        # top_p
        if self.top_p < 1.0:
            sorted_logits, sorted_indices = torch.sort(logits, descending=True, dim=-1)
            sorted_probs = F.softmax(sorted_logits, dim=-1)
            cumulative_probs = torch.cumsum(sorted_probs, dim=-1)
            sorted_indices_to_remove = cumulative_probs > self.top_p
            sorted_indices_to_remove[:, 0] = False
            sorted_logits[sorted_indices_to_remove] = -float("Inf")
            logits = torch.zeros_like(logits)
            logits.scatter_(-1, sorted_indices, sorted_logits)
        # sample
        probs = F.softmax(logits, dim=-1)
        return torch.multinomial(probs, num_samples=1).squeeze(-1)

    async def batch_worker(self):
        """
        新版 batch worker（流式 + 批量采样 + token 级输出）：

        1️⃣ 收集 batch 请求
        2️⃣ 一次性 prefill（处理 prompt）
        3️⃣ token 级 decode 循环
        4️⃣ 每步按 batch 分发 token 到对应 request
        5️⃣ 支持 top_k / top_p / temperature / repetition_penalty
        """
        loop = asyncio.get_running_loop()
        while True:
            # =============================
            # 1️⃣ 收集 batch
            # =============================
            batch_requests = []

            # 等待第一个请求
            req = await self._request_queue.get()
            batch_requests.append(req)

            start_time = time.time()

            # 在 max_wait_time 内尽可能多收集请求
            while len(batch_requests) < self.max_batch_size:
                if time.time() - start_time > self.max_wait_time:
                    break
                try:
                    req = self._request_queue.get_nowait()
                    batch_requests.append(req)
                except QueueEmpty:
                    break

            # 拆包请求信息
            request_ids, prompts, params_list, stream_queues = zip(*batch_requests)
            batch_size = len(prompts)
            print(f"处理 {batch_size} 个请求")

            # =============================
            # 2️⃣ Tokenize（一次完成）
            # =============================
            inputs = self.tokenizer(
                list(prompts),
                return_tensors="pt",
                padding=True,
                truncation=True,
                # max_length=self.max_token - self.max_new_tokens,
            ).to("cuda")

            input_ids = inputs["input_ids"]
            attention_mask = inputs["attention_mask"]

            # 每个样本是否完成
            finished = torch.zeros(batch_size, dtype=torch.bool, device="cuda")
            print("Tokenize（一次完成)")

            # =============================
            # 3️⃣ Prefill 阶段（处理 prompt）
            # =============================
            # with torch.no_grad():
            #     outputs = self.model(
            #         input_ids=input_ids,
            #         attention_mask=attention_mask,
            #         use_cache=True,
            #     )
            def model_forward(input_ids, attention_mask, past_key_values=None):
                with torch.no_grad():
                    return self.model(input_ids=input_ids,
                                      attention_mask=attention_mask,
                                      past_key_values=past_key_values,
                                      use_cache=True)

            outputs = await loop.run_in_executor(
                self.executor,
                lambda: model_forward(input_ids, attention_mask)
            )
            past_key_values = outputs.past_key_values
            print("Prefill 阶段完成")

            # =============================
            # 4️⃣ Decode 循环（批量 token 级别采样）
            # =============================
            for step in range(self.max_new_tokens):
                # logits: [batch_size, vocab_size]
                logits = outputs.logits[:, -1, :]

                next_tokens = self._sample_next_token(logits)
                # # ====== 1️⃣ temperature ======
                # temperature = self.temperature
                # logits = logits / temperature
                #
                # # ====== 2️⃣ top_k ======
                # top_k = self.top_k
                # if top_k > 0:
                #     topk_values, topk_indices = torch.topk(logits, top_k, dim=-1)
                #     mask = torch.full_like(logits, -float("Inf"))
                #     mask.scatter_(-1, topk_indices, topk_values)
                #     logits = mask
                #
                # # ====== 3️⃣ top_p (nucleus sampling) ======
                # top_p = self.top_p
                # if top_p < 1.0:
                #     sorted_logits, sorted_indices = torch.sort(logits, descending=True, dim=-1)
                #     sorted_probs = F.softmax(sorted_logits, dim=-1)
                #     cumulative_probs = torch.cumsum(sorted_probs, dim=-1)
                #
                #     # 保证至少保留一个 token
                #     sorted_indices_to_remove = cumulative_probs > top_p
                #     sorted_indices_to_remove[:, 0] = False
                #
                #     sorted_logits[sorted_indices_to_remove] = -float("Inf")
                #     # 恢复原始索引
                #     logits = torch.zeros_like(logits)
                #     logits.scatter_(-1, sorted_indices, sorted_logits)
                #
                # # ====== 4️⃣ repetition_penalty（简单实现） ======
                # # 可根据需求添加，略去复杂实现
                # # logits[:, token_id_seen] /= penalty
                #
                # # ====== 5️⃣ 根据概率采样 token ======
                # probs = F.softmax(logits, dim=-1)
                # next_tokens = torch.multinomial(probs, num_samples=1).squeeze(-1)

                # ====== 6️⃣ EOS 判断 ======
                finished |= (next_tokens == self.eos_token_id)

                # ====== 7️⃣ 流式分发 token ======
                texts = self.tokenizer.batch_decode(
                    next_tokens.unsqueeze(-1),
                    skip_special_tokens=True
                )
                for i in range(batch_size):
                    if not finished[i]:
                        await stream_queues[i].put(texts[i])

                # 如果全部完成，提前结束
                if finished.all():
                    break

                # ====== 8️⃣ 准备下一步 decode ======
                # next_tokens = next_tokens.unsqueeze(-1)
                # with torch.no_grad():
                #     outputs = self.model(
                #         input_ids=next_tokens,
                #         attention_mask=torch.ones_like(next_tokens),
                #         past_key_values=past_key_values,
                #         use_cache=True,
                #     )
                # past_key_values = outputs.past_key_values
                next_tokens = next_tokens.unsqueeze(-1)
                outputs = await loop.run_in_executor(
                    self.executor,
                    lambda: model_forward(next_tokens, torch.ones_like(next_tokens), past_key_values)
                )
                past_key_values = outputs.past_key_values

            # =============================
            # 5️⃣ 发送结束信号
            # =============================
            for q in stream_queues:
                await q.put(None)

    async def async_infer(self, prompt: [str], **kwargs) -> str:
        """异步单条推理（高并发场景推荐）"""
        params = self._merge_params(kwargs)
        context = self.tokenizer.apply_chat_template(
            prompt,
            tokenize=False,  # 返回字符串，不是 token IDs
            add_generation_prompt=True  # 自动加 assistant 头（如 "<|im_start|>assistant\n"）
        )

        future = asyncio.get_running_loop().create_future()

        request_id = str(uuid.uuid4())

        await self._request_queue.put((request_id, context, params, future))

        start_time = time.time()

        result = await future

        latency = time.time() - start_time

        self.total_requests += 1
        self.total_latency += latency

        return result

        # """异步单条推理（高并发场景推荐）"""
        # params = self._merge_params(kwargs)
        # context = self.tokenizer.apply_chat_template(
        #     prompt,
        #     tokenize=False,  # 返回字符串，不是 token IDs
        #     add_generation_prompt=True  # 自动加 assistant 头（如 "<|im_start|>assistant\n"）
        # )
        # request_id = str(uuid.uuid4())
        #
        # # 创建异步Future用于接收结果
        # loop = asyncio.get_running_loop()
        # future = loop.create_future()
        #
        # # 线程安全地添加到结果映射
        # with self._result_map_lock:
        #     self._result_map[request_id] = future
        #
        # # 将请求放入队列
        # self._request_queue.put((request_id, context, params, future))
        #
        # # 等待结果返回
        # return await future

    async def async_stream_infer(self, prompt, **kwargs):

        params = self._merge_params(kwargs)

        context = self.tokenizer.apply_chat_template(
            prompt,
            tokenize=False,
            add_generation_prompt=True
        )
        # 原来使用的是future,但是future只能接收一次返回，流式返回需要多次接收，改成asyncio.Queue()
        stream_queue = asyncio.Queue()

        request_id = str(uuid.uuid4())

        await self._request_queue.put(
            (request_id, context, params, stream_queue)
        )

        # 这里变成 async generator
        while True:
            token = await stream_queue.get()
            if token is None:  # 结束信号
                break
            yield token

    def batch_infer(self, prompts: list[str], **kwargs):
        # 今天批量推理的时候不使用pipe进行批量推理 使用generate手动写批量推理
        # 1. 应用聊天模板（如果 prompts 是 messages list）
        # 假设 prompts 已经是字符串（由 current_context_generate 返回）

        # 2. Tokenize with padding
        inputs = self.tokenizer(
            prompts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=self.max_token - self.max_new_tokens,
        ).to("cuda")

        # 3. 直接调用 generate
        with torch.cuda.stream(self.cuda_stream):
            with torch.no_grad():
                outputs = self.model.generate(
                    input_ids=inputs.input_ids,
                    attention_mask=inputs.attention_mask,
                    max_new_tokens=self.max_new_tokens,
                    do_sample=True,
                    temperature=self.temperature,
                    top_p=self.top_p,
                    top_k=self.top_k,
                    eos_token_id=self.eos_token_id,
                    pad_token_id=self.pad_token_id,
                    repetition_penalty=1.05,
                    no_repeat_ngram_size=3,
                )
                # print( f"模型输出的内容：{outputs}")
        # 等待 GPU 执行完成
        torch.cuda.current_stream().wait_stream(self.cuda_stream)
        # 4. 解码（只取新生成部分）
        generated_texts = []
        for i, output in enumerate(outputs):
            input_len = inputs.input_ids[i].shape[0]
            generated_tokens = outputs[i][input_len:]
            text = self.tokenizer.decode(generated_tokens, skip_special_tokens=True)
            # print(f"模型输出的内容：{text}")
            generated_texts.append(text)

        return generated_texts

    # 不走批次推理，只是单个流式推理
    def infer_stream(self, prompt: list[str], **kwargs) -> str:
        # 1️⃣ 先构造完整 prompt 字符串
        text = self.tokenizer.apply_chat_template(
            prompt,
            tokenize=False,
            add_generation_prompt=True
        )

        # 2️⃣ 再 tokenize
        inputs = self.tokenizer(
            text,
            return_tensors="pt"
        ).to("cuda:0")

        streamer = TextIteratorStreamer(
            self.tokenizer,
            skip_prompt=True,
            skip_special_tokens=True
        )

        generation_kwargs = dict(
            input_ids=inputs.input_ids,
            attention_mask=inputs.attention_mask,
            max_new_tokens=self.max_new_tokens,
            do_sample=True,
            temperature=self.temperature,
            top_p=self.top_p,
            top_k=self.top_k,
            streamer=streamer,
        )

        thread = threading.Thread(
            target=self.model.generate,
            kwargs=generation_kwargs
        )
        thread.start()

        for new_text in streamer:
            yield new_text


# 加载模型方法
def load_model(model_name,
               max_batch_size: int = 8,
               max_wait_time: float = 0.5,
               top_k: int = 30,
               top_p: float = 0.9,
               temperature: float = 0.7,
               max_new_tokens: int = 500):
    """
    加载模型并返回单例实例。

    Args:
        model_name (str): 模型名称或路径。
        max_batch_size (int): 最大批处理大小。
        max_wait_time (float): 最大等待时间。
        top_k (int): Top-K 采样参数。
        top_p (float): Top-P 采样参数。
        temperature (float): 温度参数。
        max_new_tokens (int): 最大生成 token 数。

    Returns:
        Model: 模型实例（单例）。
    """
    return Model(model_name,
                 max_batch_size,
                 max_wait_time,
                 top_k,
                 top_p,
                 temperature,
                 max_new_tokens)

    # inputs = self.tokenizer(input_text, return_tensors="pt")
    # inputs = inputs.to('cuda')
    # with torch.no_grad():
