# 模型方法，提供基础的模型推理和加载 使用批处理+分桶来提高并发能力
import asyncio
import datetime
import re
import threading
import time
import uuid
from asyncio import QueueEmpty
from queue import Empty
from typing import Dict

from modelscope import snapshot_download
from transformers import AutoTokenizer, AutoModelForCausalLM
import torch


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
            max_batch_size: int = 8,
            max_wait_time: float = 0.5,
            top_k: int = 30,
            top_p: float = 0.9,
            temperature: float = 0.7,
            max_new_tokens: int = 500):
        # 避免重复初始化
        if hasattr(self, 'initialized'):
            return
        self.initialized = True

        model_dir = snapshot_download(model_name)
        # 加载分词器 不需要放在GPU里面
        self.tokenizer = AutoTokenizer.from_pretrained(model_dir)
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
        # 2. 结果映射：用于异步返回结果（线程安全）
        # self._result_map: Dict[str, asyncio.Future] = {}
        # # self._result_map_lock = threading.Lock()
        # # 3. 后台工作线程（处理动态批次）
        # self._worker_thread = threading.Thread(target=self._batch_worker, daemon=True)
        # self._worker_thread.start()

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

    async def batch_worker(self):
        """后台工作线程：负责动态收集批次、执行推理、返回结果"""
        while True:
            batch_requests = []
            # 1、收集批次请求
            # # 先获取第一个请求，避免空等待
            # try:
            #     batch_requests.append(self._request_queue.get(timeout=1.0))
            # except Empty:
            #     continue

            # 等待第一个请求
            req = await self._request_queue.get()
            batch_requests.append(req)

            start_tmie = time.time()

            # 2、请求长度小于批次大小的时候，进入循环，判断时间超时
            while len(batch_requests) < self.max_batch_size:
                elapsed = time.time() - start_tmie  # 计算等待时间
                if elapsed >= self.max_wait_time:  # 超时了 直接跳出添加的循环
                    break

                try:
                    # 直接从队列中取出第一个元素  不等待
                    req = self._request_queue.get_nowait()
                    batch_requests.append(req)
                except QueueEmpty:
                    break

            # 3. 需要批量推理的请求添加完毕，开始执行推理
            if not batch_requests:  # 批次为空，直接跳过
                continue

            # # 拆分请求信息
            # request_ids = []
            # prompts = []
            # params_list = []
            # for req_id, prompt, params, _ in batch_requests:
            #     request_ids.append(req_id)
            #     prompts.append(prompt)
            #     params_list.append(params)

            # 3️⃣ 拆包
            request_ids = []
            prompts = []
            futures = []
            params_list = []

            for req_id, prompt, params, future in batch_requests:
                request_ids.append(req_id)
                prompts.append(prompt)
                params_list.append(params)
                futures.append(future)

            # 执行推理
            try:
                # res_arr = self.batch_infer(prompts)
                # === 新增：分桶逻辑 ===
                from collections import defaultdict

                # 1. 计算每个 prompt 的 token 长度
                prompt_lengths = []
                for p in prompts:
                    # 注意：这里 tokenize 会消耗 CPU，但为了分桶必须做
                    length = len(self.tokenizer.encode(p, add_special_tokens=False))
                    prompt_lengths.append(length)

                # 2. 分桶：每 bucket_size tokens 一个桶（可调）
                bucket_size = 64  # 可根据模型调整
                buckets = defaultdict(list)  # {bucket_key: [(index, prompt), ...]}

                for idx, (prompt, length) in enumerate(zip(prompts, prompt_lengths)):
                    # 计算桶编号 将长度映射到桶（例如 70 -> 64, 130 -> 128）
                    bucket_key = (length // bucket_size) * bucket_size
                    # 限制最大桶，避免极端长序列占用过多显存
                    bucket_key = min(bucket_key, 2048)  # 假设 max context 为 2048
                    buckets[bucket_key].append((idx, prompt))

                # 3. 初始化结果数组（保持原始顺序）
                results = [None] * len(prompts)

                # 4. 对每个桶进行批量推理
                for bucket_key, bucket_items in buckets.items():
                    if not bucket_items:
                        continue
                    bucket_indices, bucket_prompts = zip(*bucket_items)
                    # 调用你的 batch_infer（已使用 generate + padding）
                    bucket_results = self.batch_infer(list(bucket_prompts))
                    # 放回对应位置
                    for i, res in zip(bucket_indices, bucket_results):
                        results[i] = res

                # === 分桶结束 ===

                # # 分发结果
                # with self._result_map_lock:
                #     for req_id, result in zip(request_ids, results):
                #         # print(f"结果信息：req_id:{req_id} result:{result}")
                #         if req_id in self._result_map:
                #             # print(f"req_id:{req_id},设置返回信息，_result_map：{self._result_map}")
                #             ans = re.sub(r'<think>.*?</think>\s*', '', result, flags=re.DOTALL).strip()
                #             self._result_map[req_id].set_result(ans)
                #             del self._result_map[req_id]

                # ===== 分发结果 =====
                for future, result in zip(futures, results):
                    if not future.done():
                        cleaned = re.sub(
                            r'<think>.*?</think>\s*',
                            '',
                            result,
                            flags=re.DOTALL
                        ).strip()
                        future.set_result(cleaned)

            # except Exception as e:
            #     # 异常处理：将异常传递给对应的请求
            #     with self._result_map_lock:
            #         for req_id in request_ids:
            #             if req_id in self._result_map:
            #                 self._result_map[req_id].set_exception(e)
            #                 del self._result_map[req_id]
            except Exception as e:
                for future in futures:
                    if not future.done():
                        future.set_exception(e)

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
