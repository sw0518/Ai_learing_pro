import asyncio
import datetime
import json
import threading
import time
import uuid
from queue import Empty,Queue
from typing import Dict

import torch
from modelscope import snapshot_download
from transformers import AutoTokenizer,AutoModelForCausalLM,pipeline
import  re
import warnings
warnings.filterwarnings("ignore", message=".*flash attention.*")


class Message:
    def __init__(self, role, content):
        self.role = role
        self.content = content

    def to_dict(self):
        return {"role": self.role, "content": self.content}

forward_count = 0
def count_forward(module, inp, out):
    global forward_count
    forward_count += 1
    print(f"Forward called, input shape: {inp[0].shape}")



class LLMservice:
    # 模型初始化方法
    def __init__(
            self,
            model_name,
            max_batch_size: int = 8,
            max_wait_time: float = 0.5,):
        model_dir = snapshot_download(model_name)
        # 加载分词器 不需要放在GPU里面
        self.tokenizer = AutoTokenizer.from_pretrained(model_dir)
        # 加载模型 放在显存中
        self.model = AutoModelForCausalLM.from_pretrained(model_dir, device_map='cuda:0')

        # self.model.register_forward_hook(count_forward)
        # 加载推理管道
        self.pipe =pipeline("text-generation", model=self.model, tokenizer=self.tokenizer)

        # 调用模型的一些默认配置
        self.top_k = 30
        self.top_p = 0.9
        self.temperature = 0.7
        self.max_new_tokens = 500
        self.eos_token_id = self.tokenizer.eos_token_id
        self.pad_token_id = self.tokenizer.pad_token_id if self.tokenizer.pad_token_id else self.tokenizer.eos_token_id

        # 聊天记录 用来存储上下文聊天信息
        self.dialog = []
        self.current_context = []
        self.max_token = 10000 # 模型的上下文长度

        # 动态批次配置
        self.max_batch_size = max_batch_size
        self.max_wait_time = max_wait_time
        # 1. 请求队列：存储 (request_id, prompt, params, future)
        self._request_queue = Queue()
        # 2. 结果映射：用于异步返回结果（线程安全）
        self._result_map: Dict[str, asyncio.Future] = {}
        self._result_map_lock = threading.Lock()
        # 3. 后台工作线程（处理动态批次）
        self._worker_thread = threading.Thread(target=self._batch_worker, daemon=True)
        self._worker_thread.start()

    # 进行推理的时候  可以上传推理参数，但是需要校验，写一个校验方法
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

    # 动态批处理，用于合并请求、调用推理
    def _batch_worker(self):
        """后台工作线程：负责动态收集批次、执行推理、返回结果"""
        while True:
            batch_requests = []
            # 1、收集批次请求
            start_tmie = time.time()

            # 先获取第一个请求，避免空等待
            try:
                batch_requests.append(self._request_queue.get(timeout=1.0))
            except Empty:
                continue

            # 2、请求长度小于批次大小的时候，进入循环，判断时间超时
            while len(batch_requests) < self.max_batch_size:
                elapsed = time.time() - start_tmie #计算等待时间
                if elapsed >= self.max_wait_time: # 超时了 直接跳出添加的循环
                    break

                try:
                    # 直接从队列中取出第一个元素  不等待
                    req = self._request_queue.get_nowait()
                    batch_requests.append(req)
                except Empty:
                    break

            # 3. 需要批量推理的请求添加完毕，开始执行推理
            if not batch_requests: # 批次为空，直接跳过
                continue

            # 拆分请求信息
            request_ids = []
            prompts = []
            params_list = []
            for req_id, prompt, params, _ in batch_requests:
                request_ids.append(req_id)
                prompts.append(prompt)
                params_list.append(params)

            # 执行推理
            try :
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



                # 分发结果
                with self._result_map_lock:
                    for req_id, result in zip(request_ids, results):
                        # print(f"结果信息：req_id:{req_id} result:{result}")
                        if req_id in self._result_map:
                            # print(f"req_id:{req_id},设置返回信息，_result_map：{self._result_map}")
                            ans = re.sub(r'<think>.*?</think>\s*', '', result, flags=re.DOTALL).strip()
                            self._result_map[req_id].set_result(ans)
                            del self._result_map[req_id]

            except Exception as e:
                # 异常处理：将异常传递给对应的请求
                with self._result_map_lock:
                    for req_id in request_ids:
                        if req_id in self._result_map:
                            self._result_map[req_id].set_exception(e)
                            del self._result_map[req_id]

    async def async_infer(self, prompt: str, **kwargs) -> str:
        """异步单条推理（高并发场景推荐）"""
        params = self._merge_params(kwargs)
        context = self.current_context_generate(prompt)
        print(f"用户的问题是：{context}")
        request_id = str(uuid.uuid4())

        # 创建异步Future用于接收结果
        loop = asyncio.get_running_loop()
        future = loop.create_future()

        # 线程安全地添加到结果映射
        with self._result_map_lock:
            self._result_map[request_id] = future

        # 将请求放入队列
        self._request_queue.put((request_id, context, params, future))

        # 等待结果返回
        return await future

    async def async_batch_infer(self, prompts, **kwargs):
        """异步批量推理（高并发场景推荐）"""
        # params = self._merge_params(kwargs)
        # 并发执行多个单条推理（自动被后台线程合并为动态批次）
        tasks = [self.async_infer(prompt, **kwargs) for prompt in prompts]
        return await asyncio.gather(*tasks)

    def current_context_generate(self,prompt):
        # # 根据最大token 计算当前发送给大模型的上下文 保证长度符合要求
        # # 1、首先增加系统提示词
        # formatted_time = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        # self.current_context = [Message("system", f"你是一个AI助手，请回答问题，并给出答案。当前系统时间{formatted_time}，当用户询问时间是直接从context中获取").to_dict()]
        #
        # # 开始倒叙遍历对话记录  提出掉对话记录中的System提示词
        # for m in reversed(self.dialog):
        #     if m["role"] == "system":
        #         continue
        #     self.current_context.insert(1,m)
        #     if len(self.tokenizer.tokenize(json.dumps(self.current_context))) + len(
        #             self.tokenizer.tokenize(prompt)) + self.max_new_tokens > self.max_token:
        #         break
        # return self.current_context

        # 1. 构建完整消息列表（包括 system + 历史 + 当前用户输入）
        formatted_time = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        messages = [
            {"role": "system",
             "content": f"你是一个AI助手，请回答问题，并给出答案。当前系统时间{formatted_time}，当用户询问时间是直接从context中获取"}
        ]

        # 添加历史对话（跳过 system 消息，避免重复）
        for msg in self.dialog:
            if msg["role"] != "system":
                messages.append(msg)

        # 添加当前用户输入
        messages.append({"role": "user", "content": prompt})

        # 2. ⭐ 关键：使用 apply_chat_template 转为模型可理解的字符串
        prompt_str = self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,  # 返回字符串，不是 token IDs
            add_generation_prompt=True  # 自动加 assistant 头（如 "<|im_start|>assistant\n"）
        )
        return prompt_str



    # 使用pipe进行单词推理
    def infer(self, prompt, **kwargs):
        # 合并参数
        params = self._merge_params(kwargs)
        print(f"传输给大模型的上下文内容：{prompt}")
        try:
            # 使用管道进行推理
            res = self.pipe(
                prompt,
                max_new_tokens=params["max_new_tokens"],
                num_return_sequences=1,
                do_sample=True,
                temperature=params["temperature"],
                top_p=params["top_p"],
                top_k=params["top_k"],
                repetition_penalty=1.2,
                eos_token_id=params["eos_token_id"],
                pad_token_id=params["pad_token_id"],
                no_repeat_ngram_size=2,
                return_full_text=False
            )
            # 获取到最后一个结果过
            text = res[0]['generated_text']
            ans = re.sub(r'<think>.*?</think>\s*', '', text, flags=re.DOTALL).strip()
        except RuntimeError as e:  # OOM 等 GPU 错误
            return  f"推理失败（GPU错误）: {e}"
        except Exception as e:  # 其他异常
            return  f"推理失败: {e}"
        return ans

    # 进行批量推理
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

        # 4. 解码（只取新生成部分）
        generated_texts = []
        for i, output in enumerate(outputs):
            input_len = inputs.input_ids[i].shape[0]
            generated_tokens = outputs[i][input_len:]
            text = self.tokenizer.decode(generated_tokens, skip_special_tokens=True)
            # print(f"模型输出的内容：{text}")
            generated_texts.append(text)

        return generated_texts

        # params = self._merge_params(kwargs)
        # res = self.pipe(
        #     prompts,
        #     max_new_tokens=params["max_new_tokens"],
        #     num_return_sequences=1,
        #     do_sample=True,
        #     temperature=params["temperature"],
        #     top_p=params["top_p"],
        #     top_k=params["top_k"],
        #     repetition_penalty=1.2,
        #     eos_token_id=params["eos_token_id"],
        #     pad_token_id=params["pad_token_id"],
        #     return_full_text=False
        # )
        # res_arr = [i[0]['generated_text'] for i in res]
        # return res_arr


async  def main():
    model_name = "Qwen/Qwen3-0.6B"
    llm = LLMservice(model_name)
    dialog = llm.dialog  # 聊天记录
    print("欢迎使用智能对话系统！输入 'exit' 退出程序。")
    while True:
        # 获取用户输入
        user_input = input("请输入您的问题：").strip()
        if not user_input:
            print("输入不能为空，请重新输入！")
            continue
        if user_input.lower() == "exit":
            print("感谢使用，再见！")

            # 打印出聊天记录
            print(f"****聊天记录****：{dialog}")
            break
        # 添加用户输入
        dialog.append(Message("user", user_input).to_dict())
        current = llm.current_context_generate(user_input)
        # 调用模型推理
        try:
            # 传入的是聊天模式的记录  是数组  pipe可以处理这个格式
            # response = llm.infer(current)
            response =await llm.async_batch_infer([current])
            print(f"模型回复：{response}")
            # 将模型回复添加到对话记录中
            dialog.append(Message("assistant", response).to_dict())
        except Exception as e:
            print(f"推理过程中发生错误：{e}")

# if __name__ == '__main__':
#     try:
#         asyncio.run(main())
#     except KeyboardInterrupt:
#         print("程序被用户中断")
#     except Exception as e:
#         print(f"程序运行出错：{e}")
    # model_name = "Qwen/Qwen3-0.6B"
    # llm = LLMservice(model_name)
    # dialog = llm.dialog  # 聊天记录
    # print("欢迎使用智能对话系统！输入 'exit' 退出程序。")
    # while True:
    #     # 获取用户输入
    #     user_input = input("请输入您的问题：").strip()
    #     if not user_input:
    #         print("输入不能为空，请重新输入！")
    #         continue
    #     if user_input.lower() == "exit":
    #         print("感谢使用，再见！")
    #
    #         # 打印出聊天记录
    #         print(f"****聊天记录****：{dialog}")
    #         break
    #     # 添加用户输入
    #     dialog.append(Message("user", user_input).to_dict())
    #     current = llm.current_context_generate(user_input)
    #     # 调用模型推理
    #     try:
    #         # 传入的是聊天模式的记录  是数组  pipe可以处理这个格式
    #         # response = llm.infer(current)
    #         response = llm.async_batch_infer(current)
    #         print(f"模型回复：{response}")
    #         # 将模型回复添加到对话记录中
    #         dialog.append(Message("assistant", response).to_dict())
    #     except Exception as e:
    #         print(f"推理过程中发生错误：{e}")