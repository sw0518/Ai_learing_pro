# 封装一个完整的 LLMservice,可以支持调用模型
import re

from transformers import AutoModelForCausalLM, AutoTokenizer, pipeline
from modelscope import snapshot_download


class LLMservice:
    # 初始化方法
    def __init__(self, model_name):
        self.top_k = 30
        self.top_p = 0.9
        self.temperature = 0.7
        self.max_new_tokens = 500
        self.model_name = model_name
        self.model_dir = snapshot_download(model_name)
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_dir)
        self.model = AutoModelForCausalLM.from_pretrained(self.model_dir).to("cuda:0")

        # 批量处理
        self.pipe = pipeline("text-generation", model=self.model, tokenizer=self.tokenizer)

    def generate(self, prompt):
        res = self.pipe(prompt, max_length=500, num_return_sequences=1)
        return res[0]['generated_text']

    # 标准化提示词生成器
    def promptGenerate(self, prompt):
        messages = [
            {"role": "system", "content": "你是一个AI助手，回答简洁准确，不要编造。"},
            {"role": "user", "content": prompt}
        ]
        return messages

    # 单条推理
    def infer(self, prompt, **kwargs):
        params = self._merge_params(kwargs)
        # 生成标准的提示词
        fin_prompt = self.promptGenerate(prompt)
        res = self.pipe(
            fin_prompt,
            max_new_tokens=params["max_new_tokens"],
            num_return_sequences=1,
            do_sample=True,
            temperature=params["temperature"],
            top_p=params["top_p"],
            top_k=params["top_k"],
            repetition_penalty=1.05,
            eos_token_id=params["eos_token_id"],
            pad_token_id=params["pad_token_id"],
            no_repeat_ngram_size=3,
        )
        text = res[0]['generated_text'][-1]['content']
        ans = re.sub(r'<think>.*?</think>\s*', '', text, flags=re.DOTALL).strip()
        return {prompt:ans}

    # 批量推理
    def batch_infer(self, prompts: list[str], **kwargs):
        params = self._merge_params(kwargs)
        inputs = [self.promptGenerate(i) for i in prompts]
        res = self.pipe(
            inputs,
            max_new_tokens=params["max_new_tokens"],
            num_return_sequences=1,
            do_sample=True,
            temperature=params["temperature"],
            top_p=params["top_p"],
            top_k=params["top_k"],
            repetition_penalty=1.05,
            eos_token_id=params["eos_token_id"],
            pad_token_id=params["pad_token_id"],
            no_repeat_ngram_size=3,
        )
        res_arr = {}
        for q, a in zip(prompts, res):
            # print(f"问题内容：{q}")
            text = a[0]['generated_text'][-1]['content']
            ans = re.sub(r'<think>.*?</think>\s*', '', text, flags=re.DOTALL).strip()
            res_arr[q]= ans
            # print(f"回答内容：{ans}")
        return res_arr

    def _merge_params(self, kwargs: dict):
        """
        合并默认参数与方法参数,通过这个方法 可以过滤掉无效的参数
        """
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


if __name__ == '__main__':
    model_name = "Qwen/Qwen3-0.6B"
    llm = LLMservice(model_name)

    q = "你是谁？"
    print(llm.infer(q))

    q_arr = [
        "解释什么是 transformer",
        "什么是 attention",
    ]
    print(llm.batch_infer(q_arr))
