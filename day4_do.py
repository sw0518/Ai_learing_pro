# 第4天学习
import re
import time

import torch
from modelscope import snapshot_download
from transformers import AutoTokenizer,AutoModelForCausalLM,pipeline

# 从modelscope中下载模型
model_dir = snapshot_download(model_id='Qwen/Qwen3-0.6B')

# 加载模型  加载到显存中
model = AutoModelForCausalLM.from_pretrained(model_dir).to("cuda:0")
# 加载分词器
tokenizer = AutoTokenizer.from_pretrained(model_dir)

pipe = pipeline(
    task="text-generation",
    model=model,
    tokenizer=tokenizer
)


# 标准化提示词生成器
def promptGenerate(prompt):
    #在类似qwen3这样的chat模型中，一般我们提供的prompt，也就是上下文要遵循训练时常用的格式

    messages = [
        {"role": "system", "content": "你是一个AI助手，回答简洁准确，不要编造。"},
        {"role": "user", "content": prompt}
    ]
    return messages

# 标准推理方法
def infer(fin_prompt):
    # 使用模型推理
    # # 1、 先生成规划范的提示词
    # fin_prompt = promptGenerate(prompt)

    # # 2、使用分词器将提示词转化成模型能识别的token，并且放在显存中
    # # input_ids = tokenizer(fin_prompt,return_tensors="pt").to("cuda:0")
    input_ids = tokenizer.apply_chat_template(
        fin_prompt,
        tokenizer=True,
        return_tensors="pt",
        add_generate_prompt=True,
    ).to("cuda:0")
    #
    # # 3、获取输入的最大长度，方便在生成的信息中只取回复的内容
    # # input_ids 是一个放在显存中的张量信息，
    # input_len = input_ids.shape[1]
    #
    # # 4、调用模型生成回复信息
    with torch.no_grad():
        input_out = model.generate(
            input_ids,
            max_new_tokens=500,
            do_sample=True,
            temperature=0.7,
            top_p=0.9,
            top_k=30,
            repetition_penalty=1.05,
            eos_token_id=tokenizer.eos_token_id,
            pad_token_id=tokenizer.eos_token_id,
            no_repeat_ngram_size=3
        )
    #
    # # 5、模型回复的内容是token，需要通过分词器转化成人能识别的字符串
    res = tokenizer.decode(input_out[0], skip_special_tokens=True)
    return res


    # 下面是用pipeline，来理解批量推理

def pipe_generate(message_inputs):
    start_time = time.time()
    # print(f'开始进行推理，开始时间：{time.time()}')
    outputs = pipe(
        message_inputs,
        truncation=True,
        max_length=500,
        do_sample=True,
        temperature=0.7,
        top_p=0.9,
        top_k=30,
        repetition_penalty=1.05,
        eos_token_id=tokenizer.eos_token_id,
        pad_token_id=tokenizer.eos_token_id,
        no_repeat_ngram_size=3
    )
    end_time = time.time()
    print(f'结束推理，结束时间：{time.time()}')
    # for q, a in zip(inputs, outputs):
    #     print(f"问题内容：{q}")
    #     text = a[0]['generated_text'][-1]['content']
    #     ans = re.sub(r'<think>.*?</think>\s*', '', text, flags=re.DOTALL).strip()
    #     print(f"回答内容：{ans}")
    # 计算推理耗时（单位：毫秒）
    inference_time_ms = (end_time - start_time) * 1000
    print(f'推理耗时：{inference_time_ms:.2f} 毫秒')
    return  inference_time_ms


def infer_generate(message_inputs):
    start_time = time.time()

    print(f'input_len：{len(message_inputs)}')
    for q in message_inputs:
        res = infer(q)

    end_time = time.time()
    print(f'结束推理，结束时间：{time.time()}')
    inference_time_ms = (end_time - start_time) * 1000
    return inference_time_ms



if __name__ == '__main__':
    # prompt = "中国春节都有哪些风俗习惯？"
    # res = infer(prompt)
    hot_input = [
        "现在是给刚启动的模型进行热身",
        "天气冷了，需要传羽绒服了我们",
    ]
    message_inputs = [
        promptGenerate(i) for i in hot_input
    ]
    hot_time = pipe_generate(message_inputs)

    print("热身结束**************************************************************************************")
    print("热身结束**************************************************************************************")


    inputs = [
        "解释什么是 transformer",
        "写一个 Python 冒泡排序",
        "什么是 CUDA",
        "LLM 为什么需要 KV Cache",
        "解释 top_p 和 temperature",
        "什么是 batch 推理",
        "GPU 和 CPU 的区别",
        "什么是 attention",
        "解释 pipeline 的作用",
        "什么是模型推理延迟"
    ]

    message_inputs = [
        promptGenerate(i) for i in inputs
    ]

    # pipe_time = pipe_generate(message_inputs)
    # print(f'使用批量推理消耗的推理时间pipe_time: {pipe_time}')
    print(f'下面使用单条推理消耗************************************************************')
    infer_time = infer_generate(message_inputs)
    print(f'使用单词轮流推理消耗的推理时间infer_time: {infer_time}')
