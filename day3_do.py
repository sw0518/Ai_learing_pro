from modelscope import snapshot_download
from transformers import AutoTokenizer, AutoModelForCausalLM
import torch

model_dir = snapshot_download(model_id='Qwen/Qwen3-0.6B')
# 加载分词器 不需要放在GPU里面
tokenizers = AutoTokenizer.from_pretrained(model_dir)

# 加载预训练模型
model = AutoModelForCausalLM.from_pretrained(model_dir, device_map='cuda:0')


def qwen_generate(prompt):
    # input_ids = tokenizers(prompt, return_tensors='pt').to('cuda:0')
    system = "回答必须简洁、准确，不允许猜测。如果不知道，请明确说不知道。"
    # messages = [
    #     {"role": "system", "content": system_prompt},
    #     {"role": "user", "content": prompt}
    # ]
    instruction = """请严格输出 JSON，不要包含任何解释性文字：
{
  "definition": "...",
  "usage": "...",
  "example": "..."
}"""
    PROMPT_TEMPLATE = f"""
    System:
    {system}

    User:
    {prompt}

    Assistant:
    {instruction}
    """
    # input_ids = tokenizers.apply_chat_template(messages, tokenize=True,add_generation_prompt=True,return_tensors='pt').to('cuda:0')
    # input_ids = tokenizers(text, return_tensors='pt').to('cuda:0')
    # len = input_ids["input_ids"].shape[1]

    input_ids = tokenizers(PROMPT_TEMPLATE,return_tensors='pt').to("cuda:0")
    with torch.no_grad():
        outputs = model.generate(
            **input_ids,
            max_new_tokens=500,
            temperature=0.7,
            do_sample=True,
            top_p=0.9,
            repetition_penalty=1.05,
            eos_token_id=tokenizers.eos_token_id,
            pad_token_id=tokenizers.eos_token_id,
            no_repeat_ngram_size=3
        )
    res = tokenizers.decode(outputs[0], skip_special_tokens=True)
    return res


if __name__ == '__main__':
    prompt = "红啥肉该如何做？"
    p1 = qwen_generate(prompt)
    print(f"prompt1返回的结果：{p1}")

