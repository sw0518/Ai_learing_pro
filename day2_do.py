from modelscope import snapshot_download
from transformers import AutoTokenizer,AutoModelForCausalLM
import torch

# 下载指定的预训练模型到本地目录
model_dir = snapshot_download(model_id='Qwen/Qwen3-0.6B')

# 加载分词器
tokenizers = AutoTokenizer.from_pretrained(model_dir)

# 加载预训练模型
model = AutoModelForCausalLM.from_pretrained(model_dir,device_map='cuda:0')

prompt = "你是一个 Java 后端专家，请解释什么是线程池，并举一个实际应用场景。"

inputs = tokenizers(prompt,return_tensors='pt').to('cuda:0')
inputs["max_new_tokens"]=300
inputs["temperature"]=1.0
inputs["top_p"]=0.95
# inputs["top_k"]=30
inputs["repetition_penalty"]=1.05
inputs["do_sample"]=False
with torch.no_grad():
    outputs = model.generate(**inputs)

input_len = inputs["input_ids"].shape[1]
res = tokenizers.decode(outputs[0],skip_special_tokens=True)
print(res)

