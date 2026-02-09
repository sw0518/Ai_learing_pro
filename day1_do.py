# 学习使用transformers加载模型并且实现推理对话，不使用其他的框架

# 导入所需的库
from modelscope import snapshot_download  # 用于从ModelScope下载预训练模型
from transformers import AutoModelForCausalLM, AutoTokenizer  # 用于加载模型和分词器
import torch  # PyTorch库，用于张量操作和GPU加速

# 下载指定的预训练模型到本地目录
model_dir = snapshot_download(model_id='Qwen/Qwen3-0.6B')

# 加载分词器（Tokenizer），将文本输入的内容转换成大模型能理解的token序列
# trust_remote_code=True 允许加载远程代码（某些自定义模型可能需要）
tokenizer = AutoTokenizer.from_pretrained(model_dir, trust_remote_code=True)

# 加载预训练好的因果语言模型（Causal Language Model）
# trust_remote_code=True 同样允许加载远程代码
# torch_dtype=torch.float16 使用半精度浮点数以节省显存
# device_map='cuda:0' 将模型加载到GPU上（第一个GPU）
model = AutoModelForCausalLM.from_pretrained(model_dir, trust_remote_code=True, torch_dtype=torch.float16, device_map='cuda:0')

# 定义输入提示词（Prompt），作为模型生成文本的起点
prompt = "你有什么想说的吗!"

# 使用分词器将提示词转换为模型可处理的张量格式
# return_tensors='pt' 表示返回PyTorch张量
# .to('cuda:0') 将数据移动到GPU上
input_ids = tokenizer(prompt, return_tensors='pt').to('cuda:0')

# 设置请求时候的参数
input_ids[""] = 1



# 获取输入序列的长度（即token的数量），用于后续截取生成部分
input_length = input_ids['input_ids'].shape[1]

# 禁用梯度计算（推理阶段不需要反向传播）
with torch.no_grad():
    # 调用模型的generate方法生成文本
    # **input_ids 解包输入张量作为参数
    # max_new_tokens=200 控制生成的最大新token数量为200
    # temperature=0.7 调节生成文本的随机性（值越低越确定，越高越多样）
    output = model.generate(
        **input_ids,
        max_new_tokens=200,
        temperature=0.7
    )

# 解码生成的token序列，只保留模型新生成的部分（去掉输入部分）
# output[0] 表示取batch维度的第一个样本
# [input_length:] 截取生成部分（跳过输入部分）
# skip_special_tokens=True 跳过特殊token（如<pad>等），使输出更干净
result = tokenizer.decode(output[0][input_length:], skip_special_tokens=True)

# 打印最终生成的文本
print(result)
