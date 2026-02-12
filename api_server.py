from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import asyncio
import uvicorn
from day6_do import LLMservice  # 导入你已有的 LLMservice 类

# 初始化 FastAPI 应用
app = FastAPI()

# 初始化 LLM 服务实例
llm_service = LLMservice(model_name="Qwen/Qwen3-0.6B")

# 定义请求体模型
class InferRequest(BaseModel):
    prompts: str  # 输入的提示词列表

# 定义响应体模型
class InferResponse(BaseModel):
    results: str  # 推理结果列表

# 异步接口：调用 async_batch_infer 处理推理请求
@app.post("/infer", response_model=InferResponse)
async def infer_endpoint(request: InferRequest):
    try:
        # 调用 async_batch_infer 方法进行推理
        results = await llm_service.async_infer(request.prompts)
        return InferResponse(results=results)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"推理失败: {str(e)}")

# 启动服务
if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=9000)
