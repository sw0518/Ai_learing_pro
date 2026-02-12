from contextlib import asynccontextmanager

import torch
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import asyncio
import uvicorn
from chat_demo.model import load_model  # 假设你的模型代码在 chat_demo/model.py 中

# 全局模型实例
model = None


# Lifespan 事件处理器
@asynccontextmanager
async def lifespan(app: FastAPI):
    global model
    # 启动时加载模型
    print("正在加载模型...")
    model = load_model(
        model_name="Qwen/Qwen3-4B-Instruct-2507",  # 替换为实际模型名称
        max_batch_size=8,
        max_wait_time=0.5,
        top_k=30,
        top_p=0.9,
        temperature=0.7,
        max_new_tokens=500
    )
    # asyncio.create_task(model.batch_worker())
    # 启动 async worker
    worker_task = asyncio.create_task(model.batch_worker())
    print("模型加载完成！")

    yield  # 应用运行期间
    # ====== 优雅关闭 ======
    print("正在关闭服务...")

    if worker_task:
        worker_task.cancel()
        try:
            await worker_task
        except asyncio.CancelledError:
            print("Worker 已成功关闭")
    # 关闭时清理资源
    if model:
        print("正在清理模型资源...")
        del model
        model = None
        print("模型资源已清理！")


# 初始化 FastAPI 应用
app = FastAPI(lifespan=lifespan)


# 定义请求体模型
class InferRequest(BaseModel):
    prompt: str  # 用户输入的提示文本


# 定义响应体模型
class InferResponse(BaseModel):
    result: str  # 模型生成的结果


# 异步接口：调用 async_infer 方法
@app.post("/infer", response_model=InferResponse)
async def infer_endpoint(request: InferRequest):
    global model
    if model is None:
        raise HTTPException(status_code=500, detail="模型未加载，请稍后再试！")

    try:
        # 调用模型的 async_infer 方法
        messages = [
            {"role": "system", "content": "你是一个AI助手，回答简洁准确，不要编造。"},
            {"role": "user", "content": request.prompt}
        ]

        result = await model.async_infer(prompt=messages)
        return InferResponse(result=result)
    except Exception as e:
        # 捕获异常并返回错误信息
        raise HTTPException(status_code=500, detail=f"推理失败: {str(e)}")

@app.get("/metrics")
async def metrics():
    avg_latency = 0
    if model.total_requests > 0:
        avg_latency = model.total_latency / model.total_requests

    return {
        "total_requests": model.total_requests,
        "avg_latency": avg_latency,
        "queue_size": model._request_queue.qsize(),
        "gpu_memory_allocated_MB": torch.cuda.memory_allocated() / 1024 / 1024,
    }


# 启动服务
if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=9000)
