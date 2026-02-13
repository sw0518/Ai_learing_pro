import asyncio
import aiohttp
import time


# 测试用例：并发调用 infer 接口
async def call_infer(session, url, prompt, user_id):
    start_time = time.time()
    try:
        # 发送 POST 请求，请求体为 {"prompt": prompt}
        async with session.post(url, json={"prompt": prompt}) as response:
            end_time = time.time()
            response_time = end_time - start_time

            # 解析响应
            if response.status == 200:
                data = await response.json()
                result = data.get("result", "未知结果")
                print(f"用户 {user_id} 请求耗时: {response_time:.4f} 秒, 结果: {result}")
                return response_time, result
            else:
                error_msg = await response.text()
                print(f"用户 {user_id} 请求失败，状态码: {response.status}, 错误信息: {error_msg}")
                return response_time, None
    except asyncio.TimeoutError:
        end_time = time.time()
        response_time = end_time - start_time
        print(f"用户 {user_id} 请求超时，耗时: {response_time:.4f} 秒")
        return response_time, None
    except Exception as e:
        end_time = time.time()
        response_time = end_time - start_time
        print(f"用户 {user_id} 请求异常，耗时: {response_time:.4f} 秒, 错误: {e}")
        return response_time, None


async def run_concurrent_tests(n_users, base_url, prompt):
    url = f"{base_url}/infer"
    async with aiohttp.ClientSession() as session:
        tasks = [call_infer(session, url, prompt[i], i) for i in range(n_users)]
        results = await asyncio.gather(*tasks)
        return results


if __name__ == "__main__":
    n_users = 10  # 并发用户数
    base_url = "http://127.0.0.1:9000"  # API 服务地址（注意端口号）
    # 定义三个不同长度的 prompt
    prompts = [
        "你好！你是谁",  # 短 prompt
        "你好啊，你是谁！能告诉我一些有趣的事情吗？",  # 中等长度 prompt
        "你好啊，你是谁！我最近在学习人工智能，想了解一些关于自然语言处理的知识，你能帮我介绍一下吗？希望你讲的详细一下，我准备进行学习，最好能给我列出一个学习计划 。"  # 长 prompt
    ]

    print(f"开始并发测试，用户数: {n_users}")
    start_total = time.time()

    # 循环使用 prompts
    selected_prompts = [prompts[i % len(prompts)] for i in range(n_users)]
    results = asyncio.run(run_concurrent_tests(n_users, base_url, selected_prompts))

    end_total = time.time()

    total_time = end_total - start_total
    print(f"\n总耗时: {total_time:.4f} 秒")
    print("各用户请求详情:")
    for i, (response_time, result) in enumerate(results):
        print(f"用户 {i}: 响应时间 {response_time:.4f} 秒, 结果: {result}")
