import os
import logging
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from openai import OpenAI
from dotenv import load_dotenv

# 1. 配置日志，方便在终端看到 Agent 的调用过程
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# 2. 加载环境变量
load_dotenv()

# 校验必要的 Key 是否存在
API_KEY = os.getenv("DASHSCOPE_API_KEY")
BASE_URL = os.getenv("DASHSCOPE_BASE_URL", "https://dashscope.aliyuncs.com/compatible-mode/v1")
MODEL = os.getenv("QWEN_MODEL", "qwen-plus")

if not API_KEY:
    logger.error("❌ 未检测到 DASHSCOPE_API_KEY，请检查 .env 文件")

# 3. 初始化客户端
client = OpenAI(
    api_key=API_KEY,
    base_url=BASE_URL,
)

app = FastAPI(title="Henry's Qwen Agent API")

class ChatRequest(BaseModel):
    message: str

@app.get("/health")
def health():
    """健康检查，顺便确认环境变量是否加载成功"""
    return {
        "status": "up", 
        "model": MODEL,
        "base_url": BASE_URL
    }

@app.post("/chat")
async def chat(req: ChatRequest):
    """
    对接通义千问的 Chat 接口
    """
    if not req.message:
        raise HTTPException(status_code=400, detail="Message cannot be empty")

    try:
        logger.info(f"发送请求到 Qwen: {req.message[:20]}...")
        
        resp = client.chat.completions.create(
            model=MODEL,
            messages=[
                {"role": "system", "content": "You are a helpful agent assistant."},
                {"role": "user", "content": req.message},
            ],
            temperature=0.2,
            # 建议加上 timeout 防止长连接挂死
            timeout=60.0 
        )
        
        answer = resp.choices[0].message.content
        logger.info("✅ 请求成功")
        return {"output": answer}

    except Exception as e:
        logger.error(f"❌ 请求失败: {str(e)}")
        raise HTTPException(status_code=500, detail=f"AI Service Error: {str(e)}")

# 启动建议：
# uvicorn app:app --host 0.0.0.0 --port 8000 --reload