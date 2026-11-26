# 扫地机器人 RAG Agent 智能客服

一个基于通义千问、LangChain、FastAPI、Streamlit 和 ChromaDB 的扫地机器人知识问答项目。项目同时提供纯 RAG 与 ReAct Agent 两种回答模式，并支持流式输出、多轮会话、工具调用和资料引用。

## 功能

- 纯 RAG：从本地知识库检索资料后生成回答。
- ReAct Agent：按问题需要调用知识检索、天气、用户信息和报告工具。
- 流式页面：Streamlit 页面逐段展示模型输出。
- 多轮对话：按 `session_id` 保存当前进程内的最近会话。
- 引用返回：API 返回与回答中 `[1]`、`[2]` 编号对应的资料来源。
- 可选重排：支持 BGE 重排模型，并在重排失败时回退到向量检索顺序。

## 项目结构

```text
github_project/
├─ agent/                  # Agent、工具与中间件
├─ api/                    # FastAPI 路由与请求响应模型
├─ config/                 # 模型、检索、提示词和业务配置
├─ data/external/          # 可重建向量库的原始知识文档
├─ model/                  # 通义千问与 Embedding 模型工厂
├─ prompts/                # 系统、RAG、查询改写和报告提示词
├─ rag/                    # 向量入库、检索、重排与回答生成
├─ tests/                  # 不依赖真实模型接口的离线测试
├─ utils/                  # 配置、日志、路径和文档处理工具
├─ app.py                  # Streamlit 页面入口
├─ api/main.py             # FastAPI 服务入口
├─ rebuild_knowledge_base.py
├─ requirements.txt
└─ requirements-rerank.txt
```

## 环境要求

- Python 3.11 或更高版本，推荐 Python 3.12。
- 可访问 DashScope 的网络环境。
- 一个有效的 `DASHSCOPE_API_KEY`。

## 快速开始

1. 创建并激活虚拟环境。

   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```

2. 安装依赖。

   ```powershell
   python -m pip install -r requirements.txt
   ```

3. 创建本地环境变量文件。

   ```powershell
   Copy-Item .env.example .env
   ```

   在 `.env` 中填写：

   ```dotenv
   DASHSCOPE_API_KEY=your_real_key
   ```

4. 首次运行或修改文档切块配置后，重建知识库。

   ```powershell
   python rebuild_knowledge_base.py
   ```

   命令会在本地生成 `chroma_db/` 和 `md5.text`。这两个路径属于运行数据，已被 `.gitignore` 排除。

5. 启动 FastAPI 服务。

   ```powershell
   python -m api.main
   ```

   接口文档地址：<http://127.0.0.1:8000/docs>

6. 启动 Streamlit 页面。

   ```powershell
   streamlit run app.py
   ```

## API 调用

```powershell
$body = @{
    question   = "小户型适合哪种扫地机器人？"
    session_id = "demo-user"
    top_k      = 3
    use_agent  = $false
} | ConvertTo-Json

Invoke-RestMethod `
    -Uri "http://127.0.0.1:8000/chat/ask" `
    -Method Post `
    -ContentType "application/json" `
    -Body $body
```

`use_agent=false` 时执行“检索 + 总结”；`use_agent=true` 时启用 Agent 工具调用。响应中的 `reference_docs` 与回答里的引用编号一一对应。

## 配置说明

- `config/rag.yml`：对话模型、Embedding 模型和查询改写。
- `config/chroma.yml`：检索方式、返回数量、文档切块和可选重排。
- `config/agent.yml`：示例用户使用记录路径。
- `config/prompts.yml`：各类提示词文件路径。
- `data/external/`：原始知识文档。修改文档后应重新运行重建脚本。

## 可选重排

默认关闭重排，以减少首次下载和运行成本。启用步骤如下：

1. 安装可选依赖。

   ```powershell
   python -m pip install -r requirements-rerank.txt
   ```

2. 把 `config/chroma.yml` 中的 `enable_rerank` 改为 `true`。
3. 首次运行会下载 `BAAI/bge-reranker-base` 模型。

重排模型加载或推理失败时，系统会自动使用原始向量检索结果。

## 测试

安装测试依赖并运行离线测试：

```powershell
python -m pip install -r requirements-dev.txt
python -m pytest -q
```

测试中的模型响应和业务服务使用替身对象，不需要真实 API 密钥，也不会调用外部模型接口。

## 数据说明

`get_weather`、`get_user_location` 和 `get_user_id` 返回演示数据，`data/external/record.csv` 也是示例记录。接入生产系统时，应改为从正式天气服务、登录态和业务数据库中获取数据。

## 上传到 GitHub

提交前确认 `.env`、`logs/`、`chroma_db/` 和 `md5.text` 没有进入暂存区。

```powershell
git init
git add .
git status
git commit -m "Initial commit"
git branch -M main
git remote add origin https://github.com/<your-account>/<your-repository>.git
git push -u origin main
```
