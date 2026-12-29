# 深度学习第三次上机作业 · 本地多模态聊天

本次作业在第二次作业的纯文本聊天程序基础上，使用 Qwen3-VL 实现多模态问答。程序沿用 Streamlit 界面和 Ollama 本地推理接口，新增 Pillow 图片预处理，并按模型分别保存当前网页会话中的对话记录。

## 运行步骤

在本机安装 Python 和 Ollama，启动 Ollama 服务。打开本目录下的 PowerShell，激活所用的 Python 环境。首次运行时，安装依赖并下载模型。

```powershell
python -m pip install -r requirements.txt
ollama pull qwen3-vl:4b
```

运行启动脚本。

```powershell
.\run_chat.ps1
```

也可以直接运行主程序。

```powershell
python -m streamlit run app.py --server.address 127.0.0.1 --server.port 8501
```

## 使用方法

打开 [本地聊天页面](http://127.0.0.1:8501)，在侧边栏选择 `qwen3-vl:4b`。可直接输入文字，也可先上传一张 JPG、PNG 或 WebP 图片（最大 10 MB），再输入问题并按回车发送。例如，上传一张课程表后询问“周三上午有哪些课？”

聊天记录仅保存在当前网页会话中，可在侧边栏导出 JSON 文件。导出的记录包含文字、图片标记和文件名，不包含图片本身。
