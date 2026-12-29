# 在已激活 local_llm 环境的 PowerShell 中运行：.\run_chat.ps1
Set-Location $PSScriptRoot
python -m streamlit run app.py --server.address 127.0.0.1 --server.port 8501
