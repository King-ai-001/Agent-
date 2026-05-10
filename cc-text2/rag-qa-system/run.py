"""
启动脚本 — 设置 Python 路径后启动服务
用法: python run.py
"""
import sys
import os

# 将 .venv 目录加入 Python 搜索路径（我们在那里安装了依赖）
venv_path = os.path.join(os.path.dirname(__file__), ".venv")
if os.path.exists(venv_path):
    sys.path.insert(0, venv_path)

# 运行 main.py
import main
