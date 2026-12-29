"""Windows 本地多模型聊天：Streamlit + Ollama（含 Qwen3-VL 图片问答）。

运行：python -m streamlit run app.py --server.address 127.0.0.1 --server.port 8501
"""

import base64
from io import BytesIO
import json

from PIL import Image, ImageOps, UnidentifiedImageError
import requests
import streamlit as st

OLLAMA_API = "http://127.0.0.1:11434"
DEFAULT_MODEL = "qwen3-vl:4b"
MAX_IMAGE_BYTES = 10 * 1024 * 1024
MAX_IMAGE_PIXELS = 40_000_000
SYSTEM_PROMPT = (
    "你是一名严谨、简洁的中文 AI 助手。优先使用简体中文回答。"
    "对于不确定的问题说明局限，编程问题尽量给出可执行示例。"
    "收到图片时，应依据图片内容回答；看不清的文字或细节不要猜测。"
)

st.set_page_config(page_title="本地多模态 AI 聊天", page_icon="💬", layout="centered")
st.title("本地多模态 AI 聊天")
st.caption("Ollama · 本地推理 · 支持文本对话与 Qwen3-VL 图片问答")


def load_models():
    """从本地 Ollama 自动读取聊天模型，不包含 embedding 模型。"""
    resp = requests.get(f"{OLLAMA_API}/api/tags", timeout=8)
    resp.raise_for_status()
    entries = resp.json().get("models", [])
    names = [m.get("name") or m.get("model") for m in entries]
    return sorted(n for n in names if n and "embed" not in n.lower())


def is_vision_model(model):
    """仅为明确支持图片输入的模型开启图片组件。"""
    name = model.lower()
    return name.startswith(("qwen3-vl:", "qwen2.5vl:", "llava:", "llava-llama3:", "minicpm-v:"))


def encode_image(uploaded_file, max_side):
    """校验并缩放图片，转 JPEG、剥离元数据，返回适合 Ollama 的 Base64 字符串。"""
    raw = uploaded_file.getvalue()
    if not raw:
        raise ValueError("图片文件为空。")
    if len(raw) > MAX_IMAGE_BYTES:
        raise ValueError("图片大于 10MB，请压缩后重新上传。")

    with Image.open(BytesIO(raw)) as opened:
        if opened.width * opened.height > MAX_IMAGE_PIXELS:
            raise ValueError("图片像素过多（超过 4000 万），请先缩小图片。")
        image = ImageOps.exif_transpose(opened)
        # PNG / WEBP 透明像素统一合成为白色，避免 JPG 变为黑底。
        if image.mode in ("RGBA", "LA") or "transparency" in image.info:
            rgba = image.convert("RGBA")
            background = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
            background.alpha_composite(rgba)
            image = background.convert("RGB")
        else:
            image = image.convert("RGB")
        image.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
        output = BytesIO()
        image.save(output, format="JPEG", quality=88, optimize=True)
        return base64.b64encode(output.getvalue()).decode("ascii")


def recent_api_messages(history):
    """仅发送最近 12 条消息，并在其中最多保留最后一张图片，控制视觉上下文开销。"""
    selected = history[-12:]
    last_image_index = None
    for i, msg in enumerate(selected):
        if msg.get("images"):
            last_image_index = i

    result = []
    for i, msg in enumerate(selected):
        api_msg = {"role": msg["role"], "content": msg["content"]}
        if i == last_image_index and msg.get("images"):
            api_msg["images"] = msg["images"]
        result.append(api_msg)
    return result


def generate_chunks(model, messages, *, context, max_tokens, thinking):
    """流式输出 Ollama 的最终回答；不展示单独返回的思考字段。"""
    payload = {
        "model": model,
        "messages": [{"role": "system", "content": SYSTEM_PROMPT}] + messages,
        "stream": True,
        "think": thinking,
        "keep_alive": "5m",
        "options": {
            "num_ctx": context,
            "num_predict": max_tokens,
            "temperature": 0.7,
        },
    }
    with requests.post(
        f"{OLLAMA_API}/api/chat", json=payload, stream=True, timeout=(15, 600)
    ) as resp:
        resp.raise_for_status()
        for line in resp.iter_lines():
            if not line:
                continue
            obj = json.loads(line)
            if obj.get("error"):
                raise RuntimeError(obj["error"])
            content = obj.get("message", {}).get("content", "")
            if content:
                yield content


def display_message(msg):
    if msg.get("content"):
        st.markdown(msg["content"])
    if msg.get("images"):
        for encoded in msg["images"]:
            st.image(base64.b64decode(encoded), width=360)


def export_history(history):
    """只导出文字和图片标记，避免把大量 Base64 图片写进 JSON。"""
    return [
        {
            "role": msg["role"],
            "content": msg["content"],
            "has_image": bool(msg.get("images")),
            **({"image_name": msg["image_name"]} if msg.get("image_name") else {}),
        }
        for msg in history
    ]


if "histories" not in st.session_state:
    st.session_state.histories = {}
if "image_upload_serial" not in st.session_state:
    st.session_state.image_upload_serial = 0

try:
    models = load_models()
except (requests.RequestException, ValueError) as error:
    st.error("无法连接本机 Ollama。请先确认 Ollama 正在运行。")
    st.code("ollama --version\nollama list", language="powershell")
    with st.expander("错误详情"):
        st.text(str(error))
    st.stop()

if not models:
    st.warning("尚未发现可用的聊天模型。")
    st.code("ollama list\nollama pull qwen3-vl:4b", language="powershell")
    st.stop()

with st.sidebar:
    st.header("模型设置")
    default = models.index(DEFAULT_MODEL) if DEFAULT_MODEL in models else 0
    model = st.selectbox("聊天模型", models, index=default)
    vision = is_vision_model(model)

    context = st.select_slider(
        "上下文长度", options=[1024, 2048, 4096], value=4096 if vision else 2048
    )
    max_tokens = st.select_slider(
        "单次生成 Token 上限", options=[128, 256, 512, 768, 1024], value=512
    )
    thinking = st.checkbox("启用思考模式（可能明显变慢）", value=False)
    if vision:
        image_max_side = st.select_slider(
            "图片最长边（像素）", options=[768, 1024, 1280, 1600], value=1280
        )
        st.caption("RTX 3050 4GB 会部分使用 CPU；如遇显存不足，调低图片边长和上下文。")
    else:
        image_max_side = 1280
        st.caption("当前模型仅供文本对话。显存紧张时，建议关闭思考模式。")

    history = st.session_state.histories.setdefault(model, [])
    if st.button("清空当前模型会话", use_container_width=True):
        st.session_state.histories[model] = []
        st.session_state.image_upload_serial += 1
        st.rerun()

    if history:
        st.download_button(
            "导出当前会话（文字 JSON）",
            data=json.dumps(export_history(history), ensure_ascii=False, indent=2),
            file_name="chat_history.json",
            mime="application/json",
            use_container_width=True,
        )
    st.caption("聊天历史仅在本次网页会话中保存；导出 JSON 不包含图片文件。")

if vision:
    st.info("已选择视觉语言模型：可上传图片后输入问题，也可以直接进行文本聊天。")
else:
    st.caption("当前为文本模型；如需识别图片，请在左侧选择 qwen3-vl:4b。")

for msg in history:
    with st.chat_message(msg["role"]):
        display_message(msg)

uploaded_image = None
if vision:
    uploaded_image = st.file_uploader(
        "添加图片（可选）",
        type=["jpg", "jpeg", "png", "webp"],
        key=f"image_{model}_{st.session_state.image_upload_serial}",
        help="每条消息支持一张图片，最多 10MB；发送后上传框会清空。",
    )
    if uploaded_image is not None:
        st.caption(f"已选择：{uploaded_image.name}（{uploaded_image.size / 1024 / 1024:.2f} MB）")
        if uploaded_image.size > MAX_IMAGE_BYTES:
            st.warning("文件超过 10MB，发送前需要换一张更小的图片。")
        else:
            try:
                st.image(uploaded_image, width=320)
            except Exception:
                st.warning("无法预览此图片，可能不是有效的图片文件。")

prompt = st.chat_input("输入文字，或者上传图片后提问")
if prompt:
    user_message = {"role": "user", "content": prompt}
    if vision and uploaded_image is not None:
        try:
            encoded = encode_image(uploaded_image, image_max_side)
        except (OSError, ValueError, UnidentifiedImageError) as error:
            st.error(f"图片处理失败：{error}")
            st.stop()
        user_message["images"] = [encoded]
        user_message["image_name"] = uploaded_image.name

    history.append(user_message)
    # 使用新 key 清空图片选择，避免下一条文字消息重复附带之前的图片。
    if uploaded_image is not None:
        st.session_state.image_upload_serial += 1

    with st.chat_message("user"):
        display_message(user_message)

    with st.chat_message("assistant"):
        try:
            answer = st.write_stream(
                generate_chunks(
                    model,
                    recent_api_messages(history),
                    context=context,
                    max_tokens=max_tokens,
                    thinking=thinking,
                )
            )
        except (requests.RequestException, ValueError, RuntimeError) as error:
            st.error(f"生成失败：{error}")
            st.caption("检查 Ollama 是否正常运行；如果资源不足，请降低上下文或图片分辨率。")
        else:
            if answer:
                history.append({"role": "assistant", "content": answer})
            else:
                st.warning("未得到最终回答；可关闭思考模式或提高 Token 上限后重试。")
