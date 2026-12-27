"""智能客服系统前端：Streamlit + RAG（知识库问答、会话记录、向量库数据）。"""

import json
import os
from datetime import datetime

import pandas as pd
import streamlit as st

from rag_engine import RAGEngine

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
HISTORY_FILE = os.path.join(BASE_DIR, "data", "chat_history.json")

st.set_page_config(page_title="智能客服系统", page_icon="🤖", layout="wide")

THEME_CSS = """
<style>
:root {
  --brand: #4f7cff;
  --brand2: #6a5bff;
  --violet: #8b5cf6;
  --ink: #16203c;
  --muted: #6b7590;
  --line: #e7ecf8;
  --card: #ffffff;
}

html, body, [data-testid="stAppViewContainer"], [data-testid="stSidebar"] {
  font-family: "Segoe UI", "Microsoft YaHei", "PingFang SC", sans-serif;
  color: var(--ink);
}
/* 保留 Material 图标字体，避免图标显示成文字 */
[data-testid="stIconMaterial"] {
  font-family: "Material Symbols Rounded", "Material Icons" !important;
}

.stApp {
  background:
    radial-gradient(900px 380px at 88% -60px, rgba(139, 92, 246, 0.10), transparent 70%),
    radial-gradient(700px 300px at 5% -80px, rgba(79, 124, 255, 0.12), transparent 70%),
    linear-gradient(180deg, #f6f8ff 0%, #fbfcff 340px, #ffffff 100%);
}
[data-testid="stHeader"] { background: transparent; }
[data-testid="stToolbar"], #MainMenu, footer { visibility: hidden; }
.block-container { padding-top: 1.9rem; padding-bottom: 2.4rem; max-width: 1320px; }

@keyframes riseIn {
  from { opacity: 0; transform: translateY(10px); }
  to { opacity: 1; transform: translateY(0); }
}

/* ---------------- 顶部横幅 ---------------- */
.hero {
  position: relative;
  overflow: hidden;
  border-radius: 22px;
  padding: 30px 34px 26px;
  color: #fff;
  background: radial-gradient(130% 160% at 0% 0%, #4f7cff 0%, #6a5bff 46%, #8b5cf6 100%);
  box-shadow: 0 20px 46px rgba(79, 124, 255, 0.28);
  animation: riseIn .5s ease both;
}
.hero::before {
  content: "";
  position: absolute; inset: 0;
  background-image: linear-gradient(rgba(255,255,255,.07) 1px, transparent 1px),
                    linear-gradient(90deg, rgba(255,255,255,.07) 1px, transparent 1px);
  background-size: 26px 26px;
  mask-image: radial-gradient(120% 120% at 100% 0%, #000 20%, transparent 75%);
}
.hero::after {
  content: "";
  position: absolute; right: -80px; top: -110px;
  width: 300px; height: 300px; border-radius: 50%;
  background: rgba(255, 255, 255, 0.16);
}
.hero-main { position: relative; z-index: 1; }
.hero h1 { margin: 0 0 8px; font-size: 30px; font-weight: 700; letter-spacing: .6px; }
.hero p { margin: 0; font-size: 13.5px; opacity: .93; }
.hero .chips { margin-top: 16px; display: flex; gap: 10px; flex-wrap: wrap; }
.hero .chip {
  padding: 5px 13px; border-radius: 999px; font-size: 12.5px;
  background: rgba(255, 255, 255, .18);
  border: 1px solid rgba(255, 255, 255, .34);
}
.hero .badge {
  position: absolute; right: 26px; top: 24px; z-index: 2;
  padding: 6px 14px; border-radius: 999px; font-size: 12px; letter-spacing: .4px;
  background: rgba(9, 16, 42, .28); border: 1px solid rgba(255, 255, 255, .30);
}

/* ---------------- 流程条 ---------------- */
.pipeline { display: flex; align-items: stretch; gap: 10px; margin: 16px 0 4px; flex-wrap: wrap; }
.pipe-step {
  flex: 1 1 0; min-width: 150px;
  background: var(--card); border: 1px solid var(--line); border-radius: 14px;
  padding: 12px 14px; box-shadow: 0 6px 16px rgba(21, 41, 92, .05);
  transition: transform .18s ease, box-shadow .18s ease;
}
.pipe-step:hover { transform: translateY(-2px); box-shadow: 0 12px 26px rgba(21, 41, 92, .09); }
.pipe-step .no {
  display: inline-flex; align-items: center; justify-content: center;
  width: 20px; height: 20px; border-radius: 7px; font-size: 11px; font-weight: 700;
  color: #fff; background: linear-gradient(135deg, var(--brand), var(--violet));
  margin-right: 6px;
}
.pipe-step b { font-size: 13px; }
.pipe-step span { display: block; margin-top: 4px; font-size: 11.5px; color: var(--muted); }

/* ---------------- KPI 卡片 ---------------- */
.kpi {
  background: var(--card); border: 1px solid var(--line); border-radius: 16px;
  padding: 16px 18px; box-shadow: 0 8px 22px rgba(21, 41, 92, .055);
  display: flex; align-items: center; gap: 14px;
  transition: transform .18s ease, box-shadow .18s ease;
  animation: riseIn .5s ease both;
}
.kpi:hover { transform: translateY(-3px); box-shadow: 0 16px 34px rgba(21, 41, 92, .10); }
.kpi .ico {
  width: 42px; height: 42px; border-radius: 13px; display: flex;
  align-items: center; justify-content: center; font-size: 19px;
  background: linear-gradient(135deg, rgba(79,124,255,.14), rgba(139,92,246,.16));
}
.kpi .val { font-size: 24px; font-weight: 700; line-height: 1.15; }
.kpi .lbl { font-size: 12.5px; color: var(--muted); margin-top: 2px; }

/* ---------------- 区块标题 ---------------- */
.section { display: flex; align-items: center; gap: 10px; margin: 6px 0 12px; }
.section .bar {
  width: 4px; height: 20px; border-radius: 4px;
  background: linear-gradient(180deg, var(--brand), var(--violet));
}
.section h3 { margin: 0; font-size: 17px; font-weight: 650; }
.section small { color: var(--muted); font-size: 12.5px; }

/* ---------------- 页签 ---------------- */
[data-testid="stTabs"] [data-baseweb="tab-list"] {
  gap: 6px; padding: 6px; border-radius: 16px;
  background: #eef2fb; border: 1px solid #e4eaf8;
}
[data-testid="stTabs"] [data-baseweb="tab"] {
  border-radius: 12px; padding: 8px 16px; color: var(--muted);
  background: transparent; border: none;
}
[data-testid="stTabs"] [aria-selected="true"] {
  background: #fff; color: var(--brand); font-weight: 650;
  box-shadow: 0 4px 12px rgba(79, 124, 255, .14);
}
[data-testid="stTabs"] [data-baseweb="tab-highlight"] { display: none; }

/* ---------------- 对话 ---------------- */
[data-testid="stChatMessage"] {
  background: var(--card); border: 1px solid #eceff8; border-radius: 18px;
  padding: 14px 18px; box-shadow: 0 6px 18px rgba(21, 41, 92, .05);
  animation: riseIn .35s ease both;
}
[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) {
  background: linear-gradient(135deg, #4f7cff 0%, #6a5bff 100%);
  border-color: transparent;
  box-shadow: 0 10px 24px rgba(79, 124, 255, .28);
}
[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) p,
[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) li { color: #fff; }
[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) [data-testid="stChatMessageAvatarUser"] {
  background: rgba(255, 255, 255, .22);
}

[data-testid="stChatInput"] {
  background: #fff; border: 1px solid #dde4f6; border-radius: 16px;
  box-shadow: 0 12px 30px rgba(21, 41, 92, .08);
}
[data-testid="stChatInput"]:focus-within {
  border-color: #b9c9ff; box-shadow: 0 12px 30px rgba(79, 124, 255, .16);
}

/* ---------------- 其它组件 ---------------- */
[data-testid="stExpander"] { background: #fff; border: 1px solid var(--line); border-radius: 14px; }
[data-testid="stExpander"] summary { font-weight: 600; font-size: 13.5px; }
[data-testid="stDataFrame"] {
  border: 1px solid var(--line); border-radius: 14px; overflow: hidden;
  box-shadow: 0 8px 22px rgba(21, 41, 92, .05);
}
[data-testid="stCode"], [data-testid="stJson"] { border-radius: 14px; }

[data-testid="stSidebar"] {
  background: linear-gradient(180deg, #f5f8ff 0%, #eef3ff 100%);
  border-right: 1px solid #e5ebf8;
}
.brand {
  border-radius: 16px; padding: 16px 18px; color: #fff; margin-bottom: 14px;
  background: linear-gradient(135deg, #4f7cff, #8b5cf6);
  box-shadow: 0 12px 26px rgba(79, 124, 255, .25);
}
.brand .t { font-size: 15px; font-weight: 700; }
.brand .s { font-size: 11.5px; opacity: .9; margin-top: 3px; }
.side-stat {
  display: flex; justify-content: space-between; align-items: center;
  background: #fff; border: 1px solid var(--line); border-radius: 12px;
  padding: 9px 12px; margin-bottom: 8px; font-size: 12.5px;
  box-shadow: 0 4px 12px rgba(21, 41, 92, .04);
}
.side-stat b { font-size: 15px; color: var(--brand2); }
.side-note { font-size: 11.5px; color: var(--muted); line-height: 1.7; }
.side-note code { background: #eef2fb; border-radius: 6px; padding: 1px 5px; }

[data-testid="stSidebar"] .stButton > button {
  border-radius: 11px; border: 1px solid #dde5f7; background: #fff;
  font-size: 13px; transition: all .18s ease;
}
[data-testid="stSidebar"] .stButton > button:hover {
  border-color: #b9c9ff; color: var(--brand); box-shadow: 0 6px 16px rgba(79, 124, 255, .16);
}

/* 快捷提问按钮 */
div[data-testid="stHorizontalBlock"] .stButton > button {
  width: auto !important; min-width: 0 !important; margin-right: 6px;
  border-radius: 999px; padding: 4px 14px; font-size: 12.5px;
  border: 1px solid #dfe7fb; background: #f8faff; color: #46527a;
}
div[data-testid="stHorizontalBlock"] .stButton > button:hover {
  border-color: #b9c9ff; color: var(--brand); background: #fff;
}

.footer { text-align: center; color: #9aa4bd; font-size: 11.5px; padding: 22px 0 6px; }
.footer b { color: #6b7590; font-weight: 600; }

/* 记录卡片 */
.rec {
  background: #fff; border: 1px solid var(--line); border-radius: 14px;
  padding: 12px 16px; margin-bottom: 10px; box-shadow: 0 5px 16px rgba(21, 41, 92, .045);
}
.rec .q { font-weight: 650; font-size: 13.5px; }
.rec .m { font-size: 11.5px; color: var(--muted); margin-top: 3px; }
.tag {
  display: inline-block; padding: 1px 8px; border-radius: 999px; font-size: 11px;
  background: #eef3ff; color: #4f7cff; border: 1px solid #dfe7fb; margin-right: 6px;
}
</style>
"""

st.markdown(THEME_CSS, unsafe_allow_html=True)


@st.cache_resource(show_spinner="正在加载 BGE 模型与向量库…")
def get_engine():
    engine = RAGEngine(
        kb_dir=os.path.join(BASE_DIR, "knowledge_base"),
        persist_path=os.path.join(BASE_DIR, "chroma_db"),
        collection_name="customer_service_kb",
    )
    if engine.collection.count() == 0:
        engine.sync()
    return engine


def load_history():
    if not os.path.isfile(HISTORY_FILE):
        return []
    with open(HISTORY_FILE, "r", encoding="utf-8") as f:
        return json.load(f)


def save_history(history):
    os.makedirs(os.path.dirname(HISTORY_FILE), exist_ok=True)
    with open(HISTORY_FILE, "w", encoding="utf-8") as f:
        json.dump(history, f, ensure_ascii=False, indent=2)


def render_hero(stats, rounds):
    st.markdown(
        f"""
        <div class="hero">
          <div class="badge">BGE · Chroma · Streamlit</div>
          <div class="hero-main">
            <h1>智能客服系统</h1>
            <p>基于 RAG 的售后客服问答 · 文档加载 → 智能切割 → 向量化存储 → 相似度检索 → 增强提示词</p>
            <div class="chips">
              <span class="chip">知识库 {stats['documents']} 条</span>
              <span class="chip">向量块 {stats['chunks']}</span>
              <span class="chip">向量维度 {stats['dim']}</span>
              <span class="chip">会话 {rounds} 轮</span>
            </div>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_pipeline():
    steps = [
        ("1", "文档加载", "读取 knowledge_base"),
        ("2", "智能切割", "200 字窗口 / 40 重叠"),
        ("3", "向量化存储", "BGE 512 维 + Chroma"),
        ("4", "检索增强", "Top-3 片段注入提示词"),
    ]
    items = "".join(
        f'<div class="pipe-step"><span class="no">{no}</span><b>{name}</b>'
        f"<span>{desc}</span></div>"
        for no, name, desc in steps
    )
    st.markdown(f'<div class="pipeline">{items}</div>', unsafe_allow_html=True)


def render_kpis(stats, rounds):
    cards = [
        ("📚", stats["documents"], "知识库文档", "条"),
        ("🧩", stats["chunks"], "向量块", "块"),
        ("🧠", stats["dim"], "向量维度", "维"),
        ("💬", rounds, "会话轮数", "轮"),
    ]
    columns = st.columns(4)
    for column, (icon, value, label, unit) in zip(columns, cards):
        column.markdown(
            f"""
            <div class="kpi">
              <div class="ico">{icon}</div>
              <div>
                <div class="val">{value} <span style="font-size:13px;color:#8b96b3">{unit}</span></div>
                <div class="lbl">{label}</div>
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )


def section(title, desc=""):
    st.markdown(
        f'<div class="section"><span class="bar"></span><h3>{title}</h3>'
        f'<small>{desc}</small></div>',
        unsafe_allow_html=True,
    )


engine = get_engine()
stats = engine.stats()

if "history" not in st.session_state:
    st.session_state.history = load_history()

# ---------------- 侧边栏 ----------------
with st.sidebar:
    st.markdown(
        """
        <div class="brand">
          <div class="t">🤖 智能客服系统</div>
          <div class="s">RAG 知识库问答 · v1.0</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown(
        f"""
        <div class="side-stat"><span>知识库条目</span><b>{stats['documents']}</b></div>
        <div class="side-stat"><span>向量文本块</span><b>{stats['chunks']}</b></div>
        <div class="side-stat"><span>Embedding 维度</span><b>{stats['dim']}</b></div>
        <div class="side-stat"><span>会话轮数</span><b>{len(st.session_state.history)}</b></div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown("<div style='height:8px'></div>", unsafe_allow_html=True)
    st.markdown(
        f"""
        <div class="side-note">
          模型 <code>{stats['model']}</code><br/>
          向量库 <code>{os.path.basename(stats['path'])}</code>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.markdown("<div style='height:12px'></div>", unsafe_allow_html=True)

    if st.button("🔄 重新同步知识库", width="stretch"):
        count = engine.sync()
        st.success(f"同步完成，共 {count} 个文本块")
        st.cache_resource.clear()
        st.rerun()
    if st.button("🗑️ 清空会话记录", width="stretch"):
        st.session_state.history = []
        save_history([])
        st.rerun()

# ---------------- 主页面 ----------------
render_hero(stats, len(st.session_state.history))
render_pipeline()
st.markdown("<div style='height:14px'></div>", unsafe_allow_html=True)
render_kpis(stats, len(st.session_state.history))
st.markdown("<div style='height:10px'></div>", unsafe_allow_html=True)

tab_chat, tab_history, tab_vector = st.tabs(
    ["💬 智能问答", "🗂️ 会话记录", "🧩 向量库数据（embedding / metadata）"]
)


def ask(question):
    result = engine.answer(question, top_k=3)
    record = {
        "time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "question": question,
        "answer": result["answer"],
        "mode": result["mode"],
        "prompt": result["prompt"],
        "hits": result["hits"],
    }
    st.session_state.history.append(record)
    save_history(st.session_state.history)
    st.rerun()


# ---------------- 智能问答 ----------------
with tab_chat:
    if not st.session_state.history:
        with st.chat_message("assistant"):
            st.markdown(
                "您好，我是智能客服助手 👋\n\n"
                "我已加载 **知识库** 中的售后与购物 FAQ，可以回答退货、换货、物流、支付、发票、会员等问题。"
            )
            st.caption("可以在下方输入问题，或直接点击推荐问题开始对话。")

        suggestions = ["怎么退货？", "多久发货？", "怎么开发票？"]
        sug_columns = st.columns(len(suggestions))
        for column, text in zip(sug_columns, suggestions):
            if column.button(f"💡 {text}", key=f"sug_{text}", width="content"):
                ask(text)

    for record in st.session_state.history:
        with st.chat_message("user"):
            st.markdown(record["question"])
        with st.chat_message("assistant"):
            st.markdown(record["answer"])
            st.caption(f"🕒 {record['time']} · {record.get('mode', '')}")
            if record.get("hits"):
                with st.expander(f"📎 检索到的知识库片段（{len(record['hits'])} 条）"):
                    for rank, hit in enumerate(record["hits"], 1):
                        st.markdown(
                            f"**资料{rank}** · 来源 `{hit['metadata'].get('source')}` · "
                            f"相似度 `{1 - hit['distance']:.2f}`"
                        )
                        st.caption(hit["text"])

    question = st.chat_input("请输入您的问题，例如：怎么退货？")
    if question:
        ask(question)

# ---------------- 会话记录 ----------------
with tab_history:
    section("RAG 知识库对话记录", "每一轮问答都记录了检索命中情况与生成方式")

    if not st.session_state.history:
        st.info("暂无对话记录，请先在「智能问答」中提问。")
    else:
        total_hits = sum(len(record.get("hits", [])) for record in st.session_state.history)
        top_scores = [
            1 - record["hits"][0]["distance"]
            for record in st.session_state.history
            if record.get("hits")
        ]
        avg_score = sum(top_scores) / len(top_scores) if top_scores else 0
        last_time = st.session_state.history[-1]["time"]

        summary = st.columns(4)
        summary[0].markdown(
            f'<div class="kpi"><div class="ico">💬</div><div><div class="val">{len(st.session_state.history)}</div>'
            f'<div class="lbl">对话轮数</div></div></div>',
            unsafe_allow_html=True,
        )
        summary[1].markdown(
            f'<div class="kpi"><div class="ico">🔍</div><div><div class="val">{total_hits}</div>'
            f'<div class="lbl">命中片段总数</div></div></div>',
            unsafe_allow_html=True,
        )
        summary[2].markdown(
            f'<div class="kpi"><div class="ico">🎯</div><div><div class="val">{avg_score:.2f}</div>'
            f'<div class="lbl">平均 Top1 相似度</div></div></div>',
            unsafe_allow_html=True,
        )
        summary[3].markdown(
            f'<div class="kpi"><div class="ico">🕒</div><div><div class="val" style="font-size:15px">{last_time[11:]}</div>'
            f'<div class="lbl">最近提问时间</div></div></div>',
            unsafe_allow_html=True,
        )

        st.markdown("<div style='height:10px'></div>", unsafe_allow_html=True)
        rows = [
            {
                "时间": record["time"],
                "问题": record["question"],
                "回答": record["answer"].split("\n")[0][:40] + "…",
                "命中条数": len(record.get("hits", [])),
                "Top1 来源": record["hits"][0]["metadata"].get("source") if record.get("hits") else "-",
                "Top1 相似度": f"{1 - record['hits'][0]['distance']:.2f}" if record.get("hits") else "-",
                "生成方式": record.get("mode", "-"),
            }
            for record in st.session_state.history
        ]
        st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)

        st.markdown("<div style='height:14px'></div>", unsafe_allow_html=True)
        section("对话明细与检索依据", "展开可查看增强提示词")
        for index, record in enumerate(reversed(st.session_state.history), 1):
            with st.expander(f"{record['time']} · {record['question']}", expanded=index == 1):
                st.markdown(f"**回答：** {record['answer']}")
                st.markdown(
                    f"<span class='tag'>{record.get('mode', '-')}</span>"
                    f"<span class='tag'>命中 {len(record.get('hits', []))} 条</span>",
                    unsafe_allow_html=True,
                )
                st.markdown("**检索片段：**")
                for rank, hit in enumerate(record.get("hits", []), 1):
                    st.markdown(
                        f"- 资料{rank}｜`{hit['metadata'].get('source')}`｜"
                        f"距离 `{hit['distance']:.4f}`｜{hit['text'][:60]}…"
                    )
                with st.expander("查看增强提示词"):
                    st.code(record.get("prompt", ""), language="text")

# ---------------- 向量库数据 ----------------
with tab_vector:
    section("向量知识库 embedding / metadata 数据", "逐条查看入库文本块与向量信息")

    info = st.columns(4)
    info[0].markdown(
        '<div class="kpi"><div class="ico">🗂️</div><div><div class="val" style="font-size:15px">customer_service_kb</div>'
        '<div class="lbl">集合名称</div></div></div>',
        unsafe_allow_html=True,
    )
    info[1].markdown(
        f'<div class="kpi"><div class="ico">🧩</div><div><div class="val">{stats["chunks"]}</div>'
        f'<div class="lbl">文本块数量</div></div></div>',
        unsafe_allow_html=True,
    )
    info[2].markdown(
        f'<div class="kpi"><div class="ico">🧠</div><div><div class="val">{stats["dim"]}</div>'
        f'<div class="lbl">向量维度</div></div></div>',
        unsafe_allow_html=True,
    )
    info[3].markdown(
        f'<div class="kpi"><div class="ico">💾</div><div><div class="val" style="font-size:14px">{os.path.basename(stats["path"])}</div>'
        f'<div class="lbl">持久化目录</div></div></div>',
        unsafe_allow_html=True,
    )

    st.markdown("<div style='height:12px'></div>", unsafe_allow_html=True)
    st.caption(f"持久化路径：{stats['path']}")

    records = engine.embedding_records(limit=200)
    if not records:
        st.warning("向量库为空，请点击侧边栏「重新同步知识库」。")
    else:
        table = pd.DataFrame(
            [
                {
                    "ID": item["id"],
                    "来源": item["metadata"].get("source"),
                    "类型": item["metadata"].get("type"),
                    "切片序号": item["metadata"].get("chunk_index"),
                    "文档切片": item["document"][:36] + "…",
                    "向量维度": item["embedding_dim"],
                    "向量前5维": ", ".join(f"{v:.3f}" for v in item["embedding_preview"]),
                }
                for item in records
            ]
        )
        st.dataframe(table, width="stretch", height=330, hide_index=True)

        st.markdown("<div style='height:14px'></div>", unsafe_allow_html=True)
        left, right = st.columns(2)
        with left:
            st.markdown("**单条记录完整 metadata**")
            st.json(records[0]["metadata"])
        with right:
            st.markdown("**单条记录 embedding 向量（前 8 维）**")
            st.code(
                json.dumps(
                    {
                        "id": records[0]["id"],
                        "embedding_dim": records[0]["embedding_dim"],
                        "embedding[:8]": records[0]["embedding_preview"],
                    },
                    ensure_ascii=False,
                    indent=2,
                ),
                language="json",
            )

        with st.expander("查看 collection.get() 原始返回结构（前 2 条）"):
            raw = engine.collection.get(limit=2, include=["documents", "metadatas"])
            st.json(
                {
                    "ids": raw["ids"],
                    "documents": [d[:60] + "…" for d in raw["documents"]],
                    "metadatas": raw["metadatas"],
                }
            )

st.markdown(
    '<div class="footer">智能客服系统 · <b>RAG</b> 知识库问答演示 · '
    "BGE-small-zh-v1.5 + ChromaDB + Streamlit</div>",
    unsafe_allow_html=True,
)
