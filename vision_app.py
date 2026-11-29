# 7-0. ▶ 웹 앱 저장 — 완성 코드 · 고치지 말고 실행만
# vision_app.py — 13주차 '눈' 그래프 웹 앱 (완성 코드 · 고치지 말고 실행만)
#   같은 폴더의 my_vision.py(내 눈 그래프)로 사진을 판독하고, 위험이면 신고문을 12주차 my_graph.py 로 넘겨 사람 승인까지 이어 간다
#   실행:  streamlit run vision_app.py   →  http://localhost:8501   (멈추려면 터미널에서 Ctrl+C)
import importlib, os, time, typing, uuid
from pathlib import Path

import streamlit as st
from langgraph.types import Command

import my_vision                                    # 내가 만든 눈 그래프 (§7)

HERE = Path(__file__).resolve().parent
MV_PATH = HERE / "my_vision.py"
stamp = os.path.getmtime(MV_PATH)                   # 단계별 실습: 새로 저장하면 새로고침(R)만으로 새 그래프
if st.session_state.get("_stamp") != stamp:
    if "_stamp" in st.session_state:
        my_vision = importlib.reload(my_vision)
        for k in ("thread", "thread12"):
            st.session_state.pop(k, None)
    st.session_state["_stamp"] = stamp

st.set_page_config(page_title=my_vision.TITLE, page_icon="👁", layout="wide")
st.title("👁 " + my_vision.TITLE)
st.caption("13주차 눈 그래프 앱 — 사진 한 장이 어떤 작업자를 거쳐 판단되는지 보여 줍니다 · 교육용, 최종 판단은 담당자"
           f"  ·  my_vision.py {time.strftime('%H:%M:%S', time.localtime(stamp))} 저장본")


@st.cache_resource
def get_graph(stamp):
    return my_vision.build_graph()


@st.cache_resource
def get_graph12(stamp12):                            # 12주차 그래프 — 같은 폴더에 my_graph.py 가 있을 때만
    import my_graph
    my_graph = importlib.reload(my_graph)
    return my_graph, my_graph.build_graph()


@st.cache_data(show_spinner=False)
def graph_png(mermaid_text):
    try:
        from langchain_core.runnables.graph_mermaid import draw_mermaid_png
        return draw_mermaid_png(mermaid_text)
    except Exception:
        return None


def full(p):
    p = Path(str(p))
    return p if p.is_absolute() else HERE / p


graph = get_graph(stamp)
EXAMPLES = my_vision.EXAMPLES
HINTS = typing.get_type_hints(my_vision.State)
if "photo" not in st.session_state:
    st.session_state.photo = str(next(iter(EXAMPLES.values())))

with st.sidebar:
    st.subheader("예시 사진")
    for name, p in EXAMPLES.items():
        if st.button(name, key="ex_" + name, width="stretch"):
            st.session_state.photo = str(p)
    others = sorted(str(f.relative_to(HERE)) for f in (HERE / "w13_images").glob("*.jpg")) if (HERE / "w13_images").exists() else []
    pick = st.selectbox("다른 사진", ["(고르기)"] + others, key="pick")
    if pick != "(고르기)" and st.session_state.get("_pick") != pick:
        st.session_state.photo, st.session_state._pick = pick, pick
    up = st.file_uploader("내 사진 올리기 (jpg·png)", type=["jpg", "jpeg", "png"], key="up")
    if up is not None and st.session_state.get("_up") != up.name:
        (HERE / "uploads").mkdir(exist_ok=True)
        dst = HERE / "uploads" / up.name
        dst.write_bytes(up.getvalue())
        st.session_state.photo, st.session_state._up = str(dst.relative_to(HERE)), up.name
    scen = "정상"
    if "sensor_scenario" in HINTS:                  # 3단계부터 — 모의 센서 시나리오
        scen = st.radio("센서 시나리오", ["정상", "급상승", "결측"], key="scen", horizontal=True)
    with st.expander("🗺 그래프 설계도"):
        mt = graph.get_graph().draw_mermaid()
        png = graph_png(mt)
        if png:
            st.image(png)
        else:
            st.caption("그림을 불러오지 못해 글자(Mermaid)로 보여 줍니다 — 인터넷 연결을 확인하세요")
            st.code(mt, language=None)

photo = st.session_state.photo
if full(photo).exists():
    st.image(str(full(photo)), caption=photo, width=640)   # 사진 → 판독 시작 → 판독 결과(아래, 전체 폭) 순서
else:
    st.error(f"사진 파일이 없습니다: {photo}")
if st.button("판독 시작", type="primary", key="run"):
    st.session_state.thread = str(uuid.uuid4())
    st.session_state.pop("thread12", None)
    data = {my_vision.INPUT_KEY: str(full(photo))}
    if "sensor_scenario" in HINTS:
        data["sensor_scenario"] = scen
    try:
        t0 = time.time()
        graph.invoke(data, {"configurable": {"thread_id": st.session_state.thread}})
        st.session_state.secs = round(time.time() - t0, 1)
    except Exception as e:
        st.error(f"[수동 처리 안내] 자동 판독에 실패했습니다 ({type(e).__name__}) — 담당자가 직접 확인하세요")
        st.session_state.pop("thread", None)

if "thread" in st.session_state:
    st.divider()
    st.subheader("판독 결과")
    values = graph.get_state({"configurable": {"thread_id": st.session_state.thread}}).values
    st.markdown("**지나간 길** — " + (" → ".join(values.get("path", [])) or "(없음)") + f"  ·  {st.session_state.get('secs', '?')}초")
    sev = values.get("severity")
    if sev == "위험":
        st.error("종합 판단: 위험")
    elif sev == "안전":
        st.success("종합 판단: 안전")
    for k, v in values.items():
        if k in ("path", "severity", "report", my_vision.INPUT_KEY, "sensor_scenario"):
            continue
        st.markdown(f"**{k}**")
        if isinstance(v, (dict, list)):          # (한 줄 'A if … else B' 로 쓰면 Streamlit 이 결과를 화면에 덧그린다)
            st.json(v, expanded=True)
        else:
            st.write(v)
    report = str(values.get("report") or "").strip()
    if report:
        st.markdown("**신고문** (12주차 그래프의 입력)")
        st.info(report)
        if (HERE / "my_graph.py").exists():
            if st.button("📨 신고문을 12주차 그래프로 보내기", key="send12"):
                mg, g12 = get_graph12(os.path.getmtime(HERE / "my_graph.py"))
                st.session_state.thread12 = str(uuid.uuid4())
                try:
                    g12.invoke({mg.INPUT_KEY: report}, {"configurable": {"thread_id": st.session_state.thread12}})
                except Exception as e:
                    st.error(f"[수동 처리 안내] 12주차 그래프 실행 실패 ({type(e).__name__})")
                    st.session_state.pop("thread12", None)
        else:
            st.caption("12주차 my_graph.py 를 이 폴더에 복사하면 여기서 바로 12주차 그래프(사람 승인)로 넘길 수 있습니다.")

    if "thread12" in st.session_state:
        mg, g12 = get_graph12(os.path.getmtime(HERE / "my_graph.py"))
        cfg12 = {"configurable": {"thread_id": st.session_state.thread12}}
        snap = g12.get_state(cfg12)
        st.divider()
        st.subheader(f"12주차 그래프 — {mg.TITLE}")
        st.markdown("**12주차 지나간 길** — " + (" → ".join(snap.values.get("path", [])) or "(없음)"))
        if snap.next:
            pending = snap.tasks[0].interrupts[0].value if snap.tasks and snap.tasks[0].interrupts else ""
            st.warning("⏸ 사람 승인 대기 — 아래 내용을 확인하고 결정하세요")
            st.write(pending)
            c1, c2 = st.columns(2)
            for col, label, key in ((c1, "승인", "ok12"), (c2, "반려", "no12")):
                if col.button(label, key=key, width="stretch"):
                    try:
                        g12.invoke(Command(resume=label), cfg12)
                    except Exception as e:
                        st.error(f"[수동 처리 안내] 재개 실패 ({type(e).__name__})")
                        st.stop()
                    st.rerun()
        elif snap.values:
            st.success("12주차 처리 완료")
        else:
            st.info("현재 그래프로 검토하려면 신고문을 다시 보내세요.")
