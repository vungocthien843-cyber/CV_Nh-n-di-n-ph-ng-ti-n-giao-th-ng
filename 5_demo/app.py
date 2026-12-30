"""
Demo phát hiện phương tiện giao thông Việt Nam - YOLOv8m-VN và YOLO11m-VN.
Chạy:  streamlit run 5_demo/app.py
"""
import tempfile
from pathlib import Path

import altair as alt
import cv2
import numpy as np
import pandas as pd
import streamlit as st

import infer as I

st.set_page_config(page_title="Phát hiện phương tiện – YOLOv8m / YOLO11m", layout="wide")

HEX = {c: "#%02X%02X%02X" % rgb for c, rgb in I.CLASS_COLORS.items()}
CLASS_SCALE = alt.Scale(domain=I.CLASS_NAMES, range=[HEX[c] for c in I.CLASS_NAMES])


# ---------- tài nguyên dùng chung ----------
@st.cache_resource(show_spinner="Đang nạp mô hình...")
def get_model(key: str):
    return I.load_model(I.MODELS[key])


# ---------- thành phần giao diện ----------
def kpi_row(items: list[tuple[str, str]]):
    for col, (label, value) in zip(st.columns(len(items)), items):
        with col.container(border=True):
            st.metric(label, value)


def class_count_chart(df: pd.DataFrame, value_cols: list[str], height: int = 220):
    """
    df: cột 'Lớp' + các cột số lượng -> biểu đồ cột theo lớp, màu theo lớp.
    Hai cột (Nhãn thật, Dự đoán): cột nhạt = cột thứ nhất, cột đậm = cột thứ hai (ghi ở caption).
    """
    long = df.melt(id_vars="Lớp", value_vars=value_cols, var_name="Nguồn", value_name="Giá trị")
    chart = (
        alt.Chart(long)
        .mark_bar(size=18 if len(value_cols) > 1 else 32, cornerRadiusTopLeft=2, cornerRadiusTopRight=2)
        .encode(
            x=alt.X("Lớp:N", sort=I.CLASS_NAMES, title=None, axis=alt.Axis(labelAngle=0)),
            xOffset=alt.XOffset("Nguồn:N", sort=value_cols),
            y=alt.Y("Giá trị:Q", title="Số lượng", axis=alt.Axis(tickMinStep=1, gridOpacity=0.3)),
            color=alt.Color("Lớp:N", scale=CLASS_SCALE, legend=None),
            opacity=alt.Opacity("Nguồn:N", sort=value_cols, scale=alt.Scale(range=[0.4, 1.0]), legend=None),
            tooltip=[alt.Tooltip("Lớp:N"), alt.Tooltip("Nguồn:N"), alt.Tooltip("Giá trị:Q", title="Số lượng")],
        )
        .properties(height=height)
    )
    st.altair_chart(chart, width="stretch", alt="Biểu đồ số lượng xe theo lớp")
    if len(value_cols) == 2:
        st.caption(f"Cột nhạt: {value_cols[0].lower()} · cột đậm: {value_cols[1].lower()}")


def counts_table(counts: dict) -> pd.DataFrame:
    return pd.DataFrame({"Lớp": list(counts), "Số lượng": list(counts.values())})


def legend_html() -> str:
    items = "".join(
        f'<span style="display:inline-flex;align-items:center;margin-right:18px;">'
        f'<span style="width:12px;height:12px;background:{HEX[c]};border-radius:2px;margin-right:6px;"></span>{c}</span>'
        for c in I.CLASS_NAMES)
    return f'<div style="font-size:0.85rem;opacity:0.85;">{items}</div>'


# ---------- sidebar ----------
with st.sidebar:
    st.subheader("Mô hình")
    model_key = st.radio("Mô hình", list(I.MODELS), format_func=lambda k: I.MODELS[k].name,
                         label_visibility="collapsed", key="model_key")
    spec = I.MODELS[model_key]

    st.subheader("Ngưỡng")
    conf = st.slider("Độ tin cậy tối thiểu (conf)", 0.05, 0.95, 0.25, 0.05, key="conf")
    iou = st.slider("IoU khi lọc trùng (NMS)", 0.30, 0.90, 0.70, 0.05, key="iou")

    st.subheader("Chú thích")
    st.html(legend_html())

model = get_model(model_key)

# ---------- header ----------
st.markdown("### Phát hiện phương tiện giao thông – YOLOv8m-VN / YOLO11m-VN")

tab_upload, tab_video = st.tabs(["Ảnh tải lên", "Video"])

# ================================ TAB 1: ẢNH TẢI LÊN ================================
with tab_upload:
    up = st.file_uploader("Chọn ảnh", type=["jpg", "jpeg", "png", "bmp", "webp"], key="img_upload")
    view = st.segmented_control("Hiển thị", ["So sánh 2 mô hình", "Mô hình đang chọn"],
                                default="So sánh 2 mô hình", required=True, key="upload_view")
    img_up = None
    if up is None:
        st.info("Tải lên một ảnh giao thông để xem kết quả phát hiện và số lượng xe theo lớp.")
    else:
        bgr = cv2.imdecode(np.frombuffer(up.getvalue(), np.uint8), cv2.IMREAD_COLOR)
        if bgr is None:
            st.error("Không đọc được ảnh. Hãy thử một tệp ảnh khác.")
        else:
            img_up = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

    if img_up is not None and view == "So sánh 2 mô hình":
        order = list(I.MODELS)
        results = {k: I.predict(get_model(k), img_up, I.MODELS[k], conf=conf, iou=iou) for k in order}
        for col, k in zip(st.columns(len(order), border=True), order):
            r = results[k]
            with col:
                st.markdown(f"**{I.MODELS[k].name}**")
                st.image(I.draw_detections(img_up, r["boxes"], r["labels"], r["scores"]), width="stretch",
                         alt=f"Dự đoán của mô hình {I.MODELS[k].name}")
                st.metric("Tổng số xe", f"{len(r['labels'])}")
        st.caption(f"Ảnh đầu vào {img_up.shape[1]}×{img_up.shape[0]} · cùng ngưỡng conf ≥ {conf:.2f}, IoU {iou:.2f} "
                   "cho cả 2 mô hình")

        st.markdown("##### So sánh số xe phát hiện theo lớp")
        cmp = pd.DataFrame([{"Mô hình": I.MODELS[k].name, **I.count_by_class(results[k]["labels"]),
                             "Tổng": len(results[k]["labels"]),
                             "Độ tin cậy TB": float(results[k]["scores"].mean()) if len(results[k]["scores"]) else None}
                            for k in order])
        t_left, t_right = st.columns([1.2, 1])
        with t_left:
            st.dataframe(cmp, hide_index=True, alt="Bảng so sánh số xe theo lớp của 2 mô hình",
                         column_config={"Độ tin cậy TB": st.column_config.NumberColumn(format="%.2f")})
            st.caption("Độ tin cậy TB: trung bình điểm tin cậy của các khung được giữ lại.")
        with t_right:
            names = [I.MODELS[k].short for k in order]
            long = (cmp.assign(**{"Mô hình": names})
                    .melt(id_vars="Mô hình", value_vars=I.CLASS_NAMES, var_name="Lớp", value_name="Giá trị"))
            chart = (
                alt.Chart(long)
                .mark_bar(size=14, cornerRadiusTopLeft=2, cornerRadiusTopRight=2)
                .encode(
                    x=alt.X("Lớp:N", sort=I.CLASS_NAMES, title=None, axis=alt.Axis(labelAngle=0)),
                    xOffset=alt.XOffset("Mô hình:N", sort=names),
                    y=alt.Y("Giá trị:Q", title="Số lượng", axis=alt.Axis(tickMinStep=1, gridOpacity=0.3)),
                    color=alt.Color("Mô hình:N", sort=names,
                                    scale=alt.Scale(domain=names, range=["#1F5FA8", "#2A9D8F"]),
                                    legend=alt.Legend(title=None, orient="top", direction="horizontal", columnPadding=16)),
                    tooltip=[alt.Tooltip("Mô hình:N"), alt.Tooltip("Lớp:N"),
                             alt.Tooltip("Giá trị:Q", title="Số lượng")],
                )
                .properties(height=230)
            )
            st.altair_chart(chart, width="stretch", alt="Biểu đồ so sánh số xe theo lớp của 2 mô hình")

    elif img_up is not None:
        res = I.predict(model, img_up, spec, conf=conf, iou=iou)
        counts = I.count_by_class(res["labels"])
        kpi_row([("Tổng số xe", f"{sum(counts.values())}")] + [(c, f"{n}") for c, n in counts.items()])
        left, right = st.columns(2)
        with left:
            st.image(img_up, width="stretch", alt="Ảnh đầu vào")
            st.caption(f"Ảnh đầu vào · {img_up.shape[1]}×{img_up.shape[0]}")
        with right:
            st.image(I.draw_detections(img_up, res["boxes"], res["labels"], res["scores"]),
                     width="stretch", alt="Ảnh với khung dự đoán")
            st.caption(f"Dự đoán · {spec.name} · conf ≥ {conf:.2f}")
        chart_col, _ = st.columns(2)
        with chart_col:
            class_count_chart(counts_table(counts), ["Số lượng"], height=200)

# ================================ TAB 2: VIDEO ================================
with tab_video:
    vid = st.file_uploader("Chọn video", type=["mp4", "avi", "mov", "mkv"], key="vid_upload")
    o1, o2, _ = st.columns([1, 1, 2], vertical_alignment="bottom")
    with o1:
        stride = st.selectbox("Xử lý", [1, 2, 3, 5], format_func=lambda k: "mọi khung hình" if k == 1
                              else f"1 trên {k} khung hình", help="Bỏ bớt khung hình để xử lý nhanh hơn trên CPU.")
    with o2:
        run = st.button("Xử lý video", type="primary", disabled=vid is None, width="stretch")

    job_key = None if vid is None else (vid.file_id, model_key, conf, iou, stride)
    if vid is None:
        st.info("Tải lên một video giao thông. Mỗi xe được theo dõi qua các khung hình để đếm số xe khác nhau theo lớp.")

    if run and vid is not None:
        tmp = Path(tempfile.mkdtemp())
        src = tmp / f"input{Path(vid.name).suffix}"
        src.write_bytes(vid.getvalue())
        out = tmp / "ket_qua.mp4"

        prog = st.progress(0.0, text="Đang xử lý...")
        live_l, live_r = st.columns([2, 1])
        frame_slot = live_l.empty()
        count_slot = live_r.empty()

        def on_frame(i, total, vis, counts):
            if total:
                prog.progress(min((i + 1) / total, 1.0), text=f"Đang xử lý khung {i + 1}/{total}")
            if (i // stride) % 3 == 0:
                frame_slot.image(vis, width="stretch", alt="Khung hình đang xử lý")
                count_slot.dataframe(counts_table(counts).rename(columns={"Số lượng": "Trong khung"}),
                                     hide_index=True, alt="Số xe trong khung hiện tại")

        summary = I.process_video(model, spec, str(src), str(out), conf, iou, stride=stride, on_frame=on_frame)
        prog.empty(); frame_slot.empty(); count_slot.empty()
        st.session_state.video_result = {"key": job_key, "summary": summary, "video": out.read_bytes(),
                                         "name": Path(vid.name).stem}

    result = st.session_state.get("video_result")
    if result is not None and result["key"] == job_key:
        s = result["summary"]
        kpi_row([("Tổng số xe", f"{sum(s['unique'].values())}")]
                + [(c, f"{n}") for c, n in s["unique"].items()]
                + [("Khung hình / giây", f"{s['fps']:.1f}")])
        v_left, v_right = st.columns([1.6, 1])
        with v_left:
            st.video(result["video"], alt="Video kết quả phát hiện")
            st.download_button("Tải video kết quả", result["video"], file_name=f"{result['name']}_ket_qua.mp4",
                               mime="video/mp4", icon=":material/download:")
        with v_right:
            st.markdown("##### Số xe khác nhau theo lớp")
            class_count_chart(counts_table(s["unique"]), ["Số lượng"], height=260)
            st.caption(f"{s['frames']} khung đã xử lý · video dài {s['duration']:.1f} s · "
                       f"thời gian xử lý {s['elapsed']:.1f} s. Mỗi xe được đếm một lần theo mã theo dõi (ByteTrack).")

        tl = s["timeline"]
        if len(tl):
            st.markdown("##### Số xe trong khung hình theo thời gian")
            long = tl.melt(id_vars="Thời điểm (s)", var_name="Lớp", value_name="Số xe")
            line = (alt.Chart(long).mark_line(strokeWidth=1.8)
                    .encode(x=alt.X("Thời điểm (s):Q", title="Thời điểm (giây)"),
                            y=alt.Y("Số xe:Q", title="Số xe", axis=alt.Axis(tickMinStep=1, gridOpacity=0.3)),
                            color=alt.Color("Lớp:N", scale=CLASS_SCALE, legend=alt.Legend(title=None, orient="top")),
                            tooltip=["Thời điểm (s)", "Lớp", "Số xe"])
                    .properties(height=240))
            st.altair_chart(line, width="stretch", alt="Số xe trong khung hình theo thời gian")
