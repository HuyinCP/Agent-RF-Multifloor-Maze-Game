"""Inspect stored maps with python -m streamlit run mfm/demo/map_viewer.py."""

import json

import streamlit as st

from mfm.config.curriculum import CURRICULUM
from mfm.dataset.storage import Dataset
from mfm.paths import DATASETS_DIR
from mfm.rendering.map_viewer import board_html, replay, static_path
from mfm.solvers.state_space import solve
from mfm.validation.maps import validate

_SPLITS = {"train": "Huấn luyện", "validation": "Xác thực", "test": "Kiểm thử"}
_ACTIONS = (
    "Đi lên",
    "Đi xuống",
    "Đi trái",
    "Đi phải",
    "Bắn lên",
    "Bắn xuống",
    "Bắn trái",
    "Bắn phải",
    "Lướt",
    "Dùng cầu thang",
)
_OUTCOMES = {
    "continue": "Chưa kết thúc",
    "death": "Hết máu",
    "timeout": "Hết lượt",
    "win": "Thắng",
}


def _select():
    """Limit the browser to versioned datasets under the configured root."""
    st.header("Chọn bản đồ")
    versions = sorted(p.parent.name for p in DATASETS_DIR.glob("*/manifest.json"))
    if not versions:
        st.info("Chưa có dữ liệu. Hãy tạo một bộ bản đồ trước khi mở trình xem.")
        st.code(str(DATASETS_DIR))
        st.stop()
    index = versions.index("maze_v1") if "maze_v1" in versions else 0
    version = st.selectbox("Bộ dữ liệu", versions, index=index)
    dataset = Dataset(DATASETS_DIR / version)
    split = st.selectbox("Phân tập", list(_SPLITS), format_func=_SPLITS.get)
    levels = [level for level in CURRICULUM if dataset.ids(split=split, level=level)]
    if not levels:
        st.info("Phân tập này trống. Hãy chọn phân tập khác.")
        st.stop()
    level = st.selectbox(
        "Cấp độ",
        levels,
        index=len(levels) - 1,
        format_func=lambda n: f"{n} · {CURRICULUM[n]['name']}",
    )
    ids = dataset.ids(split=split, level=level)
    selected = st.selectbox(f"Kịch bản ({len(ids)})", ids)
    return dataset.load(selected)


def _inspect(scenario, payload, refresh):
    # Keep just one replay in this session. The JSON includes the complete initial
    # state and action sequence, so editing a dataset invalidates the cached frames.
    previous = st.session_state.get("inspection")
    if refresh or not previous or previous[0] != payload:
        ok, reason = validate(scenario.map_data, scenario.config)
        if not ok:
            st.error(f"Bản đồ không đạt kiểm tra cấu trúc · {reason}")
            st.stop()
        actions = solve(scenario.map_data)
        if actions is None:
            st.error("Không tìm thấy đường đi qua các cửa và cầu thang.")
            st.stop()
        path = static_path(scenario.map_data, actions)
        frames = replay(scenario)
        st.session_state["inspection"] = (payload, path, frames)
        st.session_state["step"] = 0
    _, path, frames = st.session_state["inspection"]
    return path, frames


def _seek(index):
    st.session_state["step"] = index


def _playhead(scenario, frames):
    last = len(frames) - 1
    if not last:
        st.info("Kịch bản chưa có chuỗi hành động để phát lại.")
        return 0
    step = st.session_state.get("step", 0)
    first, prev, track, nxt, end = st.columns([1, 1, 6, 1, 1])
    for col, label, target in [
        (first, "Đầu", 0),
        (prev, "−1", step - 1),
        (nxt, "+1", step + 1),
        (end, "Cuối", last),
    ]:
        col.button(
            label,
            on_click=_seek,
            args=(target,),
            disabled=not 0 <= target <= last or target == step,
            use_container_width=True,
        )
    step = track.slider(
        "Bước phát lại", 0, last, key="step", label_visibility="collapsed"
    )
    current = frames[step]
    x, y, f = current.position
    action = _ACTIONS[scenario.solution[step - 1]] if step else "Xuất phát"
    st.markdown(
        f"**Bước {step}/{last}** · {action} · Tầng {f} · Vị trí ({x}, {y})"
        f"　 **Máu** {current.hp}　 **Đạn** {current.ammo}　 **Thể lực** {current.stamina}　 **Chìa** {current.keys}"
    )
    return step


def _details(scenario):
    metrics = scenario.metrics
    with st.expander("Phân tích độ khó và điểm tuần tra"):
        st.table(
            {
                "Chỉ số": [
                    "Đường đi tĩnh ngắn nhất",
                    "Giới hạn bước",
                    "Cửa bắt buộc",
                    "Lượt chuyển tầng",
                    "Ngõ cụt",
                    "Điểm rẽ",
                    "Ô có thể đi",
                    "Mật độ bẫy",
                    "Số địch",
                ],
                "Giá trị": [
                    str(metrics[k])
                    for k in (
                        "shortest_path_length",
                        "step_budget",
                        "required_doors",
                        "floor_transitions",
                        "dead_end_count",
                        "branch_count",
                    )
                ]
                + [
                    f"{metrics['walkable_ratio']:.1%}",
                    f"{metrics['trap_density']:.1%}",
                    str(metrics["enemy_count"]),
                ],
            }
        )
        if scenario.enemies:
            st.table(
                [
                    {
                        "Loại": e["type"],
                        "Tầng": e["floor"],
                        "Xuất phát": f"({e['x']}, {e['y']})",
                        "Mốc tuần tra": " → ".join(
                            f"({x}, {y})" for x, y in e.get("waypoints", [])
                        )
                        or "—",
                    }
                    for e in scenario.enemies
                ]
            )
            st.caption(
                "Các đoạn nét đứt nối điểm tuần tra theo thứ tự. Địch có thể đi lệch đường khi bị chặn hoặc phát hiện agent."
            )


def main():
    st.set_page_config(page_title="Bản đồ mê cung", layout="wide")
    try:
        with st.sidebar:
            scenario = _select()
            payload = json.dumps(scenario.to_dict(), ensure_ascii=False, indent=2)
            st.divider()
            route = st.toggle("Đường giải tĩnh", value=True)
            patrol = st.toggle(
                "Mốc tuần tra",
                value=True,
                disabled=not any(e["type"] == "patrol" for e in scenario.enemies),
            )
            refresh = st.button(
                "Kiểm tra lại", type="primary", use_container_width=True
            )
            st.download_button(
                "Tải kịch bản JSON",
                payload,
                file_name=f"{scenario.scenario_id}.json",
                mime="application/json",
                use_container_width=True,
            )
        md = scenario.map_data
        st.title(f"Cấp {scenario.level} · {scenario.config.get('name', 'Mê cung')}")
        st.caption(
            f"{scenario.scenario_id}  ·  {scenario.layout_id}  ·  {md['width']} × {md['height']}  ·  {md['n_floors']} tầng"
        )
        path, frames = _inspect(scenario, payload, refresh)
        checks, game = st.columns(2)
        checks.success(f"Địa hình hợp lệ · Đường ngắn nhất {len(path) - 1} bước")
        outcome = frames[-1].outcome
        if outcome == "win" and len(frames) - 1 == len(scenario.solution):
            game.success(f"Phát lại thành công · Thắng sau {len(frames) - 1} bước")
        else:
            game.error(
                f"Lời giải đã lưu không khớp · {_OUTCOMES[outcome]} ở bước {len(frames) - 1}"
            )
        step = _playhead(scenario, frames)
        st.markdown(
            board_html(
                frames[step],
                md["start"],
                md["goal"],
                path if route else (),
                scenario.enemies if patrol else (),
            ),
            unsafe_allow_html=True,
        )
        st.caption(
            "Đường tĩnh chỉ xét di chuyển, cửa, chìa và cầu thang. Thanh bước phát lại chuỗi hành động đã lưu với đầy đủ bẫy và địch."
        )
        _details(scenario)
    except (
        OSError,
        ValueError,
        KeyError,
        IndexError,
        TypeError,
        RuntimeError,
    ) as error:
        st.error(f"Không thể mở hoặc phát lại kịch bản · {error}")


if __name__ == "__main__":
    main()
