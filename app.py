import streamlit as st
import numpy as np
import pandas as pd
import sympy as sp
import matplotlib.pyplot as plt

st.set_page_config(page_title="CalcLinViz Studio", page_icon="📐", layout="wide")

st.title("📐 CalcLinViz Studio：微積分與線性代數互動繪圖器")
st.caption("透過動態圖形、符號運算與網格變換，直觀理解微分、黎曼和、行列式與特徵向量")

x = sp.Symbol("x")

def parse_func(expr_str: str):
    """安全解析使用者輸入的數學函數"""
    local_dict = {
        "x": x,
        "sin": sp.sin, "cos": sp.cos, "tan": sp.tan,
        "exp": sp.exp, "log": sp.log, "sqrt": sp.sqrt,
        "abs": sp.Abs, "pi": sp.pi, "e": sp.E
    }
    return sp.sympify(expr_str, locals=local_dict)

tab1, tab2, tab3, tab4 = st.tabs([
    "📈 Tab 1: 微分與切線",
    "📊 Tab 2: 定積分與黎曼和",
    "🔄 Tab 3: 2D 線性變換",
    "🎯 Tab 4: 特徵值與特徵向量"
])

# --- Tab 1: 微分與切線 ---
with tab1:
    st.subheader("函數求導與切線動態觀察")
    c1, c2 = st.columns([1, 2])
    with c1:
        expr_str = st.text_input("輸入函數 f(x)（支援 Python/SymPy 語法）", value="x**3 - 3*x", key="d_expr")
        x_min, x_max = st.slider("繪圖範圍 [x_min, x_max]", -10.0, 10.0, (-3.0, 3.0), step=0.5)
        x0 = st.slider("拖曳切點位置 x₀", float(x_min), float(x_max), 1.0, step=0.1)

        try:
            f_sym = parse_func(expr_str)
            df_sym = sp.diff(f_sym, x)
            f_num = sp.lambdify(x, f_sym, "numpy")
            df_num = sp.lambdify(x, df_sym, "numpy")

            y0 = float(f_num(x0))
            slope = float(df_num(x0))

            st.markdown("**原函數與一階導函數：**")
            st.latex(f"f(x) = {sp.latex(f_sym)}")
            st.latex(f"f'(x) = {sp.latex(df_sym)}")

            m1, m2 = st.columns(2)
            m1.metric("函數值 f(x₀)", f"{y0:.3f}")
            m2.metric("切線斜率 f'(x₀)", f"{slope:.3f}")
            valid_d = True
        except Exception as e:
            st.error(f"算式解析失敗：{e}")
            valid_d = False

    with c2:
        if valid_d:
            xs = np.linspace(x_min, x_max, 400)
            ys = f_num(xs)
            tangent_ys = slope * (xs - x0) + y0

            fig, ax = plt.subplots(figsize=(8, 4.8))
            ax.plot(xs, ys, label="f(x)", color="#1f77b4", linewidth=2)
            ax.plot(xs, tangent_ys, label=f"Tangent at x₀={x0:.1f}", color="#d62728", linestyle="--", linewidth=1.8)
            ax.scatter([x0], [y0], color="#d62728", s=60, zorder=5)
            ax.axhline(0, color="gray", linewidth=0.8)
            ax.axvline(0, color="gray", linewidth=0.8)
            ax.grid(True, linestyle=":", alpha=0.6)
            ax.legend()
            ax.set_xlabel("x")
            ax.set_ylabel("y")
            st.pyplot(fig)

# --- Tab 2: 定積分與黎曼和 ---
with tab2:
    st.subheader("黎曼和面積逼近與誤差分析")
    ic1, ic2 = st.columns([1, 2])
    with ic1:
        i_expr_str = st.text_input("輸入被積函數 f(x)", value="sin(x) + 1.5", key="i_expr")
        a = st.number_input("積分下限 a", value=0.0, step=0.5)
        b = st.number_input("積分上限 b", value=6.0, step=0.5)
        n = st.slider("分割矩形數量 n", min_value=2, max_value=100, value=12, step=1)
        method = st.selectbox("逼近方法", ["左黎曼和 (Left)", "右黎曼和 (Right)", "中點法 (Midpoint)"])

        if a >= b:
            st.warning("請確保下限 a 小於上限 b。")
            valid_i = False
        else:
            try:
                fi_sym = parse_func(i_expr_str)
                fi_num = sp.lambdify(x, fi_sym, "numpy")
                exact_val = float(sp.integrate(fi_sym, (x, a, b)).evalf())

                dx = (b - a) / n
                if "左" in method:
                    x_pts = np.linspace(a, b - dx, n)
                elif "右" in method:
                    x_pts = np.linspace(a + dx, b, n)
                else:
                    x_pts = np.linspace(a + dx / 2, b - dx / 2, n)

                heights = fi_num(x_pts)
                riemann_sum = float(np.sum(heights * dx))
                error = abs(exact_val - riemann_sum)

                st.latex(f"\\int_{{{a}}}^{{{b}}} {sp.latex(fi_sym)}\\,dx \\approx {riemann_sum:.4f}")
                k1, k2, k3 = st.columns(3)
                k1.metric("黎曼和", f"{riemann_sum:.4f}")
                k2.metric("精確值", f"{exact_val:.4f}")
                k3.metric("絕對誤差", f"{error:.4f}")
                valid_i = True
            except Exception as e:
                st.error(f"積分計算失敗：{e}")
                valid_i = False

    with ic2:
        if valid_i:
            xs = np.linspace(a - 0.5, b + 0.5, 400)
            ys = fi_num(xs)

            fig2, ax2 = plt.subplots(figsize=(8, 4.8))
            ax2.plot(xs, ys, color="#1f77b4", linewidth=2, label="f(x)")
            bar_x = np.linspace(a, b - dx, n)
            ax2.bar(bar_x, heights, width=dx, align="edge", alpha=0.35, color="#ff7f0e", edgecolor="#d95f02", label="Riemann Rectangles")
            ax2.axhline(0, color="gray", linewidth=0.8)
            ax2.grid(True, linestyle=":", alpha=0.6)
            ax2.legend()
            st.pyplot(fig2)

# --- Tab 3: 2D 線性變換 ---
with tab3:
    st.subheader("2×2 矩陣線性變換與空間網格")
    tc1, tc2 = st.columns([1, 2])
    with tc1:
        st.markdown("直接點擊下方網格修改變換矩陣 $A$：")
        default_mat = pd.DataFrame([[1.5, 0.5], [0.0, 1.0]], columns=["第1行 (î)", "第2行 (ĵ)"], index=["x 分量", "y 分量"])
        edited_mat = st.data_editor(default_mat, use_container_width=True, key="mat_editor")
        A = edited_mat.to_numpy(dtype=float)

        t = st.slider("變換動畫進度 t (0 = 單位矩陣, 1 = 套用 A)", 0.0, 1.0, 1.0, step=0.05)
        det_A = float(np.linalg.det(A))
        st.metric("行列式 det(A)（面積縮放倍率）", f"{det_A:.3f}")
        if np.isclose(det_A, 0):
            st.warning("此為奇異矩陣（det = 0），空間已被壓縮降維且不可逆。")
        elif det_A < 0:
            st.info("行列式為負值，代表空間發生了翻轉（定向反轉）。")

    with tc2:
        I = np.eye(2)
        M = (1 - t) * I + t * A

        fig3, ax3 = plt.subplots(figsize=(6.5, 6.5))
        grid_vals = np.linspace(-3, 3, 7)
        for g in grid_vals:
            h_line = np.array([[-3, 3], [g, g]])
            v_line = np.array([[g, g], [-3, 3]])
            th = M @ h_line
            tv = M @ v_line
            ax3.plot(th[0], th[1], color="#1f77b4", alpha=0.25, linewidth=1)
            ax3.plot(tv[0], tv[1], color="#1f77b4", alpha=0.25, linewidth=1)

        i_hat = M @ np.array([1, 0])
        j_hat = M @ np.array([0, 1])
        ax3.quiver(0, 0, i_hat[0], i_hat[1], angles="xy", scale_units="xy", scale=1, color="#d62728", width=0.012, label="Transformed î")
        ax3.quiver(0, 0, j_hat[0], j_hat[1], angles="xy", scale_units="xy", scale=1, color="#2ca02c", width=0.012, label="Transformed ĵ")

        sq = M @ np.array([[0, 1, 1, 0], [0, 0, 1, 1]])
        ax3.fill(sq[0], sq[1], color="#ff7f0e", alpha=0.25, label="Unit Square Area")

        ax3.set_xlim(-4.5, 4.5)
        ax3.set_ylim(-4.5, 4.5)
        ax3.set_aspect("equal")
        ax3.axhline(0, color="gray", linewidth=0.8)
        ax3.axvline(0, color="gray", linewidth=0.8)
        ax3.legend(loc="upper right")
        st.pyplot(fig3)

# --- Tab 4: 特徵值與特徵向量 ---
with tab4:
    st.subheader("特徵值與特徵向量幾何意義")
    ec1, ec2 = st.columns([1, 2])
    with ec1:
        st.markdown("目前分析矩陣 $A$（可於 Tab 3 修改）：")
        st.dataframe(pd.DataFrame(A, columns=["c1", "c2"], index=["r1", "r2"]), use_container_width=True)
        eigvals, eigvecs = np.linalg.eig(A)

        if np.iscomplexobj(eigvals) and not np.allclose(eigvals.imag, 0):
            st.warning("此矩陣具有複數特徵值，代表變換包含旋轉效果，在實數平面上無固定方向的特徵向量。")
            has_real = False
        else:
            eigvals = eigvals.real
            eigvecs = eigvecs.real
            st.markdown("**求解結果：**")
            res_df = pd.DataFrame({
                "特徵值 λ": [round(eigvals[0], 3), round(eigvals[1], 3)],
                "v_x": [round(eigvecs[0, 0], 3), round(eigvecs[0, 1], 3)],
                "v_y": [round(eigvecs[1, 0], 3), round(eigvecs[1, 1], 3)],
            })
            st.dataframe(res_df, use_container_width=True)
            has_real = True

    with ec2:
        if has_real:
            fig4, ax4 = plt.subplots(figsize=(6.5, 6.5))
            colors = ["#9467bd", "#8c564b"]
            for idx in range(2):
                v = eigvecs[:, idx]
                Av = A @ v
                ax4.quiver(0, 0, Av[0], Av[1], angles="xy", scale_units="xy", scale=1, color=colors[idx], alpha=0.45, width=0.014, label=f"Av_{idx+1} (λ={eigvals[idx]:.2f})")
                ax4.quiver(0, 0, v[0], v[1], angles="xy", scale_units="xy", scale=1, color=colors[idx], width=0.01, label=f"v_{idx+1}")
            lim = max(3.0, float(np.max(np.abs(A)) * 1.5))
            ax4.set_xlim(-lim, lim)
            ax4.set_ylim(-lim, lim)
            ax4.set_aspect("equal")
            ax4.axhline(0, color="gray", linewidth=0.8)
            ax4.axvline(0, color="gray", linewidth=0.8)
            ax4.grid(True, linestyle=":", alpha=0.6)
            ax4.legend()
            st.pyplot(fig4)
