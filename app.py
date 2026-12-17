from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


# Палитра соответствует оформлению research_final.ipynb.
COLORS = {
    "teal": "#4F8A83",
    "teal_dark": "#315F5B",
    "coral": "#C87962",
    "sand": "#D8B98A",
    "grid": "#E8E9E5",
    "text": "#34413F",
    "background": "#FFFFFF",
}
CORR_SCALE = [
    [0, COLORS["teal"]],
    [0.5, "#F5F2EA"],
    [1, COLORS["coral"]],
]
FEATURE_LABELS = {
    "rating_count_tot": "Количество оценок, шт.",
    "price": "Цена, USD",
    "size_mb": "Размер приложения, МиБ",
}
FEATURES = list(FEATURE_LABELS)
HEATMAP_FEATURES = ["user_rating", *FEATURES]
HEATMAP_LABELS = ["Рейтинг", "Число оценок", "Цена", "Размер"]

st.set_page_config(
    page_title="Apple App Store — исследование рейтингов",
    page_icon="📱",
    layout="wide",
)

st.title("Рейтинг приложений в Apple App Store")
st.caption("Корреляционный анализ · Линейная регрессия · Анализ остатков")


@st.cache_data
def load_data(path, modified_at):
    # Тот же способ предобработки, что в ноутбуке.
    df = pd.read_csv(path)
    df = df.drop(columns=["Unnamed: 0"], errors="ignore")
    df = df[df["rating_count_tot"] > 0].copy()
    df["size_mb"] = df["size_bytes"] / (1024 ** 2)

    # Модель обучается на всех приложениях с рейтингом.
    X = np.log1p(df[FEATURES])
    y = df["user_rating"]
    model = LinearRegression().fit(X, y)
    df["predicted_rating"] = model.predict(X)
    df["residual"] = y - df["predicted_rating"]

    metrics = {
        "r2": r2_score(y, df["predicted_rating"]),
        "mae": mean_absolute_error(y, df["predicted_rating"]),
        "mse": mean_squared_error(y, df["predicted_rating"]),
    }
    return df, metrics


def style_chart(fig, height=450):
    """Общие настройки оформления всех графиков."""
    fig.update_layout(
        template="plotly_white",
        paper_bgcolor=COLORS["background"],
        plot_bgcolor=COLORS["background"],
        font=dict(family="Arial, sans-serif", size=13, color=COLORS["text"]),
        height=height,
        margin=dict(l=30, r=25, t=35, b=45),
        legend=dict(
            orientation="h", yanchor="bottom", y=1.02,
            xanchor="left", x=0, bgcolor="rgba(0,0,0,0)"
        ),
        hoverlabel=dict(
            bgcolor=COLORS["background"],
            bordercolor=COLORS["grid"],
            font=dict(color=COLORS["text"], size=13),
        ),
        hovermode="closest",
    )
    fig.update_xaxes(
        showgrid=False, showline=True, linecolor="#D9DEDA",
        linewidth=1, zeroline=False, mirror=False,
    )
    fig.update_yaxes(
        showgrid=True, gridcolor=COLORS["grid"], gridwidth=1,
        showline=True, linecolor="#D9DEDA", linewidth=1,
        zeroline=False, mirror=False,
    )
    return fig


def draw_chart(fig, key):
    # theme=None сохраняет заданную палитру Plotly.
    st.plotly_chart(fig, theme=None, use_container_width=True, key=key,
                    config={"displaylogo": False})


DATA_PATH = Path(__file__).resolve().parent / "AppleStore.csv"
try:
    apple, metrics = load_data(str(DATA_PATH), DATA_PATH.stat().st_mtime_ns)
except FileNotFoundError:
    st.error("Не найден AppleStore.csv. Поместите датасет в одну папку с app.py.")
    st.stop()

# Выбор жанра и признака.
with st.sidebar:
    st.header("Фильтры")
    genres = ["Все жанры"] + sorted(apple["prime_genre"].dropna().unique().tolist())
    selected_genre = st.selectbox("Жанр приложения", genres, key="genre")
    selected_feature = st.selectbox(
        "Признак для диаграммы рассеяния",
        FEATURES, format_func=FEATURE_LABELS.get, key="feature",
    )
    st.caption("Жанр меняет выборку на всех трёх графиках. Регрессионная модель остаётся общей.")

if selected_genre == "Все жанры":
    filtered = apple.copy()
else:
    filtered = apple[apple["prime_genre"] == selected_genre].copy()

st.caption(f"Выбранная подгруппа · {selected_genre}")
col1, col2, col3 = st.columns(3)
col1.metric("Приложений", f"{len(filtered):,}".replace(",", " "))
col2.metric("Средний рейтинг", f'{filtered["user_rating"].mean():.2f}')
col3.metric("Медианный рейтинг", f'{filtered["user_rating"].median():.2f}')
st.divider()

# 1. Диаграмма рассеяния.
st.subheader("Связь характеристики с рейтингом")
st.caption("Каждая точка соответствует приложению. По оси X используется ln(1 + X).")

plot_data = filtered.copy()
plot_data["x_log"] = np.log1p(plot_data[selected_feature])
feature_format = {
    "rating_count_tot": ":,.0f",
    "price": ":.2f",
    "size_mb": ":.2f",
}[selected_feature]

fig_scatter = go.Figure()
fig_scatter.add_trace(go.Scatter(
    x=plot_data["x_log"],
    y=plot_data["user_rating"],
    mode="markers",
    name="Приложения",
    marker=dict(color=COLORS["teal"], size=7, opacity=0.4, line=dict(width=0)),
    customdata=plot_data[["track_name", selected_feature, "prime_genre"]].to_numpy(),
    hovertemplate=(
        "<b>%{customdata[0]}</b><br>"
        + FEATURE_LABELS[selected_feature]
        + ": %{customdata[1]" + feature_format + "}<br>"
        "Рейтинг: %{y:.1f}<br>"
        "Жанр: %{customdata[2]}<extra></extra>"
    ),
))

# Линия тренда рассчитывается для отфильтрованной подгруппы.
if len(plot_data) >= 2 and plot_data["x_log"].nunique() > 1:
    slope, intercept = np.polyfit(plot_data["x_log"], plot_data["user_rating"], 1)
    x_line = np.linspace(plot_data["x_log"].min(), plot_data["x_log"].max(), 200)
    fig_scatter.add_trace(go.Scatter(
        x=x_line, y=slope * x_line + intercept,
        mode="lines", name="Линия тренда",
        line=dict(color=COLORS["coral"], width=3),
        hovertemplate="Линия тренда<br>Прогноз: %{y:.3f}<extra></extra>",
    ))
else:
    st.info("Линия тренда не определена: у выбранного признака нет разброса или слишком мало наблюдений.")

style_chart(fig_scatter)
fig_scatter.update_layout(
    xaxis_title=f"ln(1 + {FEATURE_LABELS[selected_feature]})",
    yaxis_title="Рейтинг, баллы",
)
fig_scatter.update_yaxes(range=[0.8, 5.2], dtick=0.5)
draw_chart(fig_scatter, "scatter")

# 2. Тепловая карта.
st.subheader("Матрица корреляций Спирмена")
st.caption("Коэффициенты пересчитываются при выборе жанра. Шкала от −1 до +1 одинакова для всех подгрупп.")

corr = filtered[HEATMAP_FEATURES].corr(method="spearman")
matrix_text = [
    [f"{value:.2f}" if np.isfinite(value) else "—" for value in row]
    for row in corr.to_numpy()
]

fig_heatmap = go.Figure(go.Heatmap(
    z=corr.to_numpy(), x=HEATMAP_LABELS, y=HEATMAP_LABELS,
    colorscale=CORR_SCALE, zmin=-1, zmax=1,
    text=matrix_text, texttemplate="%{text}",
    textfont=dict(color="#263B38", size=15),
    xgap=2, ygap=2,
    colorbar=dict(title="ρ", outlinewidth=0, tickvals=[-1, -0.5, 0, 0.5, 1]),
    hovertemplate="%{y} × %{x}<br>ρ = %{z:.4f}<extra></extra>",
    hoverongaps=False,
))
style_chart(fig_heatmap, height=440)
fig_heatmap.update_layout(showlegend=False, margin=dict(l=20, r=20, t=45, b=20))
fig_heatmap.update_xaxes(side="top", showline=False, showgrid=False, ticks="")
fig_heatmap.update_yaxes(autorange="reversed", showline=False, showgrid=False, ticks="")
draw_chart(fig_heatmap, "heatmap")
if corr.isna().any().any():
    st.caption("Пустые ячейки означают, что корреляция не определена, например при постоянной цене внутри жанра.")

# 3. График остатков общей модели.
st.subheader("Остатки регрессионной модели")
st.caption("Остаток = фактический рейтинг − предсказанный рейтинг.")

fig_residuals = go.Figure(go.Scatter(
    x=filtered["predicted_rating"], y=filtered["residual"],
    mode="markers", name="Приложения",
    marker=dict(color=COLORS["teal"], size=7, opacity=0.4, line=dict(width=0)),
    customdata=filtered[["track_name", "prime_genre", "user_rating"]].to_numpy(),
    hovertemplate=(
        "<b>%{customdata[0]}</b><br>"
        "Фактический рейтинг: %{customdata[2]:.1f}<br>"
        "Предсказанный рейтинг: %{x:.3f}<br>"
        "Остаток: %{y:.3f}<br>"
        "Жанр: %{customdata[1]}<extra></extra>"
    ),
))
fig_residuals.add_hline(y=0, line_dash="dash", line_color=COLORS["coral"],
                       line_width=2, annotation_text="Нулевой остаток",
                       annotation_font_color=COLORS["text"])
style_chart(fig_residuals)
fig_residuals.update_layout(
    xaxis_title="Предсказанный рейтинг, баллы",
    yaxis_title="Остаток, баллы",
    showlegend=False,
)
draw_chart(fig_residuals, "residuals")

st.divider()
st.subheader("Качество общей модели")
m1, m2, m3 = st.columns(3)
m1.metric("R²", f'{metrics["r2"]:.4f}')
m2.metric("MAE, баллы", f'{metrics["mae"]:.4f}')
m3.metric("MSE, баллы²", f'{metrics["mse"]:.4f}')
st.caption(
    f"Метрики рассчитаны на всех {len(apple)} приложениях, использованных "
    "при обучении модели. Разбиение на тестовую выборку не проводилось."
)
st.markdown(
    "Источник данных · [Apple App Store Dataset на Kaggle]"
    "(https://www.kaggle.com/datasets/ramamet4/app-store-apple-data-set-10k-apps)"
)
