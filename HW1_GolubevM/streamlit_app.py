
import os
import pickle

import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Airbnb Price Prediction — анализ предсказаний", layout="wide")

MODEL_CANDIDATES = [
    os.getenv("MODEL_PATH", ""),
    "/app/models/model.pkl",
    "models/model.pkl",
    "model.pkl",
]


@st.cache_resource
def load_pipeline():
    for p in MODEL_CANDIDATES:
        if p and os.path.exists(p):
            with open(p, "rb") as f:
                return pickle.load(f), p
    return None, None


def engineer(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["lat"] = (df["latitude"] // 0.25 * 0.25).round(2)
    df["lon"] = (df["longitude"] // 0.25 * 0.25).round(2)
    df["bath_per_bed"] = df["bathrooms"] / df["bedrooms"].clip(lower=0.5)
    df["bed_per_accommodate"] = df["beds"] / df["accommodates"].clip(lower=1)
    df["rooms"] = df["bedrooms"] + df["bathrooms"]
    df["accommodates_squared"] = df["accommodates"] ** 2
    return df.drop(columns=[c for c in ["latitude", "longitude"] if c in df.columns])


def distribution_stats(series: pd.Series) -> pd.Series:
    s = series.dropna()
    return pd.Series({
        "count": len(s),
        "mean": s.mean(),
        "median": s.median(),
        "std": s.std(),
        "min": s.min(),
        "q25": s.quantile(0.25),
        "q75": s.quantile(0.75),
        "max": s.max(),
    })


st.title("Airbnb Price Prediction — анализ результатов инференса")
st.caption("Streamlit-интерфейс для анализа CSV с предсказаниями и одиночных предсказаний.")

tab_csv, tab_predict = st.tabs(["Анализ CSV", "Предсказание"])

with tab_csv:
    st.header("Анализ CSV с предсказаниями")
    st.markdown(
        "Загрузите CSV, содержащий колонку `predicted_price` "
        "(и, опционально, колонку `price` с истинной ценой)."
    )

    col1, col2 = st.columns(2)
    with col1:
        base_file = st.file_uploader("Базовая выборка (CSV)", type=["csv"], key="base_csv")
    with col2:
        new_file = st.file_uploader("Новая выборка (CSV)", type=["csv"], key="new_csv")

    base_df = pd.read_csv(base_file) if base_file is not None else None
    new_df = pd.read_csv(new_file) if new_file is not None else None

    if base_df is None:
        st.info("Загрузите хотя бы базовую выборку CSV, чтобы увидеть статистики и графики.")
    else:
        if "predicted_price" not in base_df.columns:
            st.error("В базовой выборке нет колонки `predicted_price`. Проверьте формат CSV.")
        else:
            st.subheader("Базовая выборка")
            st.metric("Число объектов (базовая)", len(base_df))

            st.write("Статистики распределения предсказаний (базовая):")
            st.dataframe(distribution_stats(base_df["predicted_price"]).to_frame("value"))

            st.write("Первые строки (базовая):")
            st.dataframe(base_df.head(10))

            st.write("Распределение предсказаний (базовая):")
            hist_df = base_df["predicted_price"].dropna()
            counts, bin_edges = np.histogram(hist_df, bins=30)
            bin_centers = (bin_edges[:-1] + bin_edges[1:]) / 2
            st.bar_chart(pd.DataFrame({"bin_center": bin_centers, "count": counts}).set_index("bin_center"))

            st.write("Значения predicted_price по строкам (базовая):")
            scatter_df = base_df[["predicted_price"]].dropna().reset_index(drop=True)
            scatter_df["idx"] = scatter_df.index
            st.scatter_chart(scatter_df, x="idx", y="predicted_price")

            if "price" in base_df.columns:
                from sklearn.metrics import mean_absolute_error, r2_score
                y_true = base_df["price"].values
                y_pred = base_df["predicted_price"].values
                st.write("Метрики качества (базовая, при наличии `price`):")
                c1, c2 = st.columns(2)
                c1.metric("MAE", f"{mean_absolute_error(y_true, y_pred):.2f}")
                c2.metric("R²", f"{r2_score(y_true, y_pred):.4f}")

        if new_df is not None:
            if "predicted_price" not in new_df.columns:
                st.error("В новой выборке нет колонки `predicted_price`. Проверьте формат CSV.")
            else:
                st.subheader("Сравнение базовой и новой выборок")
                st.metric("Число объектов (новая)", len(new_df))

                st.write("Сравнение статистик распределения `predicted_price`:")
                stats = pd.DataFrame({
                    "base": distribution_stats(base_df["predicted_price"]),
                    "new": distribution_stats(new_df["predicted_price"]),
                })
                st.dataframe(stats)

                st.write("Наложение распределений (базовая vs новая):")
                all_vals = pd.concat([
                    base_df["predicted_price"].dropna(),
                    new_df["predicted_price"].dropna(),
                ])
                if len(all_vals) > 0:
                    bins = np.histogram_bin_edges(all_vals, bins=30)
                    b_counts, _ = np.histogram(base_df["predicted_price"].dropna(), bins=bins)
                    n_counts, _ = np.histogram(new_df["predicted_price"].dropna(), bins=bins)
                    centers = (bins[:-1] + bins[1:]) / 2
                    overlay = pd.DataFrame({
                        "bin_center": centers,
                        "base": b_counts,
                        "new": n_counts,
                    }).set_index("bin_center")
                    st.line_chart(overlay)

                st.write("Boxplot-сравнение (min / q25 / median / q75 / max):")
                box = pd.DataFrame({
                    "base": distribution_stats(base_df["predicted_price"]),
                    "new": distribution_stats(new_df["predicted_price"]),
                }).loc[["min", "q25", "median", "q75", "max"]]
                st.bar_chart(box)

with tab_predict:
    st.header("Предсказание цены объекта")
    model, model_path = load_pipeline()

    if model is None:
        st.warning(
            "model.pkl не найден. Положите обученный Pipeline в `model.pkl` "
            "или в `models/model.pkl` (или задайте переменную окружения MODEL_PATH)."
        )
    else:
        st.success(f"Модель загружена: {model_path}")

        with st.form("predict_form"):
            c1, c2, c3 = st.columns(3)
            with c1:
                accommodates = st.number_input("accommodates", 1.0, 10.0, 2.0)
                bathrooms = st.number_input("bathrooms", 0.5, 10.0, 1.0)
                bedrooms = st.number_input("bedrooms", 0.5, 10.0, 1.0)
                beds = st.number_input("beds", 0.5, 10.0, 1.0)
            with c2:
                minimum_nights = st.number_input("minimum_nights", 1.0, 365.0, 1.0)
                latitude = st.number_input("latitude", 51.0, 52.0, 51.43)
                longitude = st.number_input("longitude", -0.5, 0.5, -0.16)
            with c3:
                neighbourhood = st.text_input("neighbourhood_cleansed", "Wandsworth")
                property_type = st.text_input("property_type", "Entire serviced apartment")
                room_type = st.text_input("room_type", "Entire home/apt")

            submitted = st.form_submit_button("Предсказать цену")

        if submitted:
            row = pd.DataFrame([{
                "accommodates": accommodates,
                "bathrooms": bathrooms,
                "bedrooms": bedrooms,
                "beds": beds,
                "minimum_nights": minimum_nights,
                "latitude": latitude,
                "longitude": longitude,
                "neighbourhood_cleansed": neighbourhood,
                "property_type": property_type,
                "room_type": room_type,
            }])
            X_row = engineer(row)
            pred_log = model.predict(X_row)[0]
            pred_price = float(np.expm1(pred_log))
            st.metric("Предсказанная цена", f"{pred_price:.2f}")

            st.write("Введённые признаки:")
            st.dataframe(row)

            variations = []
            for acc in range(1, 7):
                r = row.copy()
                r["accommodates"] = acc
                variations.append({
                    "accommodates": acc,
                    "predicted_price": float(np.expm1(model.predict(engineer(r))[0])),
                })
            var_df = pd.DataFrame(variations)
            st.write("Анализ предсказаний при изменении accommodates:")
            st.dataframe(var_df)
            st.line_chart(var_df.set_index("accommodates"))
