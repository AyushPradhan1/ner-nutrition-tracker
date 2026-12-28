import html
import pandas as pd
import streamlit as st
from src.ner_engine import NEREngine
from src.nutrition_engine import NutritionEngine

st.set_page_config(page_title="NER Nutrition Tracker", page_icon="🥗", layout="wide")


@st.cache_resource
def load_engines():
    return NEREngine("models"), NutritionEngine("data/nutrition_clean.csv")


ner, nutrition = load_engines()

# --- Header ---
st.title("🥗 NER Nutrition Tracker")
st.caption(
    f"Classical ML Named Entity Recognition (Averaged Structured Perceptron · 96.43% F1) "
    f"+ {len(nutrition.df):,}-Food USDA Nutrition Lookup"
)

# --- Sidebar ---
with st.sidebar:
    st.header("Quick Examples")
    examples = {
        "High-Protein Lunch": "150 g cooked chicken breast\n1 cup cooked white rice\n1 tbsp olive oil\n1 banana",
        "Breakfast Bowl": "1/2 cup rolled oats\n1 cup whole milk\n2 boiled eggs\n1 tbsp peanut butter",
        "Baking Recipe": "1/2 cup unsalted butter, melted\n2 cups all-purpose flour\n1 cup granulated sugar\n2 eggs",
        "Single-Line Meal": "2 eggs, 200 g salmon, and 1 tsp salt",
    }
    for label, text in examples.items():
        if st.button(label, use_container_width=True):
            st.session_state["meal_input"] = text

    st.subheader("Model & Data")
    st.write("• **NER Model:** Averaged Structured Perceptron")
    st.write("• **Entities:** `QUANTITY`, `UNIT`, `FOOD`, `PREP`")
    st.write(f"• **Nutrition DB:** {len(nutrition.df):,} foods")

# --- Meal Input ---
default_text = "150 g cooked chicken breast\n1 cup cooked white rice\n1 tbsp olive oil\n1 banana"
meal_text = st.text_area(
    "Enter your meal (one or multiple ingredients per line):",
    value=st.session_state.get("meal_input", default_text),
    height=140,
)

if st.button("Analyze Meal", type="primary"):
    items = ner.extract_entities(meal_text)
    if not items:
        st.warning("Please type at least one ingredient.")
    else:
        rows, totals = nutrition.calculate(items)

        # 1. Summary Metric Cards
        st.subheader("Meal Totals")
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Calories", f"{totals['calories']} kcal")
        c2.metric("Protein", f"{totals['protein_g']} g")
        c3.metric("Carbs", f"{totals['carbs_g']} g")
        c4.metric("Fat", f"{totals['fat_g']} g")

        # 2. Color-Coded NER Highlights
        st.subheader("Detected NER Entities")
        tag_colors = {
            "QUANTITY": ("#DBEAFE", "#1E40AF"),
            "UNIT": ("#FEF3C7", "#92400E"),
            "FOOD": ("#DCFCE7", "#166534"),
            "PREP": ("#F3E8FF", "#6B21A8"),
        }
        for item in items:
            if not item["tagged_tokens"]:
                continue
            badges = []
            for tok, tag in item["tagged_tokens"]:
                safe_tok = html.escape(tok)
                if tag == "O":
                    badges.append(f"<span style='margin-right:4px;'>{safe_tok}</span>")
                else:
                    etype = tag[2:]
                    bg, fg = tag_colors.get(etype, ("#F3F4F6", "#111827"))
                    badges.append(
                        f"<span style='background:{bg};color:{fg};padding:2px 6px;"
                        f"border-radius:6px;margin-right:4px;font-weight:600;'>"
                        f"{safe_tok} <small style='opacity:0.75;'>{etype}</small></span>"
                    )
            st.markdown(
                "<div style='margin-bottom:8px;line-height:2.1;'>" + "".join(badges) + "</div>",
                unsafe_allow_html=True,
            )

        # 3. Itemized Nutrition Table
        st.subheader("Nutrition Breakdown")
        df_out = pd.DataFrame(rows)
        st.dataframe(df_out, use_container_width=True, hide_index=True)

        # 4. Macro Chart
        st.subheader("Macronutrients (grams)")
        macro_df = pd.DataFrame(
            {"Grams": [totals["protein_g"], totals["carbs_g"], totals["fat_g"]]},
            index=["Protein", "Carbs", "Fat"],
        )
        st.bar_chart(macro_df)