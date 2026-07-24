import os
import sys
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression

# ==========================================================
# 1. CORE DATA PROCESSING & MACHINE LEARNING PIPELINE
# ==========================================================


def load_data():
  """Loads dataset from CSV file in sample_data/ or provides fallback data."""
  data_path = os.path.join("sample_data", "lab_data.csv")
  if os.path.exists(data_path):
    return pd.read_csv(data_path)
  else:
    # Fallback dataset using your exact schema
    return pd.DataFrame({
        "Equipment": ["Computer", "Fan", "Light", "AC", "Projector"],
        "Power_Watts": [100, 75, 40, 1500, 300],
        "Usage_Hours": [5, 8, 10, 4, 3],
        "Energy_Wh": [500, 600, 400, 6000, 900],
    })


def run_ml_pipeline(df):
  """Trains Linear Regression Model: Energy_Wh = f(Power_Watts, Usage_Hours)"""
  # Feature Matrix (X) & Target Vector (y)
  X = df[["Power_Watts", "Usage_Hours"]]
  y = df["Energy_Wh"]

  # Initialize and train Linear Regression Model
  model = LinearRegression()
  model.fit(X, y)

  # Calculate Predictions & Conversions
  df = df.copy()
  df["Energy_kWh"] = df["Energy_Wh"] / 1000.0  # Formula: Wh / 1000
  df["Predicted_Wh"] = model.predict(X)  # Formula: beta0 + beta1*X1 + beta2*X2
  df["Predicted_kWh"] = df["Predicted_Wh"] / 1000.0

  return df, model


# ==========================================================
# 2. TERMINAL OUTPUT GENERATOR (TEXT FORMAT)
# ==========================================================


def print_terminal_report(df, model, tariff_rate=10.0):
  """Prints detailed text-based energy analysis report in command line."""
  print("\n" + "=" * 70)
  print("         ⚡ ENERGY WASTE ANALYZER FOR LABS - DETAILED REPORT ⚡         ")
  print("=" * 70 + "\n")

  # Section 1: Processed Dataset
  print("----------------------------------------------------------------------")
  print("1. PROCESSED EQUIPMENT LOGS & MODEL PREDICTIONS")
  print("----------------------------------------------------------------------")
  print(
      df[
          [
              "Equipment",
              "Power_Watts",
              "Usage_Hours",
              "Energy_Wh",
              "Predicted_Wh",
          ]
      ].to_string(index=False)
  )

  # Section 2: ML Equations and Coefficients
  print("\n----------------------------------------------------------------------")
  print("2. MATHEMATICAL & MACHINE LEARNING FORMULAS")
  print("----------------------------------------------------------------------")
  print("• Electrical Energy Formula : Energy (Wh) = Power (Watts) * Hours")
  print(
      f"• Learned ML Equation      : Predicted_Wh = ({model.coef_[0]:.2f} *"
      f" Power_Watts) +"
  )
  print(
      f"                                           ({model.coef_[1]:.2f} *"
      f" Usage_Hours) +"
  )
  print(
      f"                                           ({model.intercept_:.2f})"
  )
  print(f"• Intercept (Base Offset)  : {model.intercept_:.2f} Wh")
  print(f"• Power Weight (beta_1)    : {model.coef_[0]:.2f}")
  print(f"• Usage Weight (beta_2)    : {model.coef_[1]:.2f}")

  # Section 3: Summary Metrics
  print("\n----------------------------------------------------------------------")
  print("3. ENERGY CONSUMPTION & FINANCIAL SUMMARY")
  print("----------------------------------------------------------------------")
  total_kwh = df["Energy_kWh"].sum()
  total_cost = total_kwh * tariff_rate
  print(f"• Total Laboratory Equipment Count : {len(df)}")
  print(f"• Total Energy Consumed           : {total_kwh:.2f} kWh")
  print(f"• Electricity Tariff Rate          : ₹ {tariff_rate:.2f} per kWh")
  print(
      f"• Total Estimated Cost Expenditure: ₹ {total_cost:.2f} (Formula: Total"
      " kWh * Tariff)"
  )

  # Section 4: AI Recommendations
  print("\n----------------------------------------------------------------------")
  print("4. AI ENERGY SAVINGS & OPTIMIZATION RECOMMENDATIONS")
  print("----------------------------------------------------------------------")
  for idx, row in df.iterrows():
    if row["Power_Watts"] >= 1000 and row["Usage_Hours"] > 4:
      print(
          f"⚠️ [ALERT] {row['Equipment']}: High power draw ({row['Power_Watts']}W)"
          f" active for {row['Usage_Hours']} hrs."
      )
      print(
          "   👉 Recommendation: Shift operations to off-peak tariff hours."
      )
    elif row["Usage_Hours"] >= 8:
      print(
          f"ℹ️ [INFO]  {row['Equipment']}: Long runtime observed"
          f" ({row['Usage_Hours']} hrs)."
      )
      print("   👉 Recommendation: Install automated sleep/power-off timer.")

  print("\n" + "=" * 70)
  print(" End of Terminal Report. Launch with Streamlit for Web Dashboard.")
  print("=" * 70 + "\n")


# ==========================================================
# 3. STREAMLIT WEB DASHBOARD GENERATOR
# ==========================================================


def render_streamlit_dashboard(df, model):
  """Renders interactive 5-tab Streamlit dashboard."""
  import streamlit as st

  st.set_page_config(
      page_title="Energy Waste Analyzer For Labs",
      page_icon="⚡",
      layout="wide",
  )

  st.title("⚡ Energy Waste Analyzer For Labs")
  st.caption("First-Year B.Tech Mini-Project | R23 Curriculum Aligned")

  tab1, tab2, tab3, tab4, tab5 = st.tabs(
      ["🏠 Home", "🤖 AI/ML Layer", "📚 Subjects", "💻 Program", "📊 Outcome"]
  )

  # TAB 1: HOME
  with tab1:
    st.header("🏠 Project Overview & Problem Statement")
    st.markdown("""
        ### About the Project
        The **Energy Waste Analyzer For Labs** is an interdisciplinary application designed to identify, quantify, and reduce electrical energy wastage in academic and research laboratories.
        
        Energy waste primarily occurs due to:
        * **Unattended Idle Time:** Devices running when not actively needed.
        * **High Tariff Peak Usage:** Running heavy machinery during costly tariff windows.
        * **Lack of Scheduling:** Absence of automated energy auditing tools.
        """)
    st.info(
        "💡 **Key Objective:** Use machine learning to model energy consumption"
        " patterns and recommend optimization strategies."
    )

  # TAB 2: AI/ML LAYER
  with tab2:
    st.header("🤖 Machine Learning Architecture & Formulas")
    st.subheader("1. Algorithm: Multiple Linear Regression")
    st.write(
        "Linear Regression calculates total power draw based on hardware"
        " specs and usage time."
    )

    st.subheader("2. Mathematical Formulation")
    st.latex(
        r"\text{Energy (Wh)} = \beta_0 + \beta_1 (\text{Power\_Watts}) +"
        r" \beta_2 (\text{Usage\_Hours}) + \epsilon"
    )

    st.markdown(r"""
        * **$\beta_0$**: Base intercept / idle constant
        * **$\beta_1$**: Weight assigned to equipment wattage rating
        * **$\beta_2$**: Weight assigned to hours of operation
        * **$\epsilon$**: Residual error
        """)

  # TAB 3: SUBJECTS
  with tab3:
    st.header("📚 R23 Curriculum Aligned Subject Integration")
    col1, col2, col3 = st.columns(3)

    with col1:
      st.subheader("⚡ Basic Electrical")
      st.markdown("""
            * **Power Equation:** 
              $$P = V \times I$$
            * **Energy Usage:** 
              $$\text{kWh} = \frac{\text{Watts} \times \text{Hours}}{1000}$$
            """)

    with col2:
      st.subheader("🧪 Chemistry & Materials")
      st.markdown("""
            * **Corrosion & Wear:** Electrical heating elements degrade over time.
            * **Resistance Loss:**
              $$P_{\text{loss}} = I^2 R$$
            """)

    with col3:
      st.subheader("💻 Programming & ML")
      st.markdown("""
            * **Pandas:** Parses operational logs.
            * **Scikit-Learn:** Fits the regression model.
            * **Streamlit:** Serves the interactive user dashboard.
            """)

  # TAB 4: PROGRAM
  with tab4:
    st.header("💻 Machine Learning Program & Processing")

    st.subheader("1. Equipment Logs (`sample_data/lab_data.csv`)")
    st.dataframe(df, use_container_width=True)

    st.subheader("2. Learned Regression Coefficients")
    c1, c2, c3 = st.columns(3)
    c1.metric("Intercept (Base Wh)", f"{model.intercept_:.2f}")
    c2.metric("Weight: Power (Watts)", f"{model.coef_[0]:.2f}")
    c3.metric("Weight: Usage Hours", f"{model.coef_[1]:.2f}")

    st.subheader("3. AI Recommendations Engine")
    for idx, row in df.iterrows():
      if row["Power_Watts"] >= 1000 and row["Usage_Hours"] > 4:
        st.warning(
            f"⚠️ **{row['Equipment']}**: Heavy load ({row['Power_Watts']}W)"
            f" active for {row['Usage_Hours']} hrs. **Action:** Shift to off-peak"
            " hours."
        )
      elif row["Usage_Hours"] >= 8:
        st.info(
            f"ℹ️ **{row['Equipment']}**: Long runtime ({row['Usage_Hours']}"
            " hrs). **Action:** Enable sleep timers."
        )

  # TAB 5: OUTCOME
  with tab5:
    st.header("📊 Project Outcome & Calculator")

    st.subheader("1. Cost Calculator")
    electricity_cost = st.slider(
        "Select Electricity Tariff Rate ($ or ₹ per kWh):",
        min_value=5.0,
        max_value=20.0,
        value=10.0,
        step=0.5,
    )

    total_kwh = df["Energy_kWh"].sum()
    total_cost = total_kwh * electricity_cost

    m1, m2, m3 = st.columns(3)
    m1.metric("Total Equipment Count", len(df))
    m2.metric("Total Energy Consumed", f"{total_kwh:.2f} kWh")
    m3.metric("Estimated Cost", f"₹ {total_cost:.2f}")

    st.divider()

    st.subheader("2. Actual vs Predicted Energy Comparison Chart")
    fig, ax = plt.subplots(figsize=(10, 4))
    x_labels = df["Equipment"] + " (" + df["Usage_Hours"].astype(str) + "h)"
    x_axis = np.arange(len(x_labels))

    ax.bar(
        x_axis - 0.2,
        df["Energy_Wh"],
        0.4,
        label="Actual Energy (Wh)",
        color="#1f77b4",
    )
    ax.bar(
        x_axis + 0.2,
        df["Predicted_Wh"],
        0.4,
        label="Predicted Energy (Wh)",
        color="#ff7f0e",
    )

    ax.set_xticks(x_axis)
    ax.set_xticklabels(x_labels, rotation=45, ha="right")
    ax.set_ylabel("Energy (Wh)")
    ax.set_title("Device Energy Consumption Chart")
    ax.legend()
    plt.tight_layout()

    st.pyplot(fig)


# ==========================================================
# 4. ENTRY POINT ROUTING
# ==========================================================
if __name__ == "__main__":
  df_raw = load_data()
  df_processed, ml_model = run_ml_pipeline(df_raw)

  # Detect execution environment
  if "streamlit" in sys.modules or os.environ.get("STREAMLIT_SERVER") == "true":
    render_streamlit_dashboard(df_processed, ml_model)
  else:
    print_terminal_report(df_processed, ml_model)