
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go

st.set_page_config(page_title="BRFSS State Trends", layout="wide")

DATA_PATH = "BRFSS_Cleaned_Standardized.csv"

STATE_TO_REGION = {
    "CT":"Northeast","ME":"Northeast","MA":"Northeast","NH":"Northeast","RI":"Northeast","VT":"Northeast",
    "NJ":"Northeast","NY":"Northeast","PA":"Northeast",
    "IL":"Midwest","IN":"Midwest","MI":"Midwest","OH":"Midwest","WI":"Midwest",
    "IA":"Midwest","KS":"Midwest","MN":"Midwest","MO":"Midwest","NE":"Midwest","ND":"Midwest","SD":"Midwest",
    "DE":"South","FL":"South","GA":"South","MD":"South","NC":"South","SC":"South","VA":"South","DC":"South","WV":"South",
    "AL":"South","KY":"South","MS":"South","TN":"South",
    "AR":"South","LA":"South","OK":"South","TX":"South",
    "AZ":"West","CO":"West","ID":"West","MT":"West","NV":"West","NM":"West","UT":"West","WY":"West",
    "AK":"West","CA":"West","HI":"West","OR":"West","WA":"West",
    "PR":"Territories","GU":"Territories","VI":"Territories","AS":"Territories"
}

@st.cache_data(show_spinner=False)
def load_data(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    needed = [
        "year","locationabbr","locationdesc","class","topic","question","response",
        "data_value","confidence_limit_low","confidence_limit_high"
    ]
    missing = [c for c in needed if c not in df.columns]
    if missing:
        st.error(f"Missing columns: {missing}")
        st.stop()
    df["year"] = df["year"].astype(int)
    df["region"] = df["locationabbr"].map(STATE_TO_REGION).fillna("Other/Unknown")
    return df

df = load_data(DATA_PATH)

st.sidebar.markdown("### 🔎 Filters")

topic = st.sidebar.selectbox("Topic", sorted(df["topic"].dropna().unique()))
df_t = df[df["topic"] == topic]

questions = sorted(df_t["question"].dropna().unique())
question = st.sidebar.selectbox("Question", questions)

df_q = df_t[df_t["question"] == question]
responses = sorted(df_q["response"].dropna().unique())
response = st.sidebar.selectbox("Response (answer category)", responses)

df_f = df_q[df_q["response"] == response].copy()

ymin, ymax = int(df_f["year"].min()), int(df_f["year"].max())
year_range = st.sidebar.slider("Year range", min_value=ymin, max_value=ymax, value=(max(ymin, ymax-6), ymax), step=1, help="Filter the time window for all charts.")
df_f = df_f[(df_f["year"] >= year_range[0]) & (df_f["year"] <= year_range[1])]

st.sidebar.markdown("---")
regions_available = ["Northeast","Midwest","South","West","Territories","Other/Unknown"]
regions_selected = st.sidebar.multiselect("Regions", options=regions_available, default=regions_available[:4], help="Filter states by US Census regions.")
df_f = df_f[df_f["region"].isin(regions_selected)]

all_states = sorted(df_f["locationabbr"].unique())
states = st.sidebar.multiselect("States to highlight", options=all_states, default=[], help="Highlighted states are shown in color; others are faded in the background.")

colb1, colb2 = st.sidebar.columns(2)
if colb1.button("Select All"):
    states = all_states
if colb2.button("Clear"):
    states = []

smooth_win = st.sidebar.slider("Smoothing (rolling window)", 1, 5, 1, help="Apply a centered rolling mean across years.")
show_ci = st.sidebar.checkbox("Show confidence interval (selected states)", value=False)
topn = st.sidebar.number_input("Highlight Top N states (by latest year)", min_value=0, max_value=15, value=0, step=1)
normalize = st.sidebar.checkbox("Normalize to first year = 100", value=False, help="Index each state's series to its value in the first year of the range.")

if topn and topn > 0 and len(df_f) > 0:
    latest = year_range[1]
    d_latest = df_f[df_f["year"] == latest].dropna(subset=["data_value"])
    top_states = d_latest.sort_values("data_value", ascending=False)["locationabbr"].head(int(topn)).tolist()
    states = sorted(set(states) | set(top_states))

def prep_ts(dd: pd.DataFrame) -> pd.DataFrame:
    out = dd.sort_values(["locationabbr","year"]).copy()
    if smooth_win and smooth_win > 1:
        out["data_value"] = out.groupby("locationabbr")["data_value"].transform(lambda s: s.rolling(smooth_win, center=True, min_periods=1).mean())
        if show_ci:
            out["confidence_limit_low"] = out.groupby("locationabbr")["confidence_limit_low"].transform(lambda s: s.rolling(smooth_win, center=True, min_periods=1).mean())
            out["confidence_limit_high"] = out.groupby("locationabbr")["confidence_limit_high"].transform(lambda s: s.rolling(smooth_win, center=True, min_periods=1).mean())
    if normalize:
        base = out.groupby("locationabbr")["data_value"].transform("first")
        out["data_value"] = (out["data_value"] / base) * 100.0
        if show_ci:
            out["confidence_limit_low"] = (out["confidence_limit_low"] / base) * 100.0
            out["confidence_limit_high"] = (out["confidence_limit_high"] / base) * 100.0
    return out

df_f = prep_ts(df_f)

national = (
    df_f.groupby("year", as_index=False)["data_value"].mean(numeric_only=True)
    .rename(columns={"data_value":"national_avg"})
)
if len(national) and normalize:
    base = national["national_avg"].iloc[0]
    if base and base != 0:
        national["national_avg"] = (national["national_avg"]/base)*100.0

map_year_default = int(df_f["year"].max()) if len(df_f) else ymax
map_year = st.slider("Map Year", int(df_f["year"].min()), int(df_f["year"].max()), map_year_default, key="map_year",
                     help="Controls the year shown on the choropleth and the KPI values below.")
df_map = df_f[df_f["year"] == map_year].copy()

if len(df_map):
    kpi_avg = float(df_map["data_value"].mean())
    kpi_min = float(df_map["data_value"].min())
    kpi_max = float(df_map["data_value"].max())
else:
    kpi_avg = kpi_min = kpi_max = float("nan")

colA, colB, colC = st.columns(3)
colA.metric("Average Prevalence (%)", f"{kpi_avg:,.2f}")
colB.metric("Minimum (%)", f"{kpi_min:,.2f}")
colC.metric("Maximum (%)", f"{kpi_max:,.2f}")

title_label = f"{topic} — {question} — {response}"
st.markdown(f"### 🩺 State-wise Trends: **{title_label}**")
st.caption("Tip: pick one or more regions/states on the left. Use 'Top N' to auto-highlight leaders in the latest year.")

fig = go.Figure()

for state in sorted(df_f['locationabbr'].unique()):
    d = df_f[df_f["locationabbr"] == state]
    fig.add_trace(go.Scatter(
        x=d["year"], y=d["data_value"], mode="lines",
        line=dict(width=1),
        opacity=0.18,
        hoverinfo="skip",
        showlegend=False,
        name=state
    ))

palette = px.colors.qualitative.Set2 + px.colors.qualitative.D3 + px.colors.qualitative.Bold

for i, state in enumerate(states):
    d = df_f[df_f["locationabbr"] == state]
    color = palette[i % len(palette)]
    if show_ci and {"confidence_limit_low","confidence_limit_high"}.issubset(d.columns):
        fig.add_trace(go.Scatter(
            x=pd.concat([d["year"], d["year"][::-1]]),
            y=pd.concat([d["confidence_limit_high"], d["confidence_limit_low"][::-1]]),
            fill="toself",
            fillcolor=color.replace("rgb", "rgba").replace(")", ",0.15)"),
            line=dict(color="rgba(0,0,0,0)"),
            hoverinfo="skip",
            showlegend=False,
            name=f"{state} CI"
        ))
    fig.add_trace(go.Scatter(
        x=d["year"], y=d["data_value"], mode="lines+markers",
        line=dict(width=3, color=color),
        marker=dict(size=6),
        name=state,
        hovertemplate="<b>%{customdata}</b><br>Year %{x}<br>Prevalence: %{y:.2f}%",
        customdata=d["locationdesc"],
    ))

if len(national):
    fig.add_trace(go.Scatter(
        x=national["year"], y=national["national_avg"],
        mode="lines",
        line=dict(width=4, dash="dash", color="#FFFFFF"),
        name="U.S. Average",
        hovertemplate="<b>U.S. Average</b><br>Year %{x}<br>Prevalence: %{y:.2f}%"
    ))

ylabel = "Index (first year = 100)" if normalize else "Prevalence (%)"
fig.update_layout(
    height=520,
    margin=dict(l=20,r=20,t=40,b=20),
    xaxis_title="Year",
    yaxis_title=ylabel,
    template="plotly_dark",
    legend_title_text="Highlighted States"
)
st.plotly_chart(fig, use_container_width=True, config={"displaylogo": False})

st.markdown("#### 🗺️ State comparison map")
color_title = "Index" if normalize else "Prevalence (%)"
map_fig = px.choropleth(
    df_map,
    locations="locationabbr",
    locationmode="USA-states",
    color="data_value",
    hover_name="locationdesc",
    scope="usa",
    color_continuous_scale="Viridis",
    title=f"{title_label} — {map_year}",
    labels={"data_value": color_title}
)
map_fig.update_layout(height=520, margin=dict(l=10,r=10,t=50,b=10), template="plotly_dark",
                      coloraxis_colorbar_title=color_title)
st.plotly_chart(map_fig, use_container_width=True, config={"displaylogo": False})

with st.expander("🔢 Show data table for selected year"):
    st.dataframe(
        df_map[["locationabbr","locationdesc","region","year","data_value","confidence_limit_low","confidence_limit_high"]]
        .sort_values("data_value", ascending=False)
        .reset_index(drop=True),
        use_container_width=True
    )

st.caption("Source: U.S. Centers for Disease Control and Prevention (CDC) — Behavioral Risk Factor Surveillance System (BRFSS), Age-Adjusted Prevalence, 2011–present.")
