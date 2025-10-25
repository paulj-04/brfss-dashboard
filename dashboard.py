import streamlit as st
import pandas as pd
import plotly.express as px

st.set_page_config(page_title="BRFSS Dashboard", layout="wide")

# Load the data
df = pd.read_csv("BRFSS_Cleaned_Standardized.csv")

st.title("Behavioral Risk Factor Surveillance System (BRFSS) Dashboard")

# Filters
col1, col2 = st.columns(2)
with col1:
    topic = st.selectbox("Select Topic", sorted(df['topic'].unique()))
with col2:
    year = st.slider("Select Year", int(df['year'].min()), int(df['year'].max()), int(df['year'].max()))

filtered = df[(df['topic'] == topic) & (df['year'] == year)]

# --- Choropleth Map ---
st.subheader(f"📊 {topic} Across States ({year})")
fig_map = px.choropleth(filtered,
                        locations='locationabbr',
                        locationmode='USA-states',
                        color='data_value',
                        hover_name='locationdesc',
                        title=f"{topic} Prevalence in {year}",
                        color_continuous_scale='Viridis',
                        scope='usa')
st.plotly_chart(fig_map, use_container_width=True)

# --- Trend Chart ---
st.subheader(f"📈 {topic} Trend Over Time (All States)")
trend = df[df['topic'] == topic]
fig_trend = px.line(trend, x='year', y='data_value', color='locationabbr',
                    title=f"{topic} Trends by State (2011–Present)",
                    labels={'data_value': 'Prevalence (%)', 'year': 'Year'})
st.plotly_chart(fig_trend, use_container_width=True)
