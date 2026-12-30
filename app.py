"""Streamlit edition of the four-page European Bank Power BI report."""

import base64
from html import escape
from pathlib import Path

import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st


ROOT = Path(__file__).resolve().parent
DATA = ROOT / "European_Bank.csv"
ASSETS = ROOT / "dashboard_assets"
NAVY = "#1F2A44"
TEAL = "#0F9D8A"
CORAL = "#F26B5B"
BLUE = "#3B6FB6"
MUTED = "#5F6B7D"
GRID = "#E1E7EF"
RISK_SCALE = LinearSegmentedColormap.from_list("bank_risk", ["#D7F1EC", "#F6F7FA", "#F26B5B"])
PAGES = ("Overview", "Customer Profile", "Engagement", "High-Value Risk")
HEADERS = ("Customer Churn Overview", "Customer Profile", "Engagement & Products", "High-Value Customer Risk")
SUBTITLES = (
    "Overall retention position and churn by country",
    "Churn by age group, gender and tenure",
    "Churn by number of products and member activity",
    "Inactive high-balance customers to act on first",
)
HEADER_FILES = ("header_overview.png", "header_customer_profile.png", "header_engagement.png", "header_high_value_risk.png")
FILTERS = ("geography_filter", "gender_filter", "activity_filter")

st.set_page_config(page_title="European Bank | Churn Analytics", page_icon="🏦", layout="wide")

st.markdown(
    """
    <style>
    .stApp {background: #F3F6FA; color: #1F2A44;}
    [data-testid="stMainBlockContainer"] {max-width: 1600px; padding-top: 1.6rem; padding-bottom: 2rem;}
    section[data-testid="stSidebar"] {background: linear-gradient(180deg,#202C49,#131C30); color:#F4F7FB;}
    section[data-testid="stSidebar"] [data-testid="stMarkdownContainer"],
    section[data-testid="stSidebar"] label,
    section[data-testid="stSidebar"] label p {color:#F4F7FB !important;}
    section[data-testid="stSidebar"] [data-baseweb="select"] > div {
        background:#FFFFFF !important; border-color:#B6C6DC !important; color:#1F2A44 !important;
    }
    section[data-testid="stSidebar"] [data-baseweb="select"] :is(div, span, input) {
        color:#1F2A44 !important; -webkit-text-fill-color:#1F2A44 !important; opacity:1 !important;
    }
    section[data-testid="stSidebar"] [data-baseweb="select"] input::placeholder {
        color:#526579 !important; -webkit-text-fill-color:#526579 !important; opacity:1 !important;
    }
    section[data-testid="stSidebar"] [data-baseweb="select"] [data-baseweb="tag"] {
        background:#D7F1EC !important; color:#16443F !important;
    }
    section[data-testid="stSidebar"] [data-baseweb="select"] [data-baseweb="tag"] * {
        color:#16443F !important; -webkit-text-fill-color:#16443F !important;
    }
    section[data-testid="stSidebar"] [data-baseweb="select"] svg {color:#526579 !important;}
    section[data-testid="stSidebar"] [data-testid="stButton"] button {
        background:#087F75 !important; border:1px solid #087F75 !important;
    }
    section[data-testid="stSidebar"] [data-testid="stButton"] button :is(p, span, div) {
        color:#FFFFFF !important; -webkit-text-fill-color:#FFFFFF !important;
    }
    section[data-testid="stSidebar"] [data-testid="stButton"] button:hover {
        background:#06685F !important; border-color:#06685F !important;
    }
    [role="listbox"] {background:#FFFFFF !important; color:#1F2A44 !important;}
    [role="listbox"] [role="option"] {color:#1F2A44 !important;}
    section[data-testid="stSidebar"] [data-testid="stRadio"] label {padding:5px 8px; border-radius:8px;}
    .brand {padding:15px 0 20px; border-bottom:1px solid #465B82; margin-bottom:16px;}
    .brand-mark {display:inline-flex; width:34px; height:34px; border-radius:10px; align-items:center; justify-content:center; background:#293C60; margin-right:9px; vertical-align:middle;}
    .brand-ring {width:19px; height:19px; border:3px solid #0F9D8A; border-right-color:#F26B5B; border-radius:50%;}
    .brand-name {font-size:17px; font-weight:750; color:#fff; vertical-align:middle;}
    .brand-sub {font-size:12px; color:#B3C2DD; margin:6px 0 0 45px; letter-spacing:.06em;}
    .report-header {position:relative; border-radius:12px; background-color:#FAFAFA;
        border-bottom:3px solid #DCE4EF; min-height:88px; padding:10px 16px 12px 78px; margin:0 0 18px; box-sizing:border-box;
        display:flex; flex-direction:column; justify-content:center;}
    .report-header::before {content:""; position:absolute; left:8px; top:50%; transform:translateY(-50%);
        width:62px; height:64px; background-image:var(--header-image); background-repeat:no-repeat;
        background-size:auto 64px; background-position:left center; border-radius:10px;}
    .report-header h1 {font-family:"Segoe UI",Arial,sans-serif; color:#1F2A44; font-size:clamp(23px,2.2vw,34px); font-weight:700; line-height:1.15; margin:0;}
    .report-header p {font-size:15px; color:#5F6B7D; margin:5px 0 0; line-height:1.3;}
    .kpi {background:white; border:1px solid #DCE4EF; border-top:4px solid var(--accent); border-radius:12px;
        padding:15px 17px 17px; min-height:106px; box-shadow:0 2px 7px #1F2A440A; box-sizing:border-box;}
    .kpi-label {font-size:14px; color:#5F6B7D; font-weight:600; line-height:1.3;}
    .kpi-value {font-size:clamp(23px,2.1vw,36px); color:#1F2A44; font-weight:700; line-height:1.3; margin-top:6px; font-variant-numeric:tabular-nums;}
    [data-testid="stVerticalBlockBorderWrapper"] {background:#FFFFFF; border-color:#DCE4EF !important; border-radius:12px !important;}
    .section-label {font-size:11px; font-weight:700; letter-spacing:.12em; color:#5F6B7D; text-transform:uppercase;}
    .action {border-left:3px solid #0F9D8A; padding:3px 0 5px 12px; margin:12px 0; color:#1F2A44; font-size:14px;}
    .action b {display:block; margin-bottom:3px;}
    @media(max-width:700px) {.report-header {padding-left:14px;} .report-header::before {display:none;} .kpi {min-height:90px; padding:10px;}}
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_data
def load_data(path: str, modified: float) -> pd.DataFrame:
    data = pd.read_csv(path)
    required = {"CustomerId", "Geography", "Gender", "Age", "Tenure", "Balance",
                "NumOfProducts", "IsActiveMember", "Exited"}
    missing = required.difference(data.columns)
    if missing:
        raise ValueError("Missing columns: " + ", ".join(sorted(missing)))
    data = data.copy()
    data["Activity"] = data["IsActiveMember"].map({1: "Active", 0: "Inactive"})
    data["Status"] = data["Exited"].map({1: "Churned", 0: "Retained"})
    data["Age Group"] = pd.cut(
        data["Age"], bins=[0, 29, 39, 49, 59, 69, 79, 89, 120],
        labels=["Under 30", "30–39", "40–49", "50–59", "60–69", "70–79", "80–89", "90+"],
    )
    return data


def clear_filters():
    for key in FILTERS:
        st.session_state[key] = []


def sidebar(data):
    with st.sidebar:
        st.markdown(
            '<div class="brand"><span class="brand-mark"><span class="brand-ring"></span></span>'
            '<span class="brand-name">Churn Analytics</span><div class="brand-sub">EUROPEAN BANK</div></div>',
            unsafe_allow_html=True,
        )
        st.markdown('<div class="section-label" style="color:#B3C2DD">Report pages</div>', unsafe_allow_html=True)
        page = st.radio("Report pages", PAGES, label_visibility="collapsed")
        st.divider()
        st.markdown('<div class="section-label" style="color:#B3C2DD">Filters</div>', unsafe_allow_html=True)
        geography = st.multiselect("Geography", sorted(data["Geography"].dropna().unique()), key=FILTERS[0], placeholder="All countries")
        gender = st.multiselect("Gender", sorted(data["Gender"].dropna().unique()), key=FILTERS[1], placeholder="All genders")
        activity = st.multiselect("Activity", ["Active", "Inactive"], key=FILTERS[2], placeholder="All activity")
        st.button("Clear filters", on_click=clear_filters, width="stretch")
        st.caption("Filters apply across all four pages.")
    selected = data
    for column, values in [("Geography", geography), ("Gender", gender), ("Activity", activity)]:
        if values:
            selected = selected[selected[column].isin(values)]
    return page, selected


def header(page):
    i = PAGES.index(page)
    image = ""
    path = ASSETS / HEADER_FILES[i]
    if path.exists():
        image = "data:image/png;base64," + base64.b64encode(path.read_bytes()).decode("ascii")
    background = f' style="--header-image:url({image})"' if image else ""
    st.markdown(
        f'<div class="report-header"{background}><h1>{escape(HEADERS[i])}</h1>'
        f'<p>{escape(SUBTITLES[i])}</p></div>', unsafe_allow_html=True,
    )


def kpis(items):
    for col, (label, value, accent) in zip(st.columns(len(items)), items):
        with col:
            st.markdown(
                f'<div class="kpi" style="--accent:{accent}"><div class="kpi-label">{escape(label)}</div>'
                f'<div class="kpi-value">{escape(value)}</div></div>', unsafe_allow_html=True,
            )


def rate(data):
    return float(data["Exited"].mean()) if len(data) else None


def percent(value):
    return f"{value:.2%}" if value is not None and pd.notna(value) else "—"


def grouped(data, column):
    return data.groupby(column, observed=True, sort=True)["Exited"].agg(customers="size", churn="sum", rate="mean").reset_index()


def styled(fig, height=340, **kwargs):
    fig.update_layout(
        height=height, paper_bgcolor="white", plot_bgcolor="white",
        font=dict(family="Segoe UI, Arial, sans-serif", size=13, color=NAVY),
        margin=dict(l=18, r=24, t=12, b=28), hoverlabel=dict(bgcolor="white", font_color=NAVY),
        **kwargs,
    )
    fig.update_xaxes(gridcolor=GRID, zeroline=False, automargin=True)
    fig.update_yaxes(gridcolor=GRID, zeroline=False, automargin=True)
    return fig


def chart(fig):
    st.plotly_chart(fig, width="stretch", theme=None, config={"displayModeBar": False})


def rate_columns(data, column, color=TEAL):
    g = grouped(data, column)
    fig = go.Figure(go.Bar(
        x=g[column].astype(str), y=g["rate"], marker_color=color, text=g["rate"],
        texttemplate="%{text:.1%}", textposition="outside",
        customdata=g[["customers"]], hovertemplate="%{x}<br>Churn: %{y:.2%}<br>Customers: %{customdata[0]:,}<extra></extra>",
    ))
    styled(fig)
    fig.update_yaxes(tickformat=".0%", range=[0, min(1.15, max(0.1, float(g["rate"].max()) * 1.22))])
    return fig


def rate_bars(data, column):
    g = grouped(data, column).sort_values("rate", ascending=True)
    fig = go.Figure(go.Bar(
        x=g["rate"], y=g[column].astype(str), orientation="h", marker_color=TEAL,
        text=g["rate"], texttemplate="%{text:.2%}", textposition="outside",
        customdata=g[["customers"]], hovertemplate="%{y}<br>Churn: %{x:.2%}<br>Customers: %{customdata[0]:,}<extra></extra>",
    ))
    styled(fig)
    fig.update_xaxes(tickformat=".0%", range=[0, min(1.2, max(.1, float(g["rate"].max()) * 1.25))])
    return fig


def status_stack(data, column, height=340):
    counts = pd.crosstab(data[column], data["Status"]).reindex(columns=["Retained", "Churned"], fill_value=0)
    shares = counts.div(counts.sum(axis=1), axis=0)
    fig = go.Figure()
    for status, color in [("Retained", TEAL), ("Churned", CORAL)]:
        fig.add_bar(name=status, y=shares.index.astype(str), x=shares[status], orientation="h",
                    marker_color=color, customdata=counts[status],
                    text=[f"{share:.1%}" if share > 0 else "" for share in shares[status]],
                    textposition="inside", insidetextanchor="middle",
                    insidetextfont=dict(color="#102536", size=15),
                    hovertemplate="%{y}<br>%{fullData.name}: %{x:.2%}<br>Customers: %{customdata:,}<extra></extra>")
    styled(fig, height=height, barmode="stack", legend=dict(orientation="h", y=-.22, x=0))
    fig.update_xaxes(tickformat=".0%", range=[0, 1])
    return fig


def overview(data):
    r = rate(data)
    kpis([
        ("Total Customers", f"{data['CustomerId'].nunique():,}", TEAL),
        ("Churned Customers", f"{int(data['Exited'].sum()):,}", CORAL),
        ("Churn Rate", percent(r), CORAL),
        ("Retention Rate", percent(1-r), TEAL),
    ])
    st.write("")
    left, right = st.columns([2, 3])
    with left, st.container(border=True):
        st.subheader("Customer Retention Status")
        counts = data["Status"].value_counts().reindex(["Retained", "Churned"], fill_value=0)
        fig = go.Figure(go.Pie(
            labels=counts.index, values=counts.values, hole=.64, sort=False,
            marker=dict(colors=[TEAL, CORAL], line=dict(color="white", width=2)),
            textinfo="percent", hovertemplate="%{label}<br>%{value:,} customers<br>%{percent}<extra></extra>",
        ))
        styled(fig, height=340, showlegend=True, legend=dict(orientation="h", x=.5, xanchor="center", y=-.05))
        fig.update_layout(margin=dict(l=18, r=24, t=12, b=48))
        chart(fig)
    with right, st.container(border=True):
        st.subheader("Churn Rate by Country")
        chart(rate_bars(data, "Geography"))


def profile(data):
    left, right = st.columns([3, 2])
    with left, st.container(border=True):
        st.subheader("Churn Rate by Age Group")
        chart(rate_columns(data, "Age Group"))
    with right, st.container(border=True):
        st.subheader("Churn Rate by Gender")
        chart(rate_columns(data, "Gender", BLUE))
    with st.container(border=True):
        st.subheader("Churn Rate by Tenure")
        g = grouped(data, "Tenure")
        fig = go.Figure(go.Scatter(
            x=g["Tenure"], y=g["rate"], mode="lines+markers", line=dict(color=TEAL, width=3),
            marker=dict(size=8), customdata=g[["customers"]],
            hovertemplate="Tenure: %{x}<br>Churn: %{y:.2%}<br>Customers: %{customdata[0]:,}<extra></extra>",
        ))
        styled(fig, height=290)
        fig.update_yaxes(tickformat=".0%")
        fig.update_xaxes(dtick=1, title="Tenure")
        chart(fig)


def engagement(data):
    left, right = st.columns(2)
    with left, st.container(border=True):
        st.subheader("Customers and Churn Rate by Products")
        g = grouped(data, "NumOfProducts")
        fig = make_subplots(specs=[[{"secondary_y": True}]])
        fig.add_trace(go.Bar(x=g["NumOfProducts"], y=g["customers"], name="Customers", marker_color=BLUE), secondary_y=False)
        fig.add_trace(go.Scatter(x=g["NumOfProducts"], y=g["rate"], name="Churn Rate",
                                 mode="lines+markers", line=dict(color=CORAL, width=3)), secondary_y=True)
        styled(fig, legend=dict(orientation="h", y=-.22, x=0))
        fig.update_xaxes(dtick=1, title="Number of products")
        fig.update_yaxes(title="Customers", secondary_y=False)
        fig.update_yaxes(title="Churn rate", tickformat=".0%", range=[0, 1.05], secondary_y=True)
        chart(fig)
    with right, st.container(border=True):
        st.subheader("Retention Status by Activity")
        chart(status_stack(data, "Activity"))
    with st.container(border=True):
        st.subheader("Churn Rate by Activity and Number of Products")
        matrix = data.pivot_table(index="Activity", columns="NumOfProducts", values="Exited", aggfunc="mean")
        matrix = matrix.reindex(index=["Active", "Inactive"])
        st.dataframe(matrix.style.format("{:.2%}", na_rep="—").background_gradient(
            cmap=RISK_SCALE, vmin=0, vmax=1, axis=None
        ), width="stretch")


def risk(data, full_data, cutoff):
    high = data[data["Balance"] >= cutoff]
    inactive = high[high["Activity"] == "Inactive"]
    churned = int(inactive["Exited"].sum())
    kpis([
        ("High-Balance Customers", f"{len(high):,}", TEAL),
        ("Inactive High-Balance", f"{len(inactive):,}", BLUE),
        ("Churned from Inactive", f"{churned:,}", CORAL),
        ("Inactive Churn Rate", percent(rate(inactive)), CORAL),
    ])
    st.caption(f"High balance means at or above the full dataset’s 75th percentile ({cutoff:,.2f} in source balance units). The cutoff stays fixed when filters change.")
    st.write("")
    left, right = st.columns([2.2, 1])
    with left, st.container(border=True, height=700):
        st.subheader("Where to Act First: Inactive High-Balance Customers")
        if inactive.empty:
            st.info("No inactive high-balance customers match the filters.")
        else:
            t = inactive.groupby(["Geography", "Age Group"], observed=True)["Exited"].agg(
                Customers="size", Churned="sum", Churn_Rate="mean"
            ).reset_index().sort_values(["Churned", "Customers"], ascending=False)
            t["Churn Rate"] = t.pop("Churn_Rate").map(percent)
            # Keep the table inside the same-height panel as Recommended Actions.
            row_height = 35
            st.dataframe(
                t, hide_index=True, width="stretch", row_height=row_height,
                height=min((len(t) + 1) * row_height + 4, 590),
            )
    with right, st.container(border=True, height=700):
        st.subheader("Recommended Actions")
        st.caption("Strategy suggestions for the full population.")
        baseline = full_data[(full_data["Balance"] >= cutoff) & (full_data["Activity"] == "Inactive")]
        middle = baseline[baseline["Age"].between(40, 59)]
        germany = baseline[(baseline["Geography"] == "Germany") & baseline["Age"].between(40, 49)]
        multi = full_data[full_data["NumOfProducts"] >= 3]
        actions = [
            ("Contact first", f"{int(middle['Exited'].sum()):,} of {len(middle):,} inactive high-balance customers aged 40–59 left. Assign relationship managers and compare outcomes with a group not contacted."),
            ("Review Germany", f"{int(germany['Exited'].sum()):,} of {len(germany):,} inactive high-balance customers in Germany aged 40–49 left. Investigate before testing an offer."),
            ("Re-engage inactive customers", f"{int(baseline['Exited'].sum()):,} of {len(baseline):,} inactive high-balance customers left. Test an activity campaign and track retention."),
            ("Review 3+ product holders", f"{int(multi['Exited'].sum()):,} of {len(multi):,} customers with three or more products left. Check product fit before additional cross-selling."),
        ]
        for title, description in actions:
            st.markdown(f'<div class="action"><b>{escape(title)}</b>{escape(description)}</div>', unsafe_allow_html=True)


def main():
    try:
        data = load_data(str(DATA), DATA.stat().st_mtime)
    except (OSError, ValueError, pd.errors.ParserError) as exc:
        st.error(f"Could not load European_Bank.csv. Keep it beside app.py. {exc}")
        st.stop()
    page, selected = sidebar(data)
    header(page)
    if selected.empty:
        st.info("No customers match these filters. Use Clear filters in the sidebar.")
        return
    if page == "Overview":
        overview(selected)
    elif page == "Customer Profile":
        profile(selected)
    elif page == "Engagement":
        engagement(selected)
    else:
        risk(selected, data, float(data["Balance"].quantile(.75)))
    st.caption(f"Showing {selected['CustomerId'].nunique():,} of {data['CustomerId'].nunique():,} customers · European Bank")


if __name__ == "__main__":
    main()
