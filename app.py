import time
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

st.set_page_config(page_title="DemandPulse | Live Forecasting", page_icon="📈", layout="wide")

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@400;500;700&family=JetBrains+Mono:wght@500&display=swap');
html, body, [class*="css"] { font-family: 'Space Grotesk', sans-serif; }
[data-testid="stToolbar"], footer { display: none; }
.block-container { padding-top: 4rem; max-width: 1400px; }
header[data-testid="stHeader"] { background: transparent; }
.stApp {
  background:
    radial-gradient(1200px 600px at 10% -10%, #1b2550 0%, transparent 60%),
    radial-gradient(900px 500px at 100% 0%, #3b1d5e 0%, transparent 55%), #0b1020;
}
.brand { font-size: 2.3rem; font-weight: 700; line-height: 1.3; padding-bottom: 4px; display: inline-block;
  background: linear-gradient(90deg,#22d3ee,#a78bfa,#f472b6);
  -webkit-background-clip: text; -webkit-text-fill-color: transparent; }
.sub { color: #94a3b8; margin: 2px 0 14px 0; }
.live { display:inline-flex; align-items:center; gap:8px; padding:4px 12px; border-radius:999px;
  background:rgba(34,211,238,.1); border:1px solid rgba(34,211,238,.4); color:#22d3ee;
  font-family:'JetBrains Mono',monospace; font-size:.8rem; }
.dot { width:8px; height:8px; border-radius:50%; background:#22d3ee; animation:pulse 1.2s infinite; }
.paused { color:#94a3b8; border-color:rgba(148,163,184,.4); background:rgba(148,163,184,.08); }
.paused .dot { animation:none; background:#64748b; }
@keyframes pulse { 0%{box-shadow:0 0 0 0 rgba(34,211,238,.7)} 100%{box-shadow:0 0 0 12px rgba(34,211,238,0)} }
.card { background:rgba(255,255,255,.04); border:1px solid rgba(255,255,255,.08);
  border-radius:16px; padding:16px 18px; backdrop-filter:blur(8px); }
.card .label { color:#94a3b8; font-size:.75rem; text-transform:uppercase; letter-spacing:.1em; }
.card .value { font-size:1.9rem; font-weight:700; color:#f1f5f9; }
.card .delta { font-family:'JetBrains Mono',monospace; font-size:.8rem; }
.good{color:#34d399} .warn{color:#fbbf24} .bad{color:#f87171} .info{color:#a78bfa}
.feed-item { padding:8px 12px; border-left:3px solid; margin-bottom:6px;
  background:rgba(255,255,255,.03); border-radius:0 10px 10px 0; font-size:.86rem; color:#cbd5e1; }
.section { color:#e2e8f0; font-weight:600; font-size:1.05rem; margin:18px 0 6px 0; }
</style>
""", unsafe_allow_html=True)


# ---------------- Data ----------------
@st.cache_data
def load():
    log = pd.read_csv("data/live_log.csv", parse_dates=["date"])
    det = pd.read_csv("data/live_predictions.csv", parse_dates=["date"])
    return log, det


def smape(a, p):
    d = (np.abs(a) + np.abs(p)) / 2
    return float(np.where(d == 0, 0, np.abs(a - p) / d).mean() * 100)


def card(label, value, delta="", cls="good"):
    return (f'<div class="card"><div class="label">{label}</div>'
            f'<div class="value">{value}</div><div class="delta {cls}">{delta}</div></div>')


log, det = load()
retrain_set = set(log.loc[log["retrained"], "date"])

# ---------------- Sidebar ----------------
st.sidebar.markdown("### ⚙️ Controls")
store = st.sidebar.selectbox("Store", ["All"] + sorted(det["store"].unique().tolist()))
item = st.sidebar.selectbox("Item", ["All"] + sorted(det["item"].unique().tolist()))
speed = st.sidebar.slider("Speed (seconds per day)", 0.1, 2.0, 0.5, 0.1)

# ---------------- Filter + aggregate ----------------
d = det
if store != "All":
    d = d[d["store"] == store]
if item != "All":
    d = d[d["item"] == item]
daily = d.groupby("date").agg(actual=("sales", "sum"), forecast=("pred", "sum")).reset_index()
N = len(daily)

# ---------------- Play / pause state ----------------
if "day" not in st.session_state:
    st.session_state.day = 14
if "playing" not in st.session_state:
    st.session_state.playing = False


def toggle():
    st.session_state.playing = not st.session_state.playing


def restart():
    st.session_state.day = 14
    st.session_state.playing = False


if st.session_state.playing:
    if st.session_state.day < N:
        st.session_state.day += 1
    else:
        st.session_state.playing = False

c1, c2 = st.sidebar.columns(2)
c1.button("⏸ Pause" if st.session_state.playing else "▶ Play", on_click=toggle, use_container_width=True)
c2.button("↺ Restart", on_click=restart, use_container_width=True)
st.sidebar.slider("Scrub through time (day)", 2, N, key="day")

n = st.session_state.day
view = daily.iloc[:n]
last = view.iloc[-1]
cur_date = last["date"]

# ---------------- Header ----------------
badge = ('<span class="live"><span class="dot"></span>LIVE STREAM</span>' if st.session_state.playing
         else '<span class="live paused"><span class="dot"></span>PAUSED</span>')
st.markdown(f'<div class="brand">DemandPulse</div>'
            f'<div class="sub">Real-time demand forecasting · each forecast is made <b>before</b> that day\'s '
            f'sales arrive · {badge}</div>', unsafe_allow_html=True)
st.progress(n / N, text=f"Day {n} of {N} · {cur_date:%A, %d %b %Y}")

# ---------------- KPI cards ----------------
day_rows = d[d["date"] == cur_date]
err_pct = abs(last["actual"] - last["forecast"]) / max(last["actual"], 1) * 100
avg_err = (abs(view["actual"] - view["forecast"]) / view["actual"].clip(lower=1)).mean() * 100
item_smape = smape(day_rows["sales"].values, day_rows["pred"].values)
retrains = sum(1 for x in retrain_set if x <= cur_date)
diff = last["forecast"] - last["actual"]
cls = "good" if err_pct < 2 else ("warn" if err_pct < 4 else "bad")

k = st.columns(5)
k[0].markdown(card("Actual sales", f"{int(last['actual']):,}", "units today", "info"), unsafe_allow_html=True)
k[1].markdown(card("Forecast", f"{int(round(last['forecast'])):,}", f"{diff:+.0f} vs actual", cls), unsafe_allow_html=True)
k[2].markdown(card("Total error today", f"{err_pct:.1f}%", "lower is better", cls), unsafe_allow_html=True)
k[3].markdown(card("Avg accuracy so far", f"{100 - avg_err:.1f}%", f"avg error {avg_err:.1f}%", "good"), unsafe_allow_html=True)
k[4].markdown(card("Model retrains", f"{retrains}", f"item-level SMAPE {item_smape:.1f}%", "info"), unsafe_allow_html=True)

# ---------------- Main chart + event feed ----------------
left, right = st.columns([3, 1])

with left:
    st.markdown('<div class="section">Actual vs forecast</div>', unsafe_allow_html=True)
    band = avg_err / 100
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=view["date"], y=view["forecast"] * (1 + band), mode="lines",
                             line=dict(width=0), showlegend=False, hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=view["date"], y=view["forecast"] * (1 - band), mode="lines",
                             line=dict(width=0), fill="tonexty", fillcolor="rgba(167,139,250,.18)",
                             name="Typical error band", hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=view["date"], y=view["forecast"], name="Forecast", mode="lines",
                             line=dict(color="#a78bfa", width=2.5, dash="dash")))
    fig.add_trace(go.Scatter(x=view["date"], y=view["actual"], name="Actual", mode="lines",
                             line=dict(color="#22d3ee", width=3)))
    fig.add_trace(go.Scatter(x=[cur_date], y=[last["actual"]], mode="markers", showlegend=False,
                             marker=dict(size=13, color="#22d3ee", line=dict(width=4, color="rgba(34,211,238,.3)"))))
    for rd in [x for x in retrain_set if x <= cur_date]:
        fig.add_shape(type="line", x0=rd.to_pydatetime(), x1=rd.to_pydatetime(), y0=0, y1=1,
                      yref="paper", line=dict(color="#fbbf24", width=1, dash="dot"))
        fig.add_annotation(x=rd.to_pydatetime(), y=1, yref="paper", text="⟳ retrained",
                           showarrow=False, font=dict(color="#fbbf24", size=10), yanchor="bottom")
    y_max = max(daily["actual"].max(), daily["forecast"].max()) * 1.15
    fig.update_layout(template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                      height=400, margin=dict(l=10, r=10, t=20, b=10), hovermode="x unified",
                      legend=dict(orientation="h", y=1.12),
                      xaxis=dict(range=[daily["date"].min(), daily["date"].max()], gridcolor="rgba(255,255,255,.05)"),
                      yaxis=dict(range=[0, y_max], title="Units sold", gridcolor="rgba(255,255,255,.05)"))
    st.plotly_chart(fig, use_container_width=True)

with right:
    st.markdown('<div class="section">Event feed</div>', unsafe_allow_html=True)
    feed = []
    for _, r in view.tail(6).iloc[::-1].iterrows():
        e = abs(r["actual"] - r["forecast"]) / max(r["actual"], 1) * 100
        color, txt = (("#34d399", "on target") if e < 2 else
                      (("#fbbf24", "slightly off") if e < 4 else ("#f87171", "big miss")))
        feed.append(f'<div class="feed-item" style="border-color:{color}"><b>{r["date"]:%d %b}</b> · {txt}<br>'
                    f'forecast {int(round(r["forecast"])):,} vs actual {int(r["actual"]):,} ({e:.1f}%)</div>')
        if r["date"] in retrain_set:
            feed.append('<div class="feed-item" style="border-color:#fbbf24">⟳ <b>Model retrained</b> on fresh data</div>')
    st.markdown("".join(feed), unsafe_allow_html=True)

# ---------------- Heatmap + scatter ----------------
a, b = st.columns(2)

with a:
    st.markdown('<div class="section">Error heatmap: store × day (last 21 days)</div>', unsafe_allow_html=True)
    h = det if item == "All" else det[det["item"] == item]
    hs = h.groupby(["store", "date"]).agg(a=("sales", "sum"), f=("pred", "sum")).reset_index()
    hs["err"] = (hs["a"] - hs["f"]).abs() / hs["a"].clip(lower=1) * 100
    dates = sorted(hs.loc[hs["date"] <= cur_date, "date"].unique())[-21:]
    pv = hs[hs["date"].isin(dates)].pivot(index="store", columns="date", values="err")
    hm = go.Figure(go.Heatmap(z=pv.values, x=pv.columns, y=[f"Store {s}" for s in pv.index],
                              colorscale=[[0, "#0f766e"], [0.5, "#a78bfa"], [1, "#f472b6"]],
                              colorbar=dict(title="Error %"),
                              hovertemplate="%{y}<br>%{x|%d %b}<br>error %{z:.1f}%<extra></extra>"))
    hm.update_layout(template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                     height=360, margin=dict(l=10, r=10, t=10, b=10))
    st.plotly_chart(hm, use_container_width=True)

with b:
    st.markdown(f'<div class="section">Forecast vs actual per store-item ({cur_date:%d %b})</div>',
                unsafe_allow_html=True)
    sc = go.Figure()
    mx = float(max(day_rows["sales"].max(), day_rows["pred"].max())) * 1.05
    sc.add_trace(go.Scatter(x=[0, mx], y=[0, mx], mode="lines", showlegend=False,
                            line=dict(color="rgba(255,255,255,.3)", dash="dot"), hoverinfo="skip"))
    sc.add_trace(go.Scatter(x=day_rows["sales"], y=day_rows["pred"], mode="markers", showlegend=False,
                            marker=dict(size=7, color=day_rows["store"], colorscale="Turbo", opacity=.75),
                            text=[f"Store {s} · Item {i}" for s, i in zip(day_rows["store"], day_rows["item"])],
                            hovertemplate="%{text}<br>actual %{x}<br>forecast %{y:.1f}<extra></extra>"))
    sc.update_layout(template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                     height=360, margin=dict(l=10, r=10, t=10, b=10),
                     xaxis=dict(title="Actual", gridcolor="rgba(255,255,255,.05)"),
                     yaxis=dict(title="Forecast", gridcolor="rgba(255,255,255,.05)"))
    st.plotly_chart(sc, use_container_width=True)

# ---------------- Biggest misses ----------------
st.markdown(f'<div class="section">Biggest forecast misses on {cur_date:%d %b}</div>', unsafe_allow_html=True)
miss = day_rows.copy()
miss["Miss (units)"] = (miss["pred"] - miss["sales"]).abs().round(1)
miss = miss.sort_values("Miss (units)", ascending=False).head(8)
miss = miss.rename(columns={"store": "Store", "item": "Item", "sales": "Actual", "pred": "Forecast"})
miss["Forecast"] = miss["Forecast"].round(1)
st.dataframe(miss[["Store", "Item", "Actual", "Forecast", "Miss (units)"]], hide_index=True,
             use_container_width=True,
             column_config={"Miss (units)": st.column_config.ProgressColumn(
                 "Miss (units)", min_value=0, max_value=float(max(miss["Miss (units)"].max(), 1)), format="%.1f")})

# ---------------- Auto-advance ----------------
if st.session_state.playing:
    time.sleep(speed)
    st.rerun()