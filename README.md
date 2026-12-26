import streamlit as st
import pandas as pd
import numpy as np
from datetime import datetime
from pathlib import Path

st.set_page_config(page_title="NIFTY Paper Trader V2", page_icon="📊", layout="wide")
st.title("NIFTY CE/PE Paper Trader — V2")
st.caption("PAPER ONLY • No Groww order placement • API not connected")

# ---------------- Config ----------------
with st.sidebar:
    st.header("Account & risk")
    starting_capital = st.number_input("Starting capital (₹)", 10000, 5000000, 50000, 5000)
    daily_loss_cap = st.number_input("Daily loss cap (₹)", 100, 25000, 1000, 100)
    max_trades_day = st.number_input("Max trades per day", 1, 10, 2)
    lots = st.number_input("Lots per trade", 1, 10, 1)
    lot_size = st.number_input("Contract lot size", 1, 1000, 65,
                               help="Verify the applicable NIFTY lot size for the selected contract/expiry.")
    sl_pct = st.slider("Option premium stop loss (%)", 5, 50, 20)
    target_pct = st.slider("Option premium target (%)", 5, 100, 30)
    charges_roundtrip = st.number_input("Estimated all-in charges per round trip (₹)", 0.0, 1000.0, 80.0, 5.0)
    slippage_pct = st.slider("Slippage per side (%)", 0.0, 2.0, 0.2, 0.1)

st.info("Groww API is not visible in your Android account, so this build uses timestamped CSV imports. It does not invent live prices or send orders.")
st.subheader("1. Import market data")
c1,c2=st.columns(2)
with c1:
    candle_file=st.file_uploader("NIFTY 5-minute candles CSV",type=["csv"],key="candles")
with c2:
    chain_file=st.file_uploader("Option-chain snapshots CSV",type=["csv"],key="chain")

st.markdown("""
**Required candle columns:** `timestamp,open,high,low,close,volume`  
**Required option-chain columns:** `timestamp,expiry,strike,option_type,trading_symbol,ltp`  
Use exchange-time timestamps (Asia/Kolkata), matching dates and snapshots. Option-chain rows should contain CE and PE premiums for the same expiry/strike. Do not use stale snapshots.
""")

def load(upload):
    if upload is None: return None
    try:
        d=pd.read_csv(upload)
        d["timestamp"]=pd.to_datetime(d["timestamp"], errors="coerce")
        return d.dropna(subset=["timestamp"]).sort_values("timestamp")
    except Exception as e:
        st.error(f"Could not read CSV: {e}")
        return None

def add_indicators(d):
    x=d.copy()
    for col in ["open","high","low","close","volume"]:
        x[col]=pd.to_numeric(x[col],errors="coerce")
    x=x.dropna(subset=["close","high","low","volume"])
    x["date"]=x.timestamp.dt.date
    x["ema9"]=x.groupby("date")["close"].transform(lambda s:s.ewm(span=9,adjust=False).mean())
    x["ema21"]=x.groupby("date")["close"].transform(lambda s:s.ewm(span=21,adjust=False).mean())
    typ=(x.high+x.low+x.close)/3
    vol=x.volume.clip(lower=0)
    x["vwap_num"]=(typ*vol).groupby(x.date).cumsum()
    x["vwap_den"]=vol.groupby(x.date).cumsum().replace(0,np.nan)
    x["vwap"]=x.vwap_num/x.vwap_den
    delta=x.groupby("date")["close"].diff()
    gain=delta.clip(lower=0).groupby(x.date).transform(lambda s:s.ewm(alpha=1/14,adjust=False).mean())
    loss=(-delta.clip(upper=0)).groupby(x.date).transform(lambda s:s.ewm(alpha=1/14,adjust=False).mean())
    rs=gain/loss.replace(0,np.nan)
    x["rsi"]=100-100/(1+rs)
    return x

candles=load(candle_file)
chain=load(chain_file)
if candles is not None:
    missing={"open","high","low","close","volume"}-set(candles.columns)
    if missing: st.error(f"Candle CSV missing: {', '.join(sorted(missing))}"); candles=None
if chain is not None:
    missing={"expiry","strike","option_type","trading_symbol","ltp"}-set(chain.columns)
    if missing: st.error(f"Option chain CSV missing: {', '.join(sorted(missing))}"); chain=None
    else:
        chain["strike"]=pd.to_numeric(chain.strike,errors="coerce")
        chain["ltp"]=pd.to_numeric(chain.ltp,errors="coerce")
        chain["option_type"]=chain.option_type.astype(str).str.upper().str.strip()
        chain=chain[chain.option_type.isin(["CE","PE"]) & (chain.ltp>0)].copy()

# ---------------- Strategy/backtest ----------------
def run_backtest(c, oc):
    x=add_indicators(c)
    x=x.dropna(subset=["ema9","ema21","vwap","rsi"]).copy()
    if x.empty or oc is None: return pd.DataFrame(), x
    oc=oc.copy().sort_values("timestamp")
    trades=[]
    daily_count={}
    daily_net={}
    open_trade=None
    last_day=None
    for _,bar in x.iterrows():
        day=bar.timestamp.date()
        if last_day!=day:
            open_trade=None
            last_day=day
        if open_trade:
            # use latest option snapshot at or before candle timestamp
            q=oc[(oc.timestamp<=bar.timestamp)&(oc.timestamp>=bar.timestamp-pd.Timedelta(minutes=15))]
            q=q[(q.trading_symbol==open_trade["symbol"])]
            if not q.empty:
                px=float(q.iloc[-1].ltp)
                stop=open_trade["entry"]*(1-sl_pct/100)
                target=open_trade["entry"]*(1+target_pct/100)
                reason=None
                if px<=stop: reason="Stop loss"
                elif px>=target: reason="Target"
                elif bar.timestamp.time()>=datetime.strptime("15:15","%H:%M").time(): reason="Intraday square-off"
                if reason:
                    exit_px=px*(1-slippage_pct/100)
                    qty=int(lots*lot_size)
                    gross=(exit_px-open_trade["entry"])*qty
                    net=gross-charges_roundtrip
                    trades.append({**open_trade,"exit_time":bar.timestamp,"exit_premium":exit_px,
                                   "quantity":qty,"gross_pnl":gross,"charges":charges_roundtrip,
                                   "net_pnl":net,"exit_reason":reason})
                    daily_net[day]=daily_net.get(day,0)+net
                    open_trade=None
            continue
        if daily_net.get(day,0)<=-daily_loss_cap: continue
        if daily_count.get(day,0)>=max_trades_day: continue
        # Entry signals use completed underlying candle; option premium from latest timestamped chain snapshot.
        side=None
        if bar.close>bar.vwap and bar.ema9>bar.ema21 and bar.rsi>55: side="CE"
        elif bar.close<bar.vwap and bar.ema9<bar.ema21 and bar.rsi<45: side="PE"
        if not side: continue
        q=oc[(oc.timestamp<=bar.timestamp)&(oc.timestamp>=bar.timestamp-pd.Timedelta(minutes=15))]
        if q.empty: continue
        expiry=q.expiry.astype(str).iloc[-1]
        q=q[(q.expiry.astype(str)==expiry)&(q.option_type==side)]
        if q.empty: continue
        # ATM = nearest listed strike to underlying close
        q=q.assign(distance=(q.strike-float(bar.close)).abs()).sort_values(["distance","timestamp"], ascending=[True,False])
        chosen=q.iloc[-1]
        entry=float(chosen.ltp)*(1+slippage_pct/100)
        open_trade={"entry_time":bar.timestamp,"side":side,"symbol":str(chosen.trading_symbol),
                    "expiry":str(chosen.expiry),"strike":float(chosen.strike),
                    "underlying":float(bar.close),"entry":entry}
        daily_count[day]=daily_count.get(day,0)+1
    return pd.DataFrame(trades), x

if candles is not None:
    st.subheader("2. Market view & signal")
    ind=add_indicators(candles)
    if not ind.empty:
        last=ind.iloc[-1]
        a,b,c,d=st.columns(4)
        a.metric("NIFTY close",f"{last.close:,.2f}")
        b.metric("EMA 9 / 21",f"{last.ema9:,.2f} / {last.ema21:,.2f}")
        c.metric("VWAP",f"{last.vwap:,.2f}" if pd.notna(last.vwap) else "—")
        d.metric("RSI 14",f"{last.rsi:.1f}" if pd.notna(last.rsi) else "—")
        if pd.notna(last.rsi) and last.close>last.vwap and last.ema9>last.ema21 and last.rsi>55:
            st.success("Latest candle setup: CE")
        elif pd.notna(last.rsi) and last.close<last.vwap and last.ema9<last.ema21 and last.rsi<45:
            st.warning("Latest candle setup: PE")
        else: st.info("Latest candle setup: NO TRADE")
        st.line_chart(ind.set_index("timestamp")[["close","ema9","ema21","vwap"]].tail(200))
    if chain is not None:
        st.subheader("3. Paper backtest")
        if st.button("Run backtest on uploaded data",type="primary"):
            trades, enriched=run_backtest(candles,chain)
            if trades.empty:
                st.warning("No completed trades found. Check timestamp alignment, option snapshots and strategy conditions.")
            else:
                st.session_state["trades_v2"]=trades
                st.success(f"Backtest complete: {len(trades)} completed trades.")
    else:
        st.caption("Upload option-chain snapshots to enable contract selection and backtest.")
else:
    st.info("Waiting for NIFTY candle CSV. The app will not create placeholder market prices.")

trades=st.session_state.get("trades_v2",pd.DataFrame())
st.subheader("4. Performance report")
if not trades.empty:
    net=float(trades.net_pnl.sum())
    equity=starting_capital+trades.net_pnl.cumsum()
    peak=equity.cummax()
    dd=float((equity-peak).min())
    wins=int((trades.net_pnl>0).sum())
    m1,m2,m3,m4=st.columns(4)
    m1.metric("Net P&L",f"₹{net:,.2f}")
    m2.metric("Win rate",f"{wins/len(trades)*100:.1f}%")
    m3.metric("Trades",str(len(trades)))
    m4.metric("Max trade-sequence drawdown",f"₹{dd:,.2f}")
    st.line_chart(pd.DataFrame({"Equity":equity.values},index=trades.exit_time))
    st.dataframe(trades,use_container_width=True)
    st.download_button("Download trade log CSV",trades.to_csv(index=False).encode("utf-8"),"nifty_paper_trades.csv","text/csv")
else:
    st.caption("No completed trade report yet.")

st.divider()
st.subheader("5. Safety status")
st.write(f"- Paper capital: ₹{starting_capital:,.0f}")
st.write(f"- Daily loss cutoff: ₹{daily_loss_cap:,.0f}")
st.write(f"- Maximum trades/day: {max_trades_day}")
st.write(f"- Contract quantity: {int(lots*lot_size)} (verify lot size)")
st.write("- CE/PE only; ATM strike selection; one simulated position at a time.")
st.write("- Premium SL/target are simulated from uploaded snapshots; gaps and missing snapshots can affect exits.")
st.error("No live trading, no broker order API, and no guaranteed returns. This is a prototype for controlled testing, not a validated strategy. Verify charges, contract lot size, expiry, market-data rights and exchange/broker rules before interpreting results.")
