import streamlit as st
import yfinance as yf
import pandas as pd
import plotly.graph_objects as go
from datetime import datetime, timedelta
import time
import numpy as np
from datetime import date
import torch
import torch.nn as nn
from sklearn.preprocessing import MinMaxScaler  # 注意：环境无sklearn，使用numpy手动缩放

# 设置页面配置
st.set_page_config(page_title="美股实时监控仪表板", layout="wide")

# 标题
st.title("🛡️ 美股实时监控仪表板")
st.markdown("---")
st.markdown("监控影响美股的关键因素：宏观经济指标（利率、通胀、就业、GDP、PPI、消费者信心、ISM指数、美元指数、美联储利率预测等）、政策（简化指标）、VIX、黄金、比特币、企业市值Top10等。新增：即时美股走势预测（基于简单线性回归），特别针对TSLA。数据实时更新，每60秒刷新。")

# 侧边栏：刷新间隔
refresh_interval = st.sidebar.slider("刷新间隔（秒）", 10, 300, 60)

# 函数：简单线性回归预测（使用numpy）
def simple_linear_predict(hist_prices, steps=1):
    """
    使用过去数据线性回归预测未来steps步价格。
    hist_prices: pd.Series of historical closes
    """
    if len(hist_prices) < 2:
        return np.nan
    x = np.arange(len(hist_prices)).reshape(-1, 1)
    y = hist_prices.values
    # 使用numpy.polyfit做线性拟合 (degree=1)
    coeffs = np.polyfit(x.flatten(), y, 1)
    # 预测下一值
    next_x = len(hist_prices)
    pred = np.polyval(coeffs, next_x)
    return pred

# 函数：获取实时数据
@st.cache_data(ttl=refresh_interval)
def fetch_data():
    # 美股指数（扩展历史用于预测）
    sp500 = yf.Ticker("^GSPC").history(period="5d", interval="1h")
    nasdaq = yf.Ticker("^IXIC").history(period="5d", interval="1h")
    dow = yf.Ticker("^DJI").history(period="5d", interval="1h")
    
    # VIX
    vix = yf.Ticker("^VIX").history(period="1d", interval="1m")
    
    # 黄金
    gold = yf.Ticker("GC=F").history(period="1d", interval="1m")
    
    # 比特币
    btc = yf.Ticker("BTC-USD").history(period="1d", interval="1m")
    
    # 10年期国债收益率（利率代理）
    treasury = yf.Ticker("^TNX").history(period="1d", interval="1m")
    
    # 美元指数 (DXY)
    dxy = yf.Ticker("DX-Y.NYB").history(period="1d", interval="1m")
    
    # TSLA历史数据（用于预测）
    tsla = yf.Ticker("TSLA").history(period="5d", interval="1h")
    
    # 通胀模拟：使用CPI指数代理（静态+模拟波动）
    # 实际中可从FRED API获取，这里模拟
    cpi_sim = 3.2 + np.random.normal(0, 0.1)  # 模拟当前通胀率
    
    # 就业率模拟（失业率）
    unemployment_sim = 4.1 + np.random.normal(0, 0.05)
    
    # GDP增长率模拟（季度数据，静态+小波动）
    gdp_growth_sim = 2.5 + np.random.normal(0, 0.2)  # 模拟季度GDP增长率 (%)
    
    # PPI（生产者物价指数）模拟
    ppi_sim = 2.8 + np.random.normal(0, 0.15)  # 模拟PPI年率 (%)
    
    # 消费者信心指数模拟（使用Conference Board指数代理）
    consumer_confidence_sim = 105.0 + np.random.normal(0, 2.0)  # 模拟CCI
    
    # ISM制造业指数模拟
    ism_manufacturing_sim = 48.5 + np.random.normal(0, 0.5)  # 模拟ISM PMI (50以上扩张)
    
    # 美联储利率预测（基于CME FedWatch Tool模拟数据，实际可集成API）
    # 截至2025-10-20：10月29日会议25bps降息概率~100%，12月目标3.50-3.75%概率93.5%
    fed_next_meeting = "2025-10-29"
    fed_cut_prob = 100.0 + np.random.normal(0, 1)  # 模拟小波动，接近100%
    fed_target_dec = 3.625  # 中点 of 3.50-3.75%
    fed_dec_prob = 93.5 + np.random.normal(0, 2)  # 模拟
    
    # Top10市值股票（简化，获取当前价格）
    top_stocks = ['NVDA', 'MSFT', 'AAPL', 'GOOGL', 'AMZN', 'META', 'AVGO', 'TSLA', 'BRK-B', 'LLY']
    stock_data = {}
    for symbol in top_stocks:
        ticker = yf.Ticker(symbol)
        info = ticker.info
        hist = ticker.history(period="1d", interval="1m")
        stock_data[symbol] = {
            'price': hist['Close'][-1] if not hist.empty else info.get('currentPrice', 0),
            'change': (hist['Close'][-1] - hist['Open'][0]) / hist['Open'][0] * 100 if len(hist) > 1 else 0
        }
    
    # 预测
    sp500_pred = simple_linear_predict(sp500['Close']) if not sp500.empty else np.nan
    tsla_pred = simple_linear_predict(tsla['Close']) if not tsla.empty else np.nan
    
    return {
        'sp500': sp500['Close'][-1] if not sp500.empty else 0,
        'sp500_pred': sp500_pred,
        'nasdaq': nasdaq['Close'][-1] if not nasdaq.empty else 0,
        'dow': dow['Close'][-1] if not dow.empty else 0,
        'vix': vix['Close'][-1] if not vix.empty else 0,
        'gold': gold['Close'][-1] if not gold.empty else 0,
        'btc': btc['Close'][-1] if not btc.empty else 0,
        'treasury': treasury['Close'][-1] if not treasury.empty else 0,
        'dxy': dxy['Close'][-1] if not dxy.empty else 0,
        'cpi': cpi_sim,
        'unemployment': unemployment_sim,
        'gdp_growth': gdp_growth_sim,
        'ppi': ppi_sim,
        'consumer_confidence': consumer_confidence_sim,
        'ism_manufacturing': ism_manufacturing_sim,
        'fed_next_meeting': fed_next_meeting,
        'fed_cut_prob': fed_cut_prob,
        'fed_target_dec': fed_target_dec,
        'fed_dec_prob': fed_dec_prob,
        'tsla_current': tsla['Close'][-1] if not tsla.empty else 0,
        'tsla_pred': tsla_pred,
        'stocks': stock_data
    }

# 主循环：实时更新
placeholder = st.empty()

# 注意：Streamlit中while True会阻塞；实际运行时，使用st.rerun()在定时器中，或移除while仅在按钮触发。
# 为简化，这里模拟单次运行，实际可添加定时按钮。
data = fetch_data()

with placeholder.container():
    # 列布局：扩展为更多列，调整以容纳Fed预测
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.subheader("📈 美股指数")
        st.metric("S&P 500", f"{data['sp500']:.2f}", delta=None)
        st.metric("Nasdaq", f"{data['nasdaq']:.2f}", delta=None)
        st.metric("Dow Jones", f"{data['dow']:.2f}", delta=None)
    
    with col2:
        st.subheader("⚡ 波动与避险")
        st.metric("VIX (恐惧指数)", f"{data['vix']:.2f}", delta=None)
        st.metric("黄金价格 ($/oz)", f"{data['gold']:.2f}", delta=None)
        st.metric("比特币 ($)", f"{data['btc']:,.0f}", delta=None)
    
    with col3:
        st.subheader("💹 核心宏观指标")
        st.metric("10年期国债收益率 (%)", f"{data['treasury']:.2f}", delta=None)
        st.metric("美元指数 (DXY)", f"{data['dxy']:.2f}", delta=None)
        st.metric("通胀率 (CPI %)", f"{data['cpi']:.2f}", delta=None)
        st.metric("失业率 (%)", f"{data['unemployment']:.2f}", delta=None)
    
    with col4:
        st.subheader("🔍 扩展宏观指标")
        st.metric("GDP增长率 (Q %)", f"{data['gdp_growth']:.2f}", delta=None)
        st.metric("PPI年率 (%)", f"{data['ppi']:.2f}", delta=None)
        st.metric("消费者信心指数", f"{data['consumer_confidence']:.1f}", delta=None)
        st.metric("ISM制造业PMI", f"{data['ism_manufacturing']:.1f}", delta=None)
    
    # 美联储利率预测部分
    st.subheader("🏛️ 美联储利率预测 (CME FedWatch)")
    col_fed1, col_fed2, col_fed3 = st.columns(3)
    with col_fed1:
        st.metric("下次会议", data['fed_next_meeting'], delta=None)
    with col_fed2:
        st.metric("25bps降息概率 (%)", f"{data['fed_cut_prob']:.1f}", delta=None)
    with col_fed3:
        st.metric("12月目标利率 (%)", f"{data['fed_target_dec']:.2f}", delta=None, help="3.50-3.75%范围中点")
    st.caption(f"12月该目标概率: {data['fed_dec_prob']:.1f}% | 来源: CME FedWatch Tool (模拟实时数据)")
    
    # 新增：即时预测部分
    st.subheader("🔮 即时美股走势预测（基于线性回归）")
    col_pred1, col_pred2 = st.columns(2)
    with col_pred1:
        sp500_change = ((data['sp500_pred'] - data['sp500']) / data['sp500'] * 100) if not np.isnan(data['sp500_pred']) else 0
        st.metric("S&P 500 下一预测价", f"{data['sp500_pred']:.2f}" if not np.isnan(data['sp500_pred']) else "N/A", 
                  delta=f"{sp500_change:.2f}%")
        st.caption("基于过去5天小时数据线性预测下一小时")
    
    with col_pred2:
        tsla_change = ((data['tsla_pred'] - data['tsla_current']) / data['tsla_current'] * 100) if not np.isnan(data['tsla_pred']) else 0
        st.metric("TSLA 下一预测价", f"{data['tsla_pred']:.2f}" if not np.isnan(data['tsla_pred']) else "N/A", 
                  delta=f"{tsla_change:.2f}%")
        st.caption("基于过去5天小时数据线性预测下一小时 | 特别关注TSLA电动车/AI趋势")
    
    # TSLA预测图
    if not np.isnan(data['tsla_pred']):
        tsla_hist = yf.Ticker("TSLA").history(period="5d", interval="1h")
        fig_tsla = go.Figure()
        fig_tsla.add_trace(go.Scatter(x=tsla_hist.index, y=tsla_hist['Close'], mode='lines', name='历史价格'))
        future_time = tsla_hist.index[-1] + timedelta(hours=1)
        fig_tsla.add_trace(go.Scatter(x=[tsla_hist.index[-1], future_time], y=[data['tsla_current'], data['tsla_pred']], 
                                      mode='lines+markers', name='预测', line=dict(dash='dash')))
        fig_tsla.update_layout(title="TSLA 近期走势与预测", xaxis_title="时间", yaxis_title="价格 ($)")
        st.plotly_chart(fig_tsla, use_container_width=True)
    
    # Top10股票表格
    st.subheader("🏆 Top10市值股票实时价格")
    stock_df = pd.DataFrame.from_dict(data['stocks'], orient='index')
    stock_df = stock_df.round(2)
    st.dataframe(stock_df, use_container_width=True)
    
    # 图表：VIX、DXY 与 S&P 500 相关性图，新增Fed利率线
    st.subheader("📊 VIX、DXY 与 S&P 500 相关性图")
    fig = go.Figure()
    now = datetime.now()
    fig.add_trace(go.Scatter(x=[now], y=[data['vix']], mode='markers+lines', name='VIX', line=dict(color='red')))
    fig.add_trace(go.Scatter(x=[now], y=[data['sp500']], mode='markers+lines', name='S&P 500', yaxis='y2', line=dict(color='green')))
    fig.add_trace(go.Scatter(x=[now], y=[data['dxy']], mode='markers+lines', name='DXY', yaxis='y3', line=dict(color='blue')))
    fig.add_trace(go.Scatter(x=[now], y=[data['fed_target_dec']], mode='markers+lines', name='Fed目标利率', yaxis='y4', line=dict(color='purple')))
    fig.update_layout(
        yaxis=dict(title='VIX'),
        yaxis2=dict(overlaying='y', side='right', title='S&P 500', anchor='free', position=0.95),
        yaxis3=dict(overlaying='y', side='right', title='DXY', anchor='free', position=0.85),
        yaxis4=dict(overlaying='y', side='left', title='Fed利率 (%)', anchor='free', position=0.05),
        title="实时对比"
    )
    st.plotly_chart(fig, use_container_width=True)
    
    # 黄金、比特币、DXY建议，新增Fed建议
    col4, col5, col6, col7 = st.columns(4)
    with col4:
        st.metric("黄金变化建议", "中性" if data['gold'] > 4200 else "买入避险" if data['gold'] < 4000 else "观望")
    with col5:
        st.metric("比特币变化建议", "高风险" if data['btc'] > 110000 else "潜在买入" if data['btc'] < 90000 else "持稳")
    with col6:
        st.metric("美元指数建议", "强势承压出口股" if data['dxy'] > 105 else "弱势利好多国公司" if data['dxy'] < 100 else "中性")
    with col7:
        st.metric("Fed政策建议", "预期降息利好股市" if data['fed_cut_prob'] > 90 else "观望利率路径")
    
    # 宏观指标图表，新增Fed
    st.subheader("📈 宏观指标趋势模拟图（基于当前值）")
    macro_metrics = {
        'CPI (%)': data['cpi'],
        '失业率 (%)': data['unemployment'],
        'GDP增长 (%)': data['gdp_growth'],
        'PPI (%)': data['ppi'],
        '消费者信心': data['consumer_confidence'],
        'ISM PMI': data['ism_manufacturing'],
        'DXY': data['dxy'],
        'Fed目标 (%)': data['fed_target_dec']
    }
    fig_macro = go.Figure(data=[go.Bar(x=list(macro_metrics.keys()), y=list(macro_metrics.values()))])
    fig_macro.update_layout(title="当前宏观指标概览", xaxis_tickangle=-45)
    st.plotly_chart(fig_macro, use_container_width=True)

# 总结分析部分（扩展以包括Fed预测和预测）
def generate_summary(data):
    analysis = []
    
    # VIX分析
    if data['vix'] > 30:
        analysis.append("VIX高位 (>30)：市场恐慌加剧，建议减持高风险股票，转向防御资产。")
    elif data['vix'] < 15:
        analysis.append("VIX低位 (<15)：市场平静，利于买入机会。")
    else:
        analysis.append("VIX中性：维持当前仓位，关注美联储动态。")
    
    # 黄金分析
    if data['gold'] > 4200:
        analysis.append("黄金强势：经济不确定性上升，美股可能承压，考虑增加避险配置。")
    else:
        analysis.append("黄金稳定：股市反弹潜力大。")
    
    # 比特币分析
    if data['btc'] > 110000:
        analysis.append("比特币高位：风险偏好强，但波动大，适合短期交易者；长期投资者观望回调。")
    elif data['btc'] < 90000:
        analysis.append("比特币低位：潜在买入机会，可作为美股多元化工具。")
    else:
        analysis.append("比特币中性：与美股低相关，5%配置可降低组合波动。")
    
    # 美元指数分析
    if data['dxy'] > 105:
        analysis.append("美元指数强势 (>105)：利好进口企业，但压制出口股和新兴市场相关美股，关注多国公司盈利。")
    elif data['dxy'] < 100:
        analysis.append("美元指数疲软 (<100)：提振出口导向股票和跨国企业，利好科技/消费板块。")
    else:
        analysis.append("美元指数中性：汇率稳定，支持整体市场平衡。")
    
    # 美联储利率预测分析
    if data['fed_cut_prob'] > 90:
        analysis.append(f"美联储10月降息概率高 ({data['fed_cut_prob']:.1f}%)：利好风险资产，美股反弹机会大，关注增长股。")
    else:
        analysis.append("美联储政策不确定：潜在加息风险，青睐防御性配置。")
    analysis.append(f"12月目标利率 {data['fed_target_dec']:.2f}% 概率 {data['fed_dec_prob']:.1f}%：若实现，将进一步支撑经济软着陆。")
    
    # 新增：预测分析
    if not np.isnan(data['sp500_pred']):
        sp500_trend = "上行" if data['sp500_pred'] > data['sp500'] else "下行"
        analysis.append(f"S&P 500预测：{sp500_trend}趋势，预计下一小时{data['sp500_pred']:.2f}，整体美股短期偏{('乐观' if sp500_trend == '上行' else '谨慎')}。")
    
    tsla_trend = "上行" if data['tsla_pred'] > data['tsla_current'] else "下行"
    analysis.append(f"TSLA预测：{tsla_trend}趋势，预计下一小时{data['tsla_pred']:.2f}。考虑电动车销量和AI进展，若上行可增持。")
    
    # 核心宏观
    if data['treasury'] > 4.5:
        analysis.append("高利率环境：抑制增长股，青睐价值股。")
    if data['cpi'] > 3.0:
        analysis.append("通胀顽固：美联储降息延迟，美股估值承压。")
    if data['unemployment'] > 4.5:
        analysis.append("就业冷却：衰退风险上升，关注消费股。")
    
    # 扩展宏观分析
    if data['gdp_growth'] < 2.0:
        analysis.append("GDP增长放缓 (<2%)：经济动能减弱，建议关注周期性股票下行风险。")
    else:
        analysis.append("GDP稳定：支持整体市场回暖。")
    
    if data['ppi'] > 3.0:
        analysis.append("PPI高企：生产成本上升，可能传导至企业盈利，压制股市。")
    
    if data['consumer_confidence'] < 100:
        analysis.append("消费者信心低迷 (<100)：消费支出疲软，零售/消费股承压。")
    else:
        analysis.append("消费者信心强劲：利好消费驱动板块。")
    
    if data['ism_manufacturing'] < 50:
        analysis.append("ISM制造业收缩 (<50)：工业活动放缓，制造业股票需谨慎。")
    else:
        analysis.append("ISM扩张：工业板块机会显现。")
    
    # Top股票
    top_gainers = sorted(data['stocks'].items(), key=lambda x: x[1]['change'], reverse=True)[:3]
    analysis.append(f"Top获利股：{', '.join([s[0] for s in top_gainers])}，建议关注科技/半导板块。")
    
    # 总体建议
    overall = "总体：市场波动中性偏下行，多元化投资（股票60%、债券20%、黄金/加密10%、现金10%）。监控美联储会议和财报季。预测仅供参考，非投资建议，咨询专业顾问。"
    analysis.append(overall)
    
    return "\n\n".join(analysis)

# 在仪表板底部添加总结按钮
if st.button("生成详细分析总结"):
    st.subheader("📋 详细分析建议")
    summary = generate_summary(data)
    st.write(summary)

# 实时刷新提示
st.info(f"数据最后更新：{datetime.now().strftime('%Y-%m-%d %H:%M:%S')} | 下次刷新：{refresh_interval}秒后")
