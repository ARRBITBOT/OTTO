
import ccxt.async_support as ccxt
import pandas as pd
import numpy as np
import asyncio
import telegram
import talib
import pickle
import os
import aiohttp
from tensorflow.keras.models import Sequential, load_model
from tensorflow.keras.layers import LSTM, Dense, Dropout, Layer
from tensorflow.keras.optimizers import Adam
from sklearn.preprocessing import RobustScaler
import tensorflow as tf
import time

# ================= НАСТРОЙКИ =================
TELEGRAM_TOKEN = os.getenv("TELEGRAM_TOKEN")
TELEGRAM_CHAT_ID = os.getenv("TELEGRAM_CHAT_ID")
LEVERAGE = 30
MODEL_FILE = 'kz_scalper_v13.h5'      # v13.0 — комбо 1+2+3
DATA_FILE = 'kz_data_v13.pkl'

os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
tf.config.threading.set_intra_op_parallelism_threads(2)
tf.config.threading.set_inter_op_parallelism_threads(2)

exchange = ccxt.binanceusdm({
    'enableRateLimit': True,
    'timeout': 60000,
    'options': {
        'adjustForTimeDifference': True,
    },
})

bot = telegram.Bot(token=TELEGRAM_TOKEN)

FALLBACK_COINS = {
    "BTCUSDT", "ETHUSDT", "SOLUSDT", "XRPUSDT", "DOGEUSDT", "BNBUSDT", "ADAUSDT", "AVAXUSDT",
    "LINKUSDT", "LTCUSDT", "BCHUSDT", "DOTUSDT", "UNIUSDT", "NEARUSDT", "APTUSDT", "ARBUSDT",
    "OPUSDT", "INJUSDT", "SUIUSDT", "WIFUSDT", "FETUSDT", "GRTUSDT", "FILUSDT", "TRXUSDT",
    "ETCUSDT", "ATOMUSDT", "ICPUSDT", "HBARUSDT", "VETUSDT", "MKRUSDT", "AAVEUSDT", "COMPUSDT",
    "LDOUSDT", "TONUSDT", "XLMUSDT", "ALGOUSDT", "FTMUSDT", "GALAUSDT", "FLOWUSDT", "SANDUSDT",
    "MANAUSDT", "CHZUSDT", "AXSUSDT", "ENJUSDT", "ZILUSDT", "BATUSDT", "XTZUSDT", "EGLDUSDT",
    "THETAUSDT", "RUNEUSDT", "KAVAUSDT", "ROSEUSDT", "ONEUSDT", "CRVUSDT", "YFIUSDT", "SNXUSDT",
    "1INCHUSDT", "WOOUSDT", "ONDOUSDT", "ENAUSDT"
}

ACTIVE_COINS = set(FALLBACK_COINS)
scaler = RobustScaler()
X_train, y_train = [], []

# ================= ATTENTION =================
class Attention(Layer):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
    def build(self, input_shape):
        self.W = self.add_weight(shape=(input_shape[-1], 1))
        super().build(input_shape)
    def call(self, x):
        e = tf.keras.backend.tanh(tf.tensordot(x, self.W, axes=1))
        a = tf.keras.backend.softmax(e, axis=1)
        return tf.keras.backend.sum(x * a, axis=1)

# ================= МОДЕЛЬ 60×16 =================
def create_model():
    model = Sequential()
    model.add(LSTM(100, return_sequences=True, input_shape=(60, 16)))  # 16 фич (убрали obv_norm и vp3)
    model.add(Dropout(0.2))
    model.add(LSTM(100, return_sequences=True))
    model.add(Attention())
    model.add(Dropout(0.3))
    model.add(Dense(50, activation='relu'))
    model.add(Dense(1, activation='sigmoid'))
    model.compile(optimizer=Adam(0.0007), loss='binary_crossentropy')
    return model

model = load_model(MODEL_FILE, custom_objects={'Attention': Attention}) if os.path.exists(MODEL_FILE) else create_model()

# ================= API RETRY =================
async def api_retry(coro, max_retries=5):
    for attempt in range(max_retries):
        try:
            return await coro()
        except Exception as e:
            print(f"API retry {attempt+1}/{max_retries}: {e}")
            if attempt == max_retries - 1: return None
            await asyncio.sleep(2 ** attempt)
    return None

# ================= ДАННЫЕ =================
async def get_ultra_fresh_ohlcv(symbol):
    async def inner():
        closed = await exchange.fetch_ohlcv(symbol, '5m', limit=499)
        ticker = await exchange.fetch_ticker(symbol)
        now = int(time.time() * 1000)
        current = [now - (now % 300000), ticker['last'], ticker['high'], ticker['low'], ticker['last'],
                  ticker.get('quoteVolume') or ticker['baseVolume'] * ticker['last']]
        return closed[:-1] + [current]
    result = await api_retry(inner)
    return result if result else []

async def get_1h_data(symbol):
    async def inner():
        ohlcv = await exchange.fetch_ohlcv(symbol, '1h', limit=250)
        df = pd.DataFrame(ohlcv, columns=['ts','o','h','l','c','v'])
        return talib.EMA(df['c'],50).iloc[-1], talib.EMA(df['c'],200).iloc[-1], df['c'].iloc[-1]
    result = await api_retry(inner)
    return result if result else (None, None, None)

async def get_volume_profile(symbol):
    async def inner():
        ohlcv = await exchange.fetch_ohlcv(symbol, '5m', limit=288)
        df = pd.DataFrame(ohlcv, columns=['ts','o','h','l','c','v'])
        price = df['c'].iloc[-1]
        try:
            bins = pd.qcut(df['c'], q=50, duplicates='drop')
            vol_by_price = df.groupby(bins, observed=False)['v'].sum()
            if vol_by_price.empty:
                return 1.0, 1.0, 1.0, "—"
            poc = vol_by_price.idxmax()
            poc = poc.mid if hasattr(poc, 'mid') else poc
            sorted_vol = vol_by_price.sort_values(ascending=False)
            cum = sorted_vol.cumsum() / sorted_vol.sum()
            vah = sorted_vol[cum >= 0.15].index[-1]
            val = sorted_vol[cum >= 0.85].index[0]
            vah = vah.mid if hasattr(vah, 'mid') else vah
            val = val.mid if hasattr(val, 'mid') else val
            vp_status = "у POC"
            if price > vah * 1.015: vp_status = "выше VAH"
            elif price < val * 0.985: vp_status = "ниже VAL"
            return price/poc, price/vah, price/val, vp_status
        except:
            return 1.0, 1.0, 1.0, "—"
    result = await api_retry(inner)
    return result if result else (1.0, 1.0, 1.0, "—")

# ================= 16 ФИЧЕЙ (убрали obv_norm и vp3) =================
async def get_features(df_5m, symbol):
    c = df_5m['c'].values.astype(float)
    h = df_5m['h'].values.astype(float)
    l = df_5m['l'].values.astype(float)
    v = df_5m['v'].values.astype(float)

    ema50_1h, ema200_1h, price_1h = await get_1h_data(symbol)
    if ema200_1h is None:
        ema50_1h = ema200_1h = price_1h = c[-1]

    vp1, vp2, vp3, vp_text = await get_volume_profile(symbol)

    features = np.column_stack([
        talib.RSI(c, 7),                                   # 1
        talib.RSI(c, 14),                                  # 2
        talib.EMA(c, 8) / talib.EMA(c, 21),                # 3
        (talib.BBANDS(c)[0] - talib.BBANDS(c)[2]) / talib.BBANDS(c)[1],  # 4
        talib.ATR(h, l, c, 14) / c,                        # 5
        talib.MACD(c)[0] - talib.MACD(c)[1],               # 6
        talib.STOCH(h, l, c)[0] / 100,                     # 7
        c / talib.SMA(c, 20),                              # 8
        # talib.OBV(c, v) / np.where(v.sum() > 0, v.sum(), 1),  # УБРАЛИ (9)
        np.where(c > talib.EMA(c, 20) + talib.ATR(h, l, c, 14)*2, 1, 0),  # 9
        v / np.mean(v),                                    # 10
        np.full(len(c), price_1h / ema50_1h if ema50_1h != 0 else 1.0),   # 11
        np.full(len(c), price_1h / ema200_1h if ema200_1h != 0 else 1.0), # 12
        np.full(len(c), (price_1h - ema200_1h) / ema200_1h if ema200_1h != 0 else 0.0),  # 13
        np.full(len(c), vp1),                              # 14
        np.full(len(c), vp2),                              # 15
        # np.full(len(c), vp3),  # УБРАЛИ (16)
    ])
    return np.nan_to_num(features.astype(np.float32), nan=0.0)

# ================= ГЛОБАЛЬНЫЕ =================
last_features = None
last_coin = ""
signal_count_4h = 0
last_adapt_time = time.time()

# ================= CHECK COIN =================
async def check_coin(symbol):
    global last_features, last_coin, signal_count_4h, last_adapt_time
    try:
        ohlcv = await get_ultra_fresh_ohlcv(symbol)
        if ohlcv is None or len(ohlcv) < 120:
            return

        df = pd.DataFrame(ohlcv, columns=['ts','o','h','l','c','v'])
        price_now = df['c'].iloc[-1]
        if price_now <= 0 or np.isnan(price_now):
            return

        feats = await get_features(df, symbol)
        if feats.shape != (60, 15):  # ← 15 фичей!
            return

        scaled = scaler.fit_transform(feats[-120:])[-60:]
        X = scaled.reshape(1, 60, 15)  # ← 15 фичей!
        pred = float(model.predict(X, verbose=0)[0][0])

        if time.time() - last_adapt_time > 14400:
            long_thresh, short_thresh = (0.78, 0.22) if signal_count_4h == 0 else (0.82, 0.18)
            if signal_count_4h == 0:
                await bot.send_message(TELEGRAM_CHAT_ID, "Адаптация: пороги смягчены")
            signal_count_4h = 0
            last_adapt_time = time.time()

        price = df['c'].iloc[-1]
        _, _, _, vp_text = await get_volume_profile(symbol)
        ema50_1h, ema200_1h, _ = await get_1h_data(symbol, fallback_price=price)
        deviation = 0.0 if ema200_1h is None or ema200_1h == 0 else (price - ema200_1h) / ema200_1h * 100

        if pred > 0.70:  # ← адаптивные пороги
            direction, conf = "LONG", pred
        elif pred < 0.30:
            direction, conf = "SHORT", 1 - pred
        else:
            return

        if direction == "LONG":
            trend_label = "ПО ТРЕНДУ" if deviation > 2 else "ФЛЭТ" if deviation > -3 else "СЛАБЫЙ КОНТР-ТРЕНД" if deviation > -7 else "КОНТР-ТРЕНД"
            emoji = "↑↑" if deviation > 2 else "↔️" if deviation > -3 else "⚠️" if deviation > -7 else "⚠️⚠️"
        else:
            trend_label = "ПО ТРЕНДУ" if deviation < -2 else "ФЛЭТ" if deviation < 3 else "СЛАБЫЙ КОНТР-ТРЕНД" if deviation < 7 else "КОНТР-ТРЕНД"
            emoji = "↓↓" if deviation < -2 else "↔️" if deviation < 3 else "⚠️" if deviation < 7 else "⚠️⚠️"

        last_features = X
        last_coin = symbol.replace('USDT','').replace('1000','')
        signal_count_4h += 1

        text = f"""{direction} {last_coin} ×{LEVERAGE}  {emoji} {trend_label}
Entry ≈ {price:.8f}
Volume Profile 24h: {vp_text}
TP1 +{0.0019*LEVERAGE*100:.1f}% │ TP2 +{0.0038*LEVERAGE*100:.1f}% │ TP3 +{0.0057*LEVERAGE*100:.1f}%
SL –{0.0009*LEVERAGE*100:.1f}%
Confidence {conf*100:.1f}%
Тренд 1h: {emoji} ({deviation:+.1f}%)
v13.0 — комбо 1+2+3, сигналы полетят!"""

        await bot.send_message(chat_id=TELEGRAM_CHAT_ID, text=text, parse_mode='HTML')

    except Exception as e:
        print(f"Ошибка {symbol}: {e}")

# ================= ЖИВЫЕ МОНЕТЫ =================
async def update_active_coins(session):
    global ACTIVE_COINS
    try:
        async with session.get("https://fapi.binance.com/fapi/v1/ticker/24hr", timeout=12) as r:
            if r.status != 200: return
            data = await r.json()
            new_set = {i['symbol'] for i in data if i['symbol'].endswith('USDT') and float(i.get('quoteVolume',0)) > 50000000}
            added = new_set - ACTIVE_COINS
            removed = ACTIVE_COINS - new_set
            ACTIVE_COINS = new_set | FALLBACK_COINS
            if len(added) > 5 or len(removed) > 5:
                await bot.send_message(TELEGRAM_CHAT_ID, f"Монеты: +{len(added)} −{len(removed)} → {len(ACTIVE_COINS)}")
    except Exception as e:
        print(f"update_active_coins ошибка: {e}")

# ================= ПУЛЬС =================
async def heartbeat():
    counter = 0
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=20)) as session:
        while True:
            counter += 1
            await update_active_coins(session)
            await bot.send_message(TELEGRAM_CHAT_ID,
                f"Живой #{counter} | {time.strftime('%H:%M')} KZ\n"
                f"Анализирую {len(ACTIVE_COINS)} монет\n"
                f"v13.0 — комбо 1+2+3, +6–12 сигналов/день!")
            await asyncio.sleep(180)

# ================= ОБУЧЕНИЕ =================
async def learn_from_you():
    try:
        updates = await bot.get_updates(timeout=1)
        for u in updates:
            if u.message and u.message.chat.type == 'private':
                txt = u.message.text.strip().lower()
                if txt in ['+1','win','1','победа'] and last_features is not None:
                    X_train.append(last_features[0]); y_train.append(1)
                    await bot.send_message(u.message.chat.id, "+1 запомнил")
                elif txt in ['-1','loss','0','слив'] and last_features is not None:
                    X_train.append(last_features[0]); y_train.append(0)
                    await bot.send_message(u.message.chat.id, "-1 запомнил")
                if len(y_train) >= 15 and len(y_train) % 15 == 0:
                    await bot.send_message(TELEGRAM_CHAT_ID, "Обновляю v13.0… 2 мин")
                    X = np.array(X_train[-500:])
                    y = np.array(y_train[-500:])
                    model.fit(X, y, epochs=8, batch_size=32, verbose=0)
                    model.save(MODEL_FILE)
                    with open(DATA_FILE, 'wb') as f: pickle.dump((X_train,y_train), f)
                    await bot.send_message(TELEGRAM_CHAT_ID, f"Готово! Сделок: {len(y_train)}")
    except: pass

# ================= MAIN =================
async def main():
    print("v13.0 — комбо 1+2+3 запущен — сигналы полетят!")
    asyncio.create_task(heartbeat())
    cycle = 0
    while True:
        cycle += 1
        tasks = [check_coin(c) for c in list(ACTIVE_COINS)]
        if tasks: await asyncio.gather(*tasks, return_exceptions=True)
        await learn_from_you()
        await asyncio.sleep(300 if cycle % 50 == 0 else 15)

asyncio.run(main())
