import asyncio
import json
import websockets
import requests
import time
import threading
from datetime import datetime, timezone, timedelta
from dataclasses import dataclass
from typing import Optional, Dict, List, Deque
from collections import deque
import talib
import numpy as np
from colorama import Fore, Style, init
import logging

# 初始化colorama
init(autoreset=True)

# 配置日志（静默模式）
logging.basicConfig(level=logging.ERROR)

# ================== 核心配置参数 ==================
CONFIG = {
    # API配置
    'base_url': 'https://api.binance.com',
    'ws_url': 'wss://stream.binance.com:443/ws/btcusdt@kline_5m',
    'trade_url': 'wss://stream.binance.com:443/ws/btcusdt@trade',
    'symbol': 'BTCUSDT',
    'interval': '5m',
    
    # 技术指标参数
    'rsi_period': 14,
    'stoch_period': 14,
    'k_smooth': 2,
    'd_smooth': 3,
    'cross_threshold': 1.5,
    'adx_period': 14,
    'adx_trend_threshold': 25,
    'adx_choppy_threshold': 18,
    
    # 预测时机
    'prediction_before_close_seconds': 60,
    'historical_klines': 150,
    
    # 订单流参数
    'net_buy_ratio_high': 0.12,
    'net_buy_ratio_medium': 0.04,
    'net_buy_ratio_low': -0.12,
    'close_position_up': 0.65,
    'close_position_down': 0.35,
    'avg_buy_price_ratio_up': 1.0015,
    'avg_buy_price_ratio_down': 0.9985,
    'sell_ratio_up': 0.48,
    'sell_ratio_down': 0.52,
    'volume_shrink_threshold': 0.75,
    'amplitude_high_threshold': 0.012,
    
    # 因子权重
    'factor_weights': {
        'net_buy_high': 0.30,
        'net_buy_medium': 0.18,
        'net_buy_low': -0.30,
        'close_pos_up': 0.20,
        'close_pos_down': -0.20,
        'avg_buy_up': 0.25,
        'avg_buy_down': -0.25,
        'sell_ratio_up': 0.18,
        'sell_ratio_down': -0.18,
        'volume_shrink': -0.15,
        'amplitude_trend': 0.22,
    },
    
    # 融合算法参数
    'min_active_factors': 2,
    'consensus_ratio': 0.58,
    'backup_strength_threshold': 0.35,
    'adx_trend_boost': 1.2,
    'adx_choppy_dampen': 0.8,
    
    # 连接稳定性
    'reconnect_delay': 3,
    'max_reconnect_attempts': 10,
    'websocket_timeout': 30,
    'api_timeout': 8,
    
    # 显示控制
    'console_width': 85,
}

# ================== 全局状态管理 ==================
class GlobalState:
    def __init__(self):
        self.lock = threading.RLock()
        self.connection_status = {'kline_ws': False, 'trade_ws': False}
        self.current_price = 0
        self.seconds_to_close = 0
        self.is_running = True

global_state = GlobalState()

# ================== 数据结构 ==================
@dataclass
class TechnicalIndicators:
    stoch_rsi_k: float
    stoch_rsi_d: float
    stoch_golden_cross: bool
    stoch_death_cross: bool
    adx: float
    market_condition: str
    signal_quality: str

@dataclass
class Kline5:
    open_time: datetime
    close_time: datetime
    open_price: float
    high_price: float
    low_price: float
    close_price: float
    indicators: Optional[TechnicalIndicators] = None
    
    @property
    def direction(self) -> str:
        return "UP" if self.close_price > self.open_price else "DOWN"
    
    @property
    def change_pct(self) -> float:
        if self.open_price == 0:
            return 0.0
        return ((self.close_price - self.open_price) / self.open_price) * 100

@dataclass
class PredictionRecord:
    prediction_time_ms: int
    target_close_time_ms: int
    predicted_direction: str
    prediction_price: float
    actual_direction: Optional[str] = None
    actual_open: Optional[float] = None
    actual_close: Optional[float] = None
    actual_change_pct: Optional[float] = None
    is_correct: Optional[bool] = None

# ================== 工具函数 ==================
def safe_float(value, default=0.0):
    try:
        return float(value)
    except (ValueError, TypeError):
        return default

def safe_int(value, default=0):
    try:
        return int(value)
    except (ValueError, TypeError):
        return default

def now_utc() -> datetime:
    return datetime.now(timezone.utc)

def datetime_to_timestamp(dt: datetime) -> int:
    return int(dt.timestamp() * 1000)

def timestamp_to_utc_str(timestamp_ms: int, fmt: str = '%H:%M:%S') -> str:
    try:
        return datetime.fromtimestamp(timestamp_ms / 1000, timezone.utc).strftime(fmt)
    except (ValueError, OSError):
        return "Invalid Time"

def get_next_5min_boundary(current_time_ms: int) -> int:
    try:
        dt = datetime.fromtimestamp(current_time_ms / 1000, timezone.utc)
        minute = dt.minute
        next_5min = ((minute // 5) + 1) * 5
        if next_5min >= 60:
            next_dt = dt.replace(hour=dt.hour + 1, minute=0, second=0, microsecond=0)
        else:
            next_dt = dt.replace(minute=next_5min, second=0, microsecond=0)
        return datetime_to_timestamp(next_dt)
    except Exception:
        return current_time_ms + 5 * 60 * 1000

# ================== 增强技术指标计算器 ==================
class EnhancedTechnicalCalculator:
    def __init__(self):
        self.close_prices = deque(maxlen=CONFIG['historical_klines'])
        self.high_prices = deque(maxlen=CONFIG['historical_klines'])
        self.low_prices = deque(maxlen=CONFIG['historical_klines'])
        self.volumes = deque(maxlen=CONFIG['historical_klines'])
        self.last_update_time = 0
        self.lock = threading.RLock()
        
    def fetch_historical_klines(self) -> bool:
        max_retries = 3
        for attempt in range(max_retries):
            try:
                url = f"{CONFIG['base_url']}/api/v3/klines"
                params = {
                    'symbol': CONFIG['symbol'],
                    'interval': CONFIG['interval'],
                    'limit': CONFIG['historical_klines']
                }
                response = requests.get(url, params=params, timeout=CONFIG['api_timeout'])
                response.raise_for_status()
                data = response.json()
                if not data:
                    continue
                with self.lock:
                    for item in data:
                        try:
                            self.close_prices.append(safe_float(item[4]))
                            self.high_prices.append(safe_float(item[2]))
                            self.low_prices.append(safe_float(item[3]))
                            self.volumes.append(safe_float(item[5]))
                        except (IndexError, TypeError):
                            continue
                return len(self.close_prices) > 50
            except Exception as e:
                if attempt == max_retries - 1:
                    print(Fore.RED + f"❌ 获取历史数据失败: {e}")
                time.sleep(1)
        return False
    
    def calculate_technical_indicators(self, use_live_price=None) -> Optional[TechnicalIndicators]:
        with self.lock:
            if len(self.close_prices) < max(CONFIG['rsi_period'], CONFIG['adx_period']) + 20:
                return None
            try:
                close_array = np.array(list(self.close_prices), dtype=np.float64)
                high_array = np.array(list(self.high_prices), dtype=np.float64)
                low_array = np.array(list(self.low_prices), dtype=np.float64)
                if np.any(np.isnan(close_array)) or np.any(np.isinf(close_array)):
                    return None
                if use_live_price is not None:
                    close_array[-1] = use_live_price
                rsi = talib.RSI(close_array, timeperiod=CONFIG['rsi_period'])
                if len(rsi) < CONFIG['stoch_period'] or np.isnan(rsi[-1]):
                    return None
                stoch_k, stoch_d = talib.STOCH(
                    rsi, rsi, rsi,
                    fastk_period=CONFIG['stoch_period'],
                    slowk_period=CONFIG['k_smooth'],
                    slowd_period=CONFIG['d_smooth']
                )
                if np.isnan(stoch_k[-1]) or np.isnan(stoch_d[-1]):
                    return None
                adx = talib.ADX(high_array, low_array, close_array, timeperiod=CONFIG['adx_period'])
                if np.isnan(adx[-1]):
                    return None
                current_k = stoch_k[-1]
                current_d = stoch_d[-1]
                prev_k = stoch_k[-2] if len(stoch_k) > 1 else current_k
                prev_d = stoch_d[-2] if len(stoch_d) > 1 else current_d
                golden_cross = (prev_k <= prev_d + CONFIG['cross_threshold'] and 
                              current_k > current_d + CONFIG['cross_threshold'])
                death_cross = (prev_k >= prev_d - CONFIG['cross_threshold'] and 
                             current_k < current_d - CONFIG['cross_threshold'])
                current_adx = adx[-1]
                if current_adx >= CONFIG['adx_trend_threshold']:
                    market_condition = "TRENDING"
                elif current_adx <= CONFIG['adx_choppy_threshold']:
                    market_condition = "CHOPPY"
                else:
                    market_condition = "NEUTRAL"
                if golden_cross or death_cross:
                    if current_adx >= CONFIG['adx_trend_threshold']:
                        signal_quality = "HIGH"
                    elif current_adx >= CONFIG['adx_choppy_threshold']:
                        signal_quality = "MEDIUM"
                    else:
                        signal_quality = "LOW"
                else:
                    signal_quality = "NEUTRAL"
                return TechnicalIndicators(
                    stoch_rsi_k=current_k,
                    stoch_rsi_d=current_d,
                    stoch_golden_cross=golden_cross,
                    stoch_death_cross=death_cross,
                    adx=current_adx,
                    market_condition=market_condition,
                    signal_quality=signal_quality
                )
            except Exception as e:
                return None
    
    def update_with_new_kline(self, high: float, low: float, close: float, volume: float):
        with self.lock:
            self.close_prices.append(close)
            self.high_prices.append(high)
            self.low_prices.append(low)
            self.volumes.append(volume)
            self.last_update_time = time.time() * 1000

# ================== 增强订单流分析器 ==================
class EnhancedOrderFlowAnalyzer:
    def __init__(self):
        self.current_kline_start = 0
        self.current_kline_close = 0
        self.buy_volume = 0.0
        self.sell_volume = 0.0
        self.buy_amount = 0.0
        self.sell_amount = 0.0
        self.close_prices = deque(maxlen=30)
        self.volumes = deque(maxlen=30)
        self.lock = threading.RLock()
        
    def reset_for_new_kline(self, start_time_ms: int, close_time_ms: int):
        with self.lock:
            self.current_kline_start = start_time_ms
            self.current_kline_close = close_time_ms
            self.buy_volume = 0.0
            self.sell_volume = 0.0
            self.buy_amount = 0.0
            self.sell_amount = 0.0
    
    def process_trade(self, trade_data: dict):
        try:
            with self.lock:
                trade_time = safe_int(trade_data.get('T', 0))
                if not (self.current_kline_start <= trade_time <= self.current_kline_close):
                    return
                qty = safe_float(trade_data.get('q', 0))
                price = safe_float(trade_data.get('p', 0))
                if qty <= 0 or price <= 0:
                    return
                amount = qty * price
                if trade_data.get('m', False):  # 主动卖出
                    self.sell_volume += qty
                    self.sell_amount += amount
                else:  # 主动买入
                    self.buy_volume += qty
                    self.buy_amount += amount
        except Exception:
            pass
    
    def calculate_order_flow_factors(self, current_price: float, high: float, low: float) -> dict:
        with self.lock:
            total_volume = self.buy_volume + self.sell_volume
            total_amount = self.buy_amount + self.sell_amount
            if total_volume <= 0:
                return self._get_neutral_factors()
            factors = {}
            factors['net_buy_ratio'] = (self.buy_volume - self.sell_volume) / total_volume
            if high > low:
                factors['close_position'] = (current_price - low) / (high - low)
            else:
                factors['close_position'] = 0.5
            if self.buy_amount > 0 and self.buy_volume > 0:
                avg_buy_price = self.buy_amount / self.buy_volume
                factors['avg_buy_vs_close'] = avg_buy_price / current_price
            else:
                factors['avg_buy_vs_close'] = 1.0
            factors['sell_ratio'] = self.sell_volume / total_volume
            if len(self.volumes) >= 10:
                recent_avg_volume = np.mean(list(self.volumes)[-10:])
                if recent_avg_volume > 0:
                    factors['volume_shrink'] = total_volume / recent_avg_volume
                else:
                    factors['volume_shrink'] = 1.0
            else:
                factors['volume_shrink'] = 1.0
            if low > 0:
                amplitude = (high - low) / low
                factors['amplitude_high'] = amplitude > CONFIG['amplitude_high_threshold']
            else:
                factors['amplitude_high'] = False
            return factors
    
    def _get_neutral_factors(self) -> dict:
        return {
            'net_buy_ratio': 0.0,
            'close_position': 0.5,
            'avg_buy_vs_close': 1.0,
            'sell_ratio': 0.5,
            'volume_shrink': 1.0,
            'amplitude_high': False
        }
    
    def update_history(self, close_price: float, volume: float):
        with self.lock:
            self.close_prices.append(close_price)
            self.volumes.append(volume)

# ================== 增强预测策略 ==================
class EnhancedPredictionStrategy:
    def __init__(self):
        self.predictions = {}
        self.completed_predictions = deque(maxlen=50)
        self.wins = 0
        self.total = 0
        self.lock = threading.RLock()
    
    def make_prediction(self, target_close_time_ms: int, direction: str, prediction_price: float) -> bool:
        with self.lock:
            if target_close_time_ms in self.predictions:
                return False
            prediction = PredictionRecord(
                prediction_time_ms=int(time.time() * 1000),
                target_close_time_ms=target_close_time_ms,
                predicted_direction=direction,
                prediction_price=prediction_price
            )
            self.predictions[target_close_time_ms] = prediction
            return True
    
    def verify_prediction(self, close_time_ms: int, actual_kline: Kline5) -> bool:
        with self.lock:
            if close_time_ms not in self.predictions:
                return False
            prediction = self.predictions[close_time_ms]
            prediction.actual_direction = actual_kline.direction
            prediction.actual_open = actual_kline.open_price
            prediction.actual_close = actual_kline.close_price
            prediction.actual_change_pct = actual_kline.change_pct
            prediction.is_correct = (prediction.predicted_direction == actual_kline.direction)
            if prediction.is_correct:
                self.wins += 1
            self.total += 1
            self.completed_predictions.append(prediction)
            del self.predictions[close_time_ms]
            return prediction.is_correct
    
    def get_performance_stats(self) -> dict:
        with self.lock:
            win_rate = (self.wins / self.total * 100) if self.total > 0 else 0.0
            recent_predictions = list(self.completed_predictions)[-10:]
            recent_correct = sum(1 for p in recent_predictions if p.is_correct)
            recent_rate = (recent_correct / len(recent_predictions) * 100) if recent_predictions else 0.0
            return {
                'total_predictions': self.total,
                'wins': self.wins,
                'win_rate': win_rate,
                'recent_win_rate': recent_rate,
                'recent_count': len(recent_predictions)
            }

# ================== 增强信号融合算法 ==================
def enhanced_signal_fusion(stoch_signal: str, order_flow_factors: dict, 
                         adx_value: float, market_condition: str) -> tuple:
    active_factors = []
    net_buy = order_flow_factors.get('net_buy_ratio', 0)
    if net_buy > CONFIG['net_buy_ratio_high']:
        active_factors.append(('net_buy_strong', 'UP', CONFIG['factor_weights']['net_buy_high']))
    elif net_buy > CONFIG['net_buy_ratio_medium']:
        active_factors.append(('net_buy_medium', 'UP', CONFIG['factor_weights']['net_buy_medium']))
    elif net_buy < CONFIG['net_buy_ratio_low']:
        active_factors.append(('net_buy_weak', 'DOWN', CONFIG['factor_weights']['net_buy_low']))
    
    close_pos = order_flow_factors.get('close_position', 0.5)
    if close_pos > CONFIG['close_position_up']:
        active_factors.append(('price_high', 'UP', CONFIG['factor_weights']['close_pos_up']))
    elif close_pos < CONFIG['close_position_down']:
        active_factors.append(('price_low', 'DOWN', CONFIG['factor_weights']['close_pos_down']))
    
    avg_buy_ratio = order_flow_factors.get('avg_buy_vs_close', 1.0)
    if avg_buy_ratio > CONFIG['avg_buy_price_ratio_up']:
        active_factors.append(('avg_buy_strong', 'UP', CONFIG['factor_weights']['avg_buy_up']))
    elif avg_buy_ratio < CONFIG['avg_buy_price_ratio_down']:
        active_factors.append(('avg_buy_weak', 'DOWN', CONFIG['factor_weights']['avg_buy_down']))
    
    sell_ratio = order_flow_factors.get('sell_ratio', 0.5)
    if sell_ratio < CONFIG['sell_ratio_up']:
        active_factors.append(('sell_pressure_low', 'UP', CONFIG['factor_weights']['sell_ratio_up']))
    elif sell_ratio > CONFIG['sell_ratio_down']:
        active_factors.append(('sell_pressure_high', 'DOWN', CONFIG['factor_weights']['sell_ratio_down']))
    
    volume_ratio = order_flow_factors.get('volume_shrink', 1.0)
    if volume_ratio < CONFIG['volume_shrink_threshold']:
        active_factors.append(('volume_shrinking', 'DOWN', CONFIG['factor_weights']['volume_shrink']))
    
    if order_flow_factors.get('amplitude_high', False):
        trend_dir = 'UP' if close_pos > 0.5 else 'DOWN'
        active_factors.append(('amplitude_trend', trend_dir, CONFIG['factor_weights']['amplitude_trend']))
    
    up_weight = sum(w for _, direction, w in active_factors if direction == 'UP')
    down_weight = sum(abs(w) for _, direction, w in active_factors if direction == 'DOWN')
    total_factors = len(active_factors)
    
    if market_condition == "TRENDING":
        up_weight *= CONFIG['adx_trend_boost']
        down_weight *= CONFIG['adx_trend_boost']
    elif market_condition == "CHOPPY":
        up_weight *= CONFIG['adx_choppy_dampen']
        down_weight *= CONFIG['adx_choppy_dampen']
    
    if stoch_signal != 'FLAT':
        if total_factors < CONFIG['min_active_factors']:
            return 'FLAT', {'factors': total_factors, 'reason': 'insufficient_factors'}
        if stoch_signal == 'UP':
            support_weight = up_weight
            oppose_weight = down_weight
        else:
            support_weight = down_weight
            oppose_weight = up_weight
        total_weight = support_weight + oppose_weight
        if total_weight == 0:
            return 'FLAT', {'factors': total_factors, 'reason': 'no_weight'}
        consensus = support_weight / total_weight
        required_consensus = CONFIG['consensus_ratio']
        if market_condition == "TRENDING":
            required_consensus *= 0.85
        elif market_condition == "CHOPPY":
            required_consensus *= 1.15
        if consensus >= required_consensus:
            return stoch_signal, {
                'factors': total_factors,
                'consensus': consensus,
                'support_weight': support_weight,
                'oppose_weight': oppose_weight
            }
        else:
            return 'FLAT', {
                'factors': total_factors, 
                'consensus': consensus,
                'reason': 'low_consensus'
            }
    else:
        if total_factors < CONFIG['min_active_factors']:
            return 'FLAT', {'factors': total_factors, 'reason': 'no_technical_signal'}
        net_direction = None
        if up_weight > 0 and down_weight == 0:
            net_direction = 'UP'
            net_weight = up_weight
        elif down_weight > 0 and up_weight == 0:
            net_direction = 'DOWN'  
            net_weight = down_weight
        else:
            return 'FLAT', {'factors': total_factors, 'reason': 'mixed_signals'}
        if net_weight >= CONFIG['backup_strength_threshold']:
            return net_direction, {
                'factors': total_factors,
                'weight': net_weight,
                'type': 'backup_signal'
            }
        else:
            return 'FLAT', {
                'factors': total_factors,
                'weight': net_weight,
                'reason': 'weak_backup_signal'
            }

# ================== 极简显示面板 ==================
class MinimalDisplay:
    def __init__(self):
        self.width = CONFIG['console_width']
        
    def show_startup_info(self):
        lines = [
            "=" * self.width,
            "🎯 BTC 5分钟K线预测系统 (深度优化版)".center(self.width),
            "📊 StochRSI + ADX + 订单流多因子融合算法".center(self.width),
            "⏰ 在K线收盘前60秒预测下一个5分钟周期".center(self.width),
            "=" * self.width,
        ]
        print(Fore.CYAN + Style.BRIGHT)
        for line in lines:
            print(line)
        print(Style.RESET_ALL)
        print(Fore.YELLOW + "🚀 系统配置:")
        print(f"   📈 技术指标: StochRSI({CONFIG['stoch_period']}) + ADX({CONFIG['adx_period']})")
        print(f"   💼 订单流: 净买入、价格位置、量能等多因子")
        print(f"   ⏰ 预测时机: K线收盘前{CONFIG['prediction_before_close_seconds']}秒")
        print(f"   🎯 融合算法: 主次结合 + 市场状态自适应")
        print(Style.RESET_ALL)
    
    def show_initialization_status(self, success: bool, data_count: int):
        if success:
            print(Fore.GREEN + f"✅ 历史数据加载完成: {data_count} 条K线")
            print(Fore.CYAN + "🔗 正在连接实时数据流...")
        else:
            print(Fore.RED + "❌ 历史数据加载失败")
    
    def show_prediction_alert(self, target_time_ms: int, direction: str, 
                            current_price: float, indicators: TechnicalIndicators,
                            fusion_info: dict, seconds_remaining: int):
        if direction == "UP":
            color = Fore.GREEN
            symbol = "🟢"
        elif direction == "DOWN":
            color = Fore.RED
            symbol = "🔴"
        else:
            color = Fore.WHITE
            symbol = "⚪"
        target_time_str = timestamp_to_utc_str(target_time_ms)
        current_time_str = timestamp_to_utc_str(int(time.time() * 1000))
        banner = f"⚡ PREDICTION ALERT ⚡".center(self.width)
        print(Fore.YELLOW + Style.BRIGHT + "=" * self.width)
        print(banner)
        print("=" * self.width + Style.RESET_ALL)
        print(f"{color}{symbol} 预测方向: {direction} | 目标时间: {target_time_str} | 剩余: {seconds_remaining}s")
        print(f"💰 当前价格: {current_price:,.2f} USDT")
        print(f"📊 StochRSI: K={indicators.stoch_rsi_k:.1f} D={indicators.stoch_rsi_d:.1f}")
        print(f"📈 ADX: {indicators.adx:.1f} ({indicators.market_condition}) | 质量: {indicators.signal_quality}")
        factors_count = fusion_info.get('factors', 0)
        if 'consensus' in fusion_info:
            consensus = fusion_info['consensus'] * 100
            print(f"🎯 因子数量: {factors_count} | 一致性: {consensus:.1f}%")
        else:
            print(f"🎯 因子数量: {factors_count} | 类型: {fusion_info.get('type', 'unknown')}")
        print(Fore.YELLOW + "=" * self.width + Style.RESET_ALL)
    
    def show_verification_result(self, prediction: PredictionRecord, stats: dict):
        if prediction.is_correct:
            result_color = Fore.GREEN
            result_symbol = "✅"
        else:
            result_color = Fore.RED
            result_symbol = "❌"
        if prediction.actual_direction == "UP":
            direction_color = Fore.GREEN
        else:
            direction_color = Fore.RED
        change_pct = prediction.actual_change_pct or 0
        change_str = f"{change_pct:+.3f}%"
        print(f"\n{result_color}{result_symbol} 预测结果: {prediction.predicted_direction} → 实际: {direction_color}{prediction.actual_direction}")
        print(f"📊 K线: {prediction.actual_open:.2f} → {prediction.actual_close:.2f} ({change_str})")
        win_rate = stats['win_rate']
        total = stats['total_predictions']
        wins = stats['wins']
        if win_rate >= 60:
            stats_color = Fore.GREEN
        elif win_rate >= 50:
            stats_color = Fore.YELLOW
        else:
            stats_color = Fore.RED
        print(f"{stats_color}🎯 总体表现: {wins}/{total} 胜率: {win_rate:.1f}%")
        if stats['recent_count'] > 0:
            recent_rate = stats['recent_win_rate']
            print(f"📈 近期表现: {recent_rate:.1f}% (最近{stats['recent_count']}次)")
        print(Fore.CYAN + "-" * self.width + Style.RESET_ALL)
    
    def show_connection_status(self):
        kline_status = "✅" if global_state.connection_status['kline_ws'] else "❌"
        trade_status = "✅" if global_state.connection_status['trade_ws'] else "❌"
        print(f"🔗 WebSocket连接: K线{kline_status} 订单流{trade_status}")

# ================== 增强WebSocket处理器（带指数退避重连和心跳）==================
async def enhanced_kline_handler(calculator: EnhancedTechnicalCalculator,
                               strategy: EnhancedPredictionStrategy,
                               order_flow: EnhancedOrderFlowAnalyzer,
                               display: MinimalDisplay):
    retry = 0
    last_kline_close_time = None
    
    while global_state.is_running:
        try:
            async with websockets.connect(
                CONFIG['ws_url'],
                ping_interval=20,      # 每20秒发送ping
                ping_timeout=30        # 30秒无pong则断开
            ) as websocket:
                with global_state.lock:
                    global_state.connection_status['kline_ws'] = True
                retry = 0  # 重置重试计数
                print(Fore.GREEN + "✅ K线WebSocket已连接")
                
                async for message in websocket:
                    if not global_state.is_running:
                        break
                    
                    try:
                        data = json.loads(message)
                        kline_data = data.get('k', {})
                        if not kline_data:
                            continue
                        
                        close_time_ms = safe_int(kline_data.get('T', 0))
                        open_time_ms = safe_int(kline_data.get('t', 0))
                        if close_time_ms == 0 or open_time_ms == 0:
                            continue
                        
                        open_price = safe_float(kline_data.get('o', 0))
                        high_price = safe_float(kline_data.get('h', 0))
                        low_price = safe_float(kline_data.get('l', 0))
                        close_price = safe_float(kline_data.get('c', 0))
                        volume = safe_float(kline_data.get('v', 0))
                        is_closed = kline_data.get('x', False)
                        
                        if close_price <= 0:
                            continue
                        
                        with global_state.lock:
                            global_state.current_price = close_price
                            global_state.seconds_to_close = max(0, int((close_time_ms - time.time() * 1000) / 1000))
                        
                        if last_kline_close_time != close_time_ms:
                            order_flow.reset_for_new_kline(open_time_ms, close_time_ms)
                            last_kline_close_time = close_time_ms
                        
                        # 预测逻辑（在K线结束前60秒）
                        current_time_ms = time.time() * 1000
                        time_to_close = close_time_ms - current_time_ms
                        prediction_window = CONFIG['prediction_before_close_seconds'] * 1000
                        
                        if (prediction_window - 5000 <= time_to_close <= prediction_window + 5000):
                            next_close_time = get_next_5min_boundary(close_time_ms)
                            if next_close_time not in strategy.predictions:
                                indicators = calculator.calculate_technical_indicators(close_price)
                                if indicators:
                                    if indicators.stoch_golden_cross:
                                        stoch_signal = 'UP'
                                    elif indicators.stoch_death_cross:
                                        stoch_signal = 'DOWN'
                                    else:
                                        stoch_signal = 'FLAT'
                                    order_flow_factors = order_flow.calculate_order_flow_factors(
                                        close_price, high_price, low_price
                                    )
                                    final_direction, fusion_info = enhanced_signal_fusion(
                                        stoch_signal, order_flow_factors, 
                                        indicators.adx, indicators.market_condition
                                    )
                                    if final_direction in ['UP', 'DOWN']:
                                        success = strategy.make_prediction(
                                            next_close_time, final_direction, close_price
                                        )
                                        if success:
                                            seconds_remaining = int(time_to_close / 1000)
                                            display.show_prediction_alert(
                                                next_close_time, final_direction, close_price,
                                                indicators, fusion_info, seconds_remaining
                                            )
                        
                        # K线收盘处理
                        if is_closed:
                            confirmed_ohlc = await asyncio.get_event_loop().run_in_executor(
                                None, calculator.confirm_kline_ohlc, CONFIG['symbol'], close_time_ms
                            )
                            if confirmed_ohlc:
                                open_price = confirmed_ohlc['open']
                                high_price = confirmed_ohlc['high']
                                low_price = confirmed_ohlc['low']
                                close_price = confirmed_ohlc['close']
                                volume = confirmed_ohlc['volume']
                            
                            close_time_dt = datetime.fromtimestamp(close_time_ms / 1000, timezone.utc)
                            open_time_dt = datetime.fromtimestamp(open_time_ms / 1000, timezone.utc)
                            kline = Kline5(
                                open_time=open_time_dt,
                                close_time=close_time_dt,
                                open_price=open_price,
                                high_price=high_price,
                                low_price=low_price,
                                close_price=close_price
                            )
                            calculator.update_with_new_kline(high_price, low_price, close_price, volume)
                            order_flow.update_history(close_price, volume)
                            was_predicted = strategy.verify_prediction(close_time_ms, kline)
                            if was_predicted:
                                for p in reversed(strategy.completed_predictions):
                                    if p.target_close_time_ms == close_time_ms:
                                        prediction = p
                                        break
                                else:
                                    prediction = None
                                if prediction:
                                    stats = strategy.get_performance_stats()
                                    display.show_verification_result(prediction, stats)
                    except (json.JSONDecodeError, KeyError, TypeError, ValueError):
                        continue
                    except Exception as e:
                        print(Fore.RED + f"⚠️ K线处理异常: {e}")
                        continue
        except Exception as e:
            retry += 1
            wait = min(2 ** retry, 60)  # 指数退避
            with global_state.lock:
                global_state.connection_status['kline_ws'] = False
            print(Fore.RED + f"❌ K线WebSocket断开: {e}，{wait}秒后重连...")
            await asyncio.sleep(wait)

def confirm_kline_ohlc(self, symbol: str, close_time_ms: int) -> Optional[Dict]:
    try:
        start_time = close_time_ms - 5 * 60 * 1000 + 1
        end_time = close_time_ms
        url = f"{CONFIG['base_url']}/api/v3/klines"
        params = {
            'symbol': symbol,
            'interval': CONFIG['interval'],
            'startTime': start_time,
            'endTime': end_time,
            'limit': 1
        }
        response = requests.get(url, params=params, timeout=CONFIG['api_timeout'])
        response.raise_for_status()
        data = response.json()
        if data:
            kline = data[0]
            return {
                'open': safe_float(kline[1]),
                'high': safe_float(kline[2]),
                'low': safe_float(kline[3]),
                'close': safe_float(kline[4]),
                'volume': safe_float(kline[5])
            }
    except Exception:
        pass
    return None

EnhancedTechnicalCalculator.confirm_kline_ohlc = confirm_kline_ohlc

async def enhanced_trade_handler(order_flow: EnhancedOrderFlowAnalyzer):
    retry = 0
    while global_state.is_running:
        try:
            async with websockets.connect(
                CONFIG['trade_url'],
                ping_interval=20,
                ping_timeout=30
            ) as websocket:
                with global_state.lock:
                    global_state.connection_status['trade_ws'] = True
                retry = 0
                print(Fore.GREEN + "✅ 交易流WebSocket已连接")
                async for message in websocket:
                    if not global_state.is_running:
                        break
                    try:
                        data = json.loads(message)
                        order_flow.process_trade(data)
                    except (json.JSONDecodeError, KeyError, TypeError):
                        continue
                    except Exception as e:
                        print(Fore.RED + f"⚠️ 交易处理异常: {e}")
                        continue
        except Exception as e:
            retry += 1
            wait = min(2 ** retry, 60)
            with global_state.lock:
                global_state.connection_status['trade_ws'] = False
            print(Fore.RED + f"❌ 交易流WebSocket断开: {e}，{wait}秒后重连...")
            await asyncio.sleep(wait)

# ================== 实时状态显示任务（每2秒刷新，不刷屏）==================
async def status_display(order_flow: EnhancedOrderFlowAnalyzer):
    """在固定行（第6行）动态刷新当前状态"""
    while global_state.is_running:
        with global_state.lock:
            price = global_state.current_price
            secs = global_state.seconds_to_close
        
        # 获取订单流当前统计
        if order_flow.current_kline_start != 0:
            buy = order_flow.buy_volume
            sell = order_flow.sell_volume
            net = buy - sell
            ratio = (buy / sell) if sell > 0 else (float('inf') if buy > 0 else 0)
        else:
            buy = sell = net = ratio = 0
        
        # 构建状态行（保证长度一致，避免残留字符）
        status = (f"💰 {price:>8,.2f} USDT  |  ⏳ 剩余 {secs:>3}s  |  "
                  f"📈 买入:{buy:>6.3f}  📉 卖出:{sell:>6.3f}  "
                  f"Δ净:{net:>+7.3f}  B/S:{ratio:>6.2f}")
        # 使用ANSI转义码在第6行刷新（假设前5行已被启动信息和表头占用）
        print('\033[s' + '\033[6;1H' + '\033[K' + status + '\033[u', end='', flush=True)
        
        await asyncio.sleep(2)

# ================== 主程序 ==================
async def enhanced_main():
    calculator = EnhancedTechnicalCalculator()
    strategy = EnhancedPredictionStrategy()
    order_flow = EnhancedOrderFlowAnalyzer()
    display = MinimalDisplay()
    
    display.show_startup_info()
    
    print(Fore.YELLOW + "📊 正在加载历史数据...")
    success = calculator.fetch_historical_klines()
    display.show_initialization_status(success, len(calculator.close_prices))
    
    if not success:
        print(Fore.RED + "❌ 无法获取历史数据，程序退出")
        return
    
    # 启动三个并发任务
    tasks = [
        asyncio.create_task(enhanced_kline_handler(calculator, strategy, order_flow, display)),
        asyncio.create_task(enhanced_trade_handler(order_flow)),
        asyncio.create_task(status_display(order_flow))
    ]
    
    try:
        # 等待所有任务（任一任务异常不会导致其他任务退出，除非全局停止）
        await asyncio.gather(*tasks)
        # 保持程序永久运行（除非手动停止）
        await asyncio.Future()
    except KeyboardInterrupt:
        print(Fore.YELLOW + "\n🛑 程序停止中...")
        global_state.is_running = False
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        print(Fore.GREEN + "👋 程序已安全退出")
    except Exception as e:
        print(Fore.RED + f"❌ 程序异常: {e}")
        global_state.is_running = False

def run_enhanced_system():
    try:
        import talib
        print(Fore.GREEN + "✅ 依赖检查通过")
    except ImportError:
        print(Fore.RED + "❌ 缺少TA-Lib依赖，请运行: pip install TA-Lib")
        return
    
    try:
        asyncio.run(enhanced_main())
    except KeyboardInterrupt:
        print(Fore.YELLOW + "\n👋 感谢使用！")
    except Exception as e:
        print(Fore.RED + f"💥 启动失败: {e}")

if __name__ == "__main__":
    run_enhanced_system()