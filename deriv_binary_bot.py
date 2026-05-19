#!/usr/bin/env python3
"""
Deriv Binary Options Trading Bot - Backtesting & Live Trading
Multi-Indicator System for Binary Options (90% account balance trading)
Indicators: RSI, MACD, Bollinger Bands, Stochastic, EMA
"""

import os
import json
import asyncio
import websockets
from datetime import datetime, timedelta
from typing import Dict, Optional, List, Tuple
from dotenv import load_dotenv
import logging
import numpy as np
import pandas as pd
from collections import deque

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Load environment variables
load_dotenv()

class TechnicalIndicators:
    """Calculate technical indicators for trading signals"""
    
    @staticmethod
    def calculate_sma(prices: List[float], period: int) -> float:
        """Simple Moving Average"""
        if len(prices) < period:
            return prices[-1] if prices else 0
        return sum(prices[-period:]) / period
    
    @staticmethod
    def calculate_ema(prices: List[float], period: int) -> float:
        """Exponential Moving Average"""
        if len(prices) < period:
            return prices[-1] if prices else 0
        
        ema = prices[0]
        multiplier = 2 / (period + 1)
        
        for price in prices[1:]:
            ema = (price * multiplier) + (ema * (1 - multiplier))
        
        return ema
    
    @staticmethod
    def calculate_rsi(prices: List[float], period: int = 14) -> float:
        """Relative Strength Index"""
        if len(prices) < period + 1:
            return 50
        
        deltas = [prices[i] - prices[i-1] for i in range(1, len(prices))]
        gains = [d if d > 0 else 0 for d in deltas[-period:]]
        losses = [-d if d < 0 else 0 for d in deltas[-period:]]
        
        avg_gain = sum(gains) / period
        avg_loss = sum(losses) / period
        
        if avg_loss == 0:
            return 100 if avg_gain > 0 else 50
        
        rs = avg_gain / avg_loss
        rsi = 100 - (100 / (1 + rs))
        return rsi
    
    @staticmethod
    def calculate_macd(prices: List[float]) -> Tuple[float, float, float]:
        """MACD (Moving Average Convergence Divergence)"""
        if len(prices) < 26:
            return 0, 0, 0
        
        ema12 = TechnicalIndicators.calculate_ema(prices, 12)
        ema26 = TechnicalIndicators.calculate_ema(prices, 26)
        macd_line = ema12 - ema26
        
        # Signal line (9-period EMA of MACD)
        macd_values = []
        for i in range(26, len(prices)):
            e12 = TechnicalIndicators.calculate_ema(prices[:i+1], 12)
            e26 = TechnicalIndicators.calculate_ema(prices[:i+1], 26)
            macd_values.append(e12 - e26)
        
        if len(macd_values) < 9:
            signal_line = macd_line
        else:
            signal_line = TechnicalIndicators.calculate_ema(macd_values, 9)
        
        histogram = macd_line - signal_line
        return macd_line, signal_line, histogram
    
    @staticmethod
    def calculate_bollinger_bands(prices: List[float], period: int = 20, std_dev: float = 2) -> Tuple[float, float, float]:
        """Bollinger Bands"""
        if len(prices) < period:
            return prices[-1], prices[-1], prices[-1]
        
        recent_prices = prices[-period:]
        sma = sum(recent_prices) / period
        
        variance = sum((p - sma) ** 2 for p in recent_prices) / period
        std = np.sqrt(variance)
        
        upper_band = sma + (std_dev * std)
        lower_band = sma - (std_dev * std)
        
        return upper_band, sma, lower_band
    
    @staticmethod
    def calculate_stochastic(prices: List[float], period: int = 14) -> Tuple[float, float]:
        """Stochastic Oscillator"""
        if len(prices) < period:
            return 50, 50
        
        recent_prices = prices[-period:]
        highest = max(recent_prices)
        lowest = min(recent_prices)
        
        if highest == lowest:
            k_percent = 50
        else:
            k_percent = 100 * (prices[-1] - lowest) / (highest - lowest)
        
        return k_percent, 50  # D-line simplified for speed

class BacktestEngine:
    """Backtesting engine for strategy validation"""
    
    def __init__(self, initial_balance: float = 1000):
        self.initial_balance = initial_balance
        self.balance = initial_balance
        self.trades = []
        self.equity_curve = [initial_balance]
        self.winning_trades = 0
        self.losing_trades = 0
    
    def execute_trade(self, symbol: str, signal: str, stake: float, entry_price: float, exit_price: float, win: bool):
        """Record a trade during backtesting"""
        profit = stake if win else -stake
        self.balance += profit
        
        trade = {
            'symbol': symbol,
            'signal': signal,
            'stake': stake,
            'entry_price': entry_price,
            'exit_price': exit_price,
            'profit': profit,
            'win': win,
            'timestamp': datetime.now()
        }
        
        self.trades.append(trade)
        self.equity_curve.append(self.balance)
        
        if win:
            self.winning_trades += 1
        else:
            self.losing_trades += 1
    
    def get_stats(self) -> Dict:
        """Calculate backtest statistics"""
        total_trades = len(self.trades)
        total_profit = self.balance - self.initial_balance
        win_rate = (self.winning_trades / total_trades * 100) if total_trades > 0 else 0
        
        return {
            'initial_balance': self.initial_balance,
            'final_balance': self.balance,
            'total_profit': total_profit,
            'total_trades': total_trades,
            'winning_trades': self.winning_trades,
            'losing_trades': self.losing_trades,
            'win_rate': win_rate,
            'roi': (total_profit / self.initial_balance * 100) if self.initial_balance > 0 else 0
        }

class DerivBinaryTradingBot:
    """Multi-indicator binary trading bot for Deriv"""
    
    def __init__(self, backtest_mode: bool = False):
        """Initialize the trading bot"""
        self.api_token = os.getenv('DERIV_API_TOKEN', '')
        self.app_id = os.getenv('DERIV_APP_ID', '1')
        self.ws_url = os.getenv('DERIV_WS_URL', 'wss://ws.derivws.com/websockets/v3')
        
        # Trading configuration
        self.trade_percent = float(os.getenv('TRADE_PERCENT', 90))
        self.min_stake = float(os.getenv('MIN_STAKE', 1.0))
        self.max_stake = float(os.getenv('MAX_STAKE', 1000.0))
        
        # Indicator settings
        self.rsi_period = int(os.getenv('RSI_PERIOD', 14))
        self.rsi_overbought = float(os.getenv('RSI_OVERBOUGHT', 70))
        self.rsi_oversold = float(os.getenv('RSI_OVERSOLD', 30))
        
        self.macd_fast = int(os.getenv('MACD_FAST', 12))
        self.macd_slow = int(os.getenv('MACD_SLOW', 26))
        self.macd_signal = int(os.getenv('MACD_SIGNAL', 9))
        
        self.bb_period = int(os.getenv('BB_PERIOD', 20))
        self.bb_std = float(os.getenv('BB_STD', 2))
        
        self.stoch_period = int(os.getenv('STOCH_PERIOD', 14))
        self.ema_period = int(os.getenv('EMA_PERIOD', 50))
        
        # Signal strength (how many indicators must agree)
        self.signal_strength = int(os.getenv('SIGNAL_STRENGTH', 3))
        
        # Trading assets
        self.symbols = os.getenv('TRADING_SYMBOLS', 'frxEURUSD,frxGBPUSD').split(',')
        self.duration = int(os.getenv('DURATION', 5))
        self.duration_unit = os.getenv('DURATION_UNIT', 'm')
        
        # State variables
        self.websocket = None
        self.account_balance = 0
        self.login_id = None
        self.prices = {}
        self.request_id = 0
        self.is_trading = True
        self.backtest_mode = backtest_mode
        self.backtest_engine = BacktestEngine() if backtest_mode else None
    
    async def connect(self):
        """Connect to Deriv WebSocket"""
        try:
            self.websocket = await websockets.connect(self.ws_url)
            logger.info("Connected to Deriv WebSocket")
            await self.authorize()
        except Exception as e:
            logger.error(f"Connection error: {e}")
            await asyncio.sleep(5)
            await self.connect()
    
    async def authorize(self):
        """Authorize with API token"""
        request = {
            "authorize": self.api_token,
            "req_id": self._get_request_id()
        }
        await self._send_request(request)
        
        response = await self.websocket.recv()
        data = json.loads(response)
        
        if 'authorize' in data:
            self.login_id = data['authorize'].get('loginid')
            logger.info(f"Authorized as: {self.login_id}")
            await self.get_account_balance()
            await self.subscribe_ticks()
        else:
            logger.error(f"Authorization failed: {data}")
    
    async def get_account_balance(self):
        """Get current account balance"""
        request = {
            "balance": 1,
            "subscribe": 1,
            "req_id": self._get_request_id()
        }
        await self._send_request(request)
    
    async def subscribe_ticks(self):
        """Subscribe to tick data"""
        for symbol in self.symbols:
            request = {
                "ticks": symbol,
                "subscribe": 1,
                "req_id": self._get_request_id()
            }
            await self._send_request(request)
            logger.info(f"Subscribed to {symbol}")
            await asyncio.sleep(0.5)
    
    async def _send_request(self, request: Dict):
        """Send request to WebSocket"""
        try:
            await self.websocket.send(json.dumps(request))
        except Exception as e:
            logger.error(f"Send request error: {e}")
    
    def _get_request_id(self) -> int:
        """Get next request ID"""
        self.request_id += 1
        return self.request_id
    
    def analyze_signal(self, symbol: str) -> Tuple[Optional[str], int]:
        """
        Analyze multiple indicators and generate signal
        Returns: (signal, strength)
        """
        if symbol not in self.prices or len(self.prices[symbol]) < 30:
            return None, 0
        
        prices = self.prices[symbol]
        buy_signals = 0
        sell_signals = 0
        
        # RSI Indicator
        rsi = TechnicalIndicators.calculate_rsi(prices, self.rsi_period)
        if rsi < self.rsi_oversold:
            buy_signals += 1
        elif rsi > self.rsi_overbought:
            sell_signals += 1
        
        # MACD Indicator
        macd, signal, histogram = TechnicalIndicators.calculate_macd(prices)
        if histogram > 0 and macd > signal:
            buy_signals += 1
        elif histogram < 0 and macd < signal:
            sell_signals += 1
        
        # Bollinger Bands
        upper, middle, lower = TechnicalIndicators.calculate_bollinger_bands(prices, self.bb_period, self.bb_std)
        if prices[-1] < lower:
            buy_signals += 1
        elif prices[-1] > upper:
            sell_signals += 1
        
        # Stochastic
        k_percent, d_percent = TechnicalIndicators.calculate_stochastic(prices, self.stoch_period)
        if k_percent < 20:
            buy_signals += 1
        elif k_percent > 80:
            sell_signals += 1
        
        # EMA Crossover
        ema = TechnicalIndicators.calculate_ema(prices, self.ema_period)
        sma = TechnicalIndicators.calculate_sma(prices, 20)
        if prices[-1] > ema and ema > sma:
            buy_signals += 1
        elif prices[-1] < ema and ema < sma:
            sell_signals += 1
        
        # Determine final signal
        if buy_signals >= self.signal_strength:
            return 'BUY', buy_signals
        elif sell_signals >= self.signal_strength:
            return 'SELL', sell_signals
        
        return None, 0
    
    def calculate_stake(self) -> float:
        """Calculate stake (90% of balance)"""
        stake = (self.account_balance * self.trade_percent) / 100
        stake = max(self.min_stake, min(stake, self.max_stake))
        return round(stake, 2)
    
    async def place_trade(self, symbol: str, signal: str, strength: int):
        """Place binary options trade"""
        if not self.is_trading:
            return
        
        stake = self.calculate_stake()
        contract_type = 'CALL' if signal == 'BUY' else 'PUT'
        
        request = {
            "buy": 1,
            "contract_type": contract_type,
            "currency": "USD",
            "symbol": symbol,
            "amount": stake,
            "duration": self.duration,
            "duration_unit": self.duration_unit,
            "req_id": self._get_request_id()
        }
        
        await self._send_request(request)
        logger.info(f"Trade: {signal} {symbol} | Stake: ${stake} | Signal Strength: {strength}/5")
    
    async def handle_message(self, message: str):
        """Handle WebSocket messages"""
        try:
            data = json.loads(message)
            
            if 'balance' in data:
                self.account_balance = data['balance'].get('balance', self.account_balance)
                logger.info(f"Balance: ${self.account_balance}")
            
            elif 'tick' in data:
                tick = data['tick']
                symbol = tick.get('symbol')
                quote = tick.get('quote')
                
                if symbol and quote:
                    if symbol not in self.prices:
                        self.prices[symbol] = []
                    
                    self.prices[symbol].append(quote)
                    
                    if len(self.prices[symbol]) > 200:
                        self.prices[symbol].pop(0)
                    
                    if len(self.prices[symbol]) >= 30:
                        signal, strength = self.analyze_signal(symbol)
                        if signal:
                            await self.place_trade(symbol, signal, strength)
            
            elif 'buy' in data:
                logger.info(f"Trade executed: {data['buy']}")
            
            elif 'error' in data:
                logger.error(f"API Error: {data['error']}")
        
        except json.JSONDecodeError:
            logger.error(f"Parse error: {message}")
    
    async def run(self):
        """Main bot loop"""
        await self.connect()
        
        try:
            while self.is_trading:
                message = await self.websocket.recv()
                await self.handle_message(message)
        
        except websockets.exceptions.ConnectionClosed:
            logger.warning("Connection closed, reconnecting...")
            await asyncio.sleep(5)
            await self.run()
        
        except Exception as e:
            logger.error(f"Bot error: {e}")
            await asyncio.sleep(5)
            await self.run()
    
    async def stop(self):
        """Stop the bot"""
        self.is_trading = False
        if self.websocket:
            await self.websocket.close()
        logger.info("Bot stopped")

async def main():
    """Main entry point"""
    bot = DerivBinaryTradingBot(backtest_mode=False)
    
    try:
        logger.info("Starting Deriv Binary Trading Bot")
        logger.info(f"Trade: {bot.trade_percent}% of account")
        logger.info(f"Indicators: RSI, MACD, Bollinger Bands, Stochastic, EMA")
        logger.info(f"Signal Strength Required: {bot.signal_strength}/5")
        
        await bot.run()
    
    except KeyboardInterrupt:
        logger.info("Bot stopped by user")
        await bot.stop()

if __name__ == '__main__':
    asyncio.run(main())
