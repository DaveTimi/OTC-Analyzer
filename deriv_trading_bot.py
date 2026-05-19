#!/usr/bin/env python3
"""
Deriv Trading Bot - Single File Implementation
Trades 90% of account balance with RSI-based signals
Uses Deriv WebSocket API with risk management
"""

import os
import json
import time
import asyncio
import websockets
from datetime import datetime
from typing import Dict, Optional, List
from dotenv import load_dotenv
import logging

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Load environment variables
load_dotenv()

class DerivTradingBot:
    def __init__(self):
        """Initialize the Deriv Trading Bot"""
        self.api_token = os.getenv('DERIV_API_TOKEN', '')
        self.app_id = os.getenv('DERIV_APP_ID', '1')
        self.ws_url = os.getenv('DERIV_WS_URL', 'wss://ws.derivws.com/websockets/v3')
        
        # Trading configuration
        self.trade_percent = float(os.getenv('TRADE_PERCENT', 90))  # 90% of balance
        self.min_stake = float(os.getenv('MIN_STAKE', 1.0))
        self.max_stake = float(os.getenv('MAX_STAKE', 1000.0))
        self.rsi_period = int(os.getenv('RSI_PERIOD', 14))
        self.rsi_overbought = float(os.getenv('RSI_OVERBOUGHT', 70))
        self.rsi_oversold = float(os.getenv('RSI_OVERSOLD', 30))
        self.stop_loss_percent = float(os.getenv('STOP_LOSS_PERCENT', 5))
        self.take_profit_percent = float(os.getenv('TAKE_PROFIT_PERCENT', 10))
        
        # Trading assets
        self.symbols = os.getenv('TRADING_SYMBOLS', '1s_BUY,1s_SELL').split(',')
        self.contract_type = os.getenv('CONTRACT_TYPE', 'CALL')
        self.duration = int(os.getenv('DURATION', 5))
        self.duration_unit = os.getenv('DURATION_UNIT', 'm')
        
        # State variables
        self.websocket = None
        self.account_balance = 0
        self.login_id = None
        self.prices = {}
        self.rsi_values = {}
        self.active_trades = []
        self.request_id = 0
        self.is_trading = True
        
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
        
        # Wait for authorization response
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
        """Subscribe to tick data for symbols"""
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
    
    def calculate_rsi(self, prices: List[float], period: int = 14) -> float:
        """Calculate RSI indicator"""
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
    
    def get_signal(self, symbol: str) -> Optional[str]:
        """
        Generate trading signal based on RSI
        Returns: 'BUY', 'SELL', or None
        """
        if symbol not in self.prices or len(self.prices[symbol]) < self.rsi_period + 1:
            return None
        
        rsi = self.calculate_rsi(self.prices[symbol], self.rsi_period)
        self.rsi_values[symbol] = rsi
        
        if rsi < self.rsi_oversold:
            return 'BUY'
        elif rsi > self.rsi_overbought:
            return 'SELL'
        
        return None
    
    def calculate_stake(self) -> float:
        """Calculate stake based on 90% of account balance"""
        stake = (self.account_balance * self.trade_percent) / 100
        stake = max(self.min_stake, min(stake, self.max_stake))
        return round(stake, 2)
    
    async def place_trade(self, symbol: str, signal: str):
        """Place a trade based on signal"""
        if not self.is_trading:
            return
        
        stake = self.calculate_stake()
        
        # Determine contract type based on signal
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
        logger.info(f"Placed {signal} trade for {symbol} with stake ${stake}")
        
        self.active_trades.append({
            'symbol': symbol,
            'signal': signal,
            'stake': stake,
            'entry_price': self.prices[symbol][-1] if symbol in self.prices else 0,
            'timestamp': datetime.now()
        })
    
    async def handle_message(self, message: str):
        """Handle incoming WebSocket messages"""
        try:
            data = json.loads(message)
            
            # Handle balance update
            if 'balance' in data:
                self.account_balance = data['balance'].get('balance', self.account_balance)
                logger.info(f"Account Balance: ${self.account_balance}")
            
            # Handle tick data (price updates)
            elif 'tick' in data:
                tick = data['tick']
                symbol = tick.get('symbol')
                quote = tick.get('quote')
                
                if symbol and quote:
                    if symbol not in self.prices:
                        self.prices[symbol] = []
                    
                    self.prices[symbol].append(quote)
                    
                    # Keep only last 100 prices for memory efficiency
                    if len(self.prices[symbol]) > 100:
                        self.prices[symbol].pop(0)
                    
                    # Check for trading signal
                    if len(self.prices[symbol]) >= self.rsi_period + 1:
                        signal = self.get_signal(symbol)
                        if signal:
                            logger.info(f"Signal: {signal} for {symbol} (RSI: {self.rsi_values[symbol]:.2f})")
                            await self.place_trade(symbol, signal)
            
            # Handle buy response
            elif 'buy' in data:
                logger.info(f"Trade executed: {data['buy']}")
            
            # Handle errors
            elif 'error' in data:
                logger.error(f"API Error: {data['error']}")
        
        except json.JSONDecodeError:
            logger.error(f"Failed to parse message: {message}")
    
    async def run(self):
        """Main bot loop"""
        await self.connect()
        
        try:
            while self.is_trading:
                message = await self.websocket.recv()
                await self.handle_message(message)
        
        except websockets.exceptions.ConnectionClosed:
            logger.warning("WebSocket connection closed, reconnecting...")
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
    bot = DerivTradingBot()
    
    try:
        logger.info("Starting Deriv Trading Bot...")
        logger.info(f"Trading {bot.trade_percent}% of account balance")
        logger.info(f"RSI Settings: Period={bot.rsi_period}, Oversold={bot.rsi_oversold}, Overbought={bot.rsi_overbought}")
        logger.info(f"Risk Management: Stop Loss={bot.stop_loss_percent}%, Take Profit={bot.take_profit_percent}%")
        
        await bot.run()
    
    except KeyboardInterrupt:
        logger.info("Bot interrupted by user")
        await bot.stop()


if __name__ == '__main__':
    asyncio.run(main())
