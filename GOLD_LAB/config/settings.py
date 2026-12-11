"""
Configuration management for GOLD LAB.
Loads settings from YAML files with environment variable overrides.
"""

from __future__ import annotations
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Optional

import yaml


@dataclass
class DataConfig:
    bid_file: str = "data/raw/xauusd_m5_bid.csv"
    ask_file: str = "data/raw/xauusd_m5_ask.csv"
    timezone: str = "UTC"


@dataclass
class SimulationConfig:
    initial_balance: float = 5000.0
    currency: str = "USD"
    symbol: str = "XAUUSD"
    contract_size: float = 100.0
    tick_size: float = 0.01
    tick_value: float = 1.0
    commission_per_lot: float = 7.0
    volume_scale_factor: float = 100.0


@dataclass
class ReplayConfig:
    default_speed: str = "max"


@dataclass
class RiskConfig:
    risk_per_trade_pct: float = 0.5
    daily_loss_limit_pct: float = 2.0
    max_positions: int = 3
    max_open_risk_pct: float = 5.0
    max_consecutive_losses: int = 5
    max_drawdown_pct: float = 10.0
    max_lot_size: float = 10.0
    min_lot_size: float = 0.01
    lot_step: float = 0.01
    trading_sessions: list = field(default_factory=lambda: ["London", "NewYork", "Overlap"])
    news_filter_enabled: bool = False
    news_impact_threshold: str = "high"


@dataclass
class Settings:
    data: DataConfig = field(default_factory=DataConfig)
    simulation: SimulationConfig = field(default_factory=SimulationConfig)
    replay: ReplayConfig = field(default_factory=ReplayConfig)
    risk: RiskConfig = field(default_factory=RiskConfig)


def load_settings(config_path: Optional[str] = None) -> Settings:
    """
    Load settings from YAML file.
    
    Priority: defaults < YAML file < environment variables
    """
    settings = Settings()
    
    if config_path and Path(config_path).exists():
        with open(config_path, 'r') as f:
            data = yaml.safe_load(f)
        
        if data:
            # Data config
            if "data" in data:
                d = data["data"]
                settings.data = DataConfig(
                    bid_file=d.get("bid_file", settings.data.bid_file),
                    ask_file=d.get("ask_file", settings.data.ask_file),
                    timezone=d.get("timezone", settings.data.timezone),
                )
            
            # Simulation config
            if "simulation" in data:
                s = data["simulation"]
                settings.simulation = SimulationConfig(
                    initial_balance=s.get("initial_balance", settings.simulation.initial_balance),
                    currency=s.get("currency", settings.simulation.currency),
                    symbol=s.get("symbol", settings.simulation.symbol),
                    contract_size=s.get("contract_size", settings.simulation.contract_size),
                    tick_size=s.get("tick_size", settings.simulation.tick_size),
                    tick_value=s.get("tick_value", settings.simulation.tick_value),
                    commission_per_lot=s.get("commission_per_lot", settings.simulation.commission_per_lot),
                    volume_scale_factor=s.get("volume_scale_factor", settings.simulation.volume_scale_factor),
                )
            
            # Replay config
            if "replay" in data:
                r = data["replay"]
                settings.replay = ReplayConfig(
                    default_speed=r.get("default_speed", settings.replay.default_speed),
                )
            
            # Risk config
            if "risk" in data:
                r = data["risk"]
                settings.risk = RiskConfig(
                    risk_per_trade_pct=r.get("risk_per_trade_pct", settings.risk.risk_per_trade_pct),
                    daily_loss_limit_pct=r.get("daily_loss_limit_pct", settings.risk.daily_loss_limit_pct),
                    max_positions=r.get("max_positions", settings.risk.max_positions),
                    max_open_risk_pct=r.get("max_open_risk_pct", settings.risk.max_open_risk_pct),
                    max_consecutive_losses=r.get("max_consecutive_losses", settings.risk.max_consecutive_losses),
                    max_drawdown_pct=r.get("max_drawdown_pct", settings.risk.max_drawdown_pct),
                    max_lot_size=r.get("max_lot_size", settings.risk.max_lot_size),
                    min_lot_size=r.get("min_lot_size", settings.risk.min_lot_size),
                    lot_step=r.get("lot_step", settings.risk.lot_step),
                    trading_sessions=r.get("trading_sessions", settings.risk.trading_sessions),
                    news_filter_enabled=r.get("news_filter_enabled", settings.risk.news_filter_enabled),
                    news_impact_threshold=r.get("news_impact_threshold", settings.risk.news_impact_threshold),
                )
    
    # Environment variable overrides
    env_mappings = {
        "GOLD_LAB_INITIAL_BALANCE": ("simulation", "initial_balance", float),
        "GOLD_LAB_SYMBOL": ("simulation", "symbol", str),
        "GOLD_LAB_RISK_PCT": ("risk", "risk_per_trade_pct", float),
        "GOLD_LAB_MAX_DD": ("risk", "max_drawdown_pct", float),
    }
    
    for env_var, (section, attr, cast) in env_mappings.items():
        value = os.environ.get(env_var)
        if value is not None:
            section_obj = getattr(settings, section)
            setattr(section_obj, attr, cast(value))
    
    return settings


def save_settings(settings: Settings, config_path: str) -> None:
    """Save settings to YAML file."""
    Path(config_path).parent.mkdir(parents=True, exist_ok=True)
    
    data = {
        "data": {
            "bid_file": settings.data.bid_file,
            "ask_file": settings.data.ask_file,
            "timezone": settings.data.timezone,
        },
        "simulation": {
            "initial_balance": settings.simulation.initial_balance,
            "currency": settings.simulation.currency,
            "symbol": settings.simulation.symbol,
            "contract_size": settings.simulation.contract_size,
            "tick_size": settings.simulation.tick_size,
            "tick_value": settings.simulation.tick_value,
            "commission_per_lot": settings.simulation.commission_per_lot,
            "volume_scale_factor": settings.simulation.volume_scale_factor,
        },
        "replay": {
            "default_speed": settings.replay.default_speed,
        },
        "risk": {
            "risk_per_trade_pct": settings.risk.risk_per_trade_pct,
            "daily_loss_limit_pct": settings.risk.daily_loss_limit_pct,
            "max_positions": settings.risk.max_positions,
            "max_open_risk_pct": settings.risk.max_open_risk_pct,
            "max_consecutive_losses": settings.risk.max_consecutive_losses,
            "max_drawdown_pct": settings.risk.max_drawdown_pct,
            "max_lot_size": settings.risk.max_lot_size,
            "min_lot_size": settings.risk.min_lot_size,
            "lot_step": settings.risk.lot_step,
            "trading_sessions": settings.risk.trading_sessions,
            "news_filter_enabled": settings.risk.news_filter_enabled,
            "news_impact_threshold": settings.risk.news_impact_threshold,
        },
    }
    
    with open(config_path, 'w') as f:
        yaml.dump(data, f, default_flow_style=False, sort_keys=False)