"""
Strategy registry for managing multiple trading strategies.
Supports registration, instantiation, and configuration loading.
"""

from __future__ import annotations
import yaml
from typing import Dict, Type, Any, Optional, List
from pathlib import Path

from strategies.base_strategy import BaseStrategy
from core.event_engine import EventEngine
from core.portfolio import Portfolio


class StrategyRegistry:
    """
    Registry for strategy classes.
    Allows registration, retrieval, and instantiation of strategies.
    """
    
    _strategies: Dict[str, Type[BaseStrategy]] = {}
    _instances: Dict[str, BaseStrategy] = {}
    _configs: Dict[str, Dict[str, Any]] = {}
    
    @classmethod
    def register_strategy(cls, name: str, strategy_class: Type[BaseStrategy]) -> None:
        """
        Register a strategy class.
        
        Args:
            name: Unique strategy name.
            strategy_class: Strategy class (must inherit from BaseStrategy).
        """
        if not issubclass(strategy_class, BaseStrategy):
            raise TypeError(f"{strategy_class} must inherit from BaseStrategy")
        
        cls._strategies[name] = strategy_class
    
    @classmethod
    def unregister_strategy(cls, name: str) -> None:
        """Unregister a strategy."""
        cls._strategies.pop(name, None)
        cls._instances.pop(name, None)
        cls._configs.pop(name, None)
    
    @classmethod
    def get_strategy_class(cls, name: str) -> Optional[Type[BaseStrategy]]:
        """Get a registered strategy class by name."""
        return cls._strategies.get(name)
    
    @classmethod
    def list_strategies(cls) -> List[str]:
        """List all registered strategy names."""
        return list(cls._strategies.keys())
    
    @classmethod
    def get_strategy(
        cls,
        name: str,
        config: Dict[str, Any],
        event_engine: EventEngine,
        portfolio: Portfolio,
        zone_engine: Optional[Any] = None,
    ) -> BaseStrategy:
        """
        Get or create a strategy instance.
        
        Args:
            name: Strategy name (must be registered).
            config: Strategy configuration.
            event_engine: Event engine instance.
            portfolio: Portfolio instance.
            zone_engine: Optional zone engine.
            
        Returns:
            Strategy instance.
            
        Raises:
            ValueError: If strategy not registered.
        """
        # Check if already instantiated with same config
        if name in cls._instances:
            existing = cls._instances[name]
            if existing.config == config:
                return existing
        
        strategy_class = cls.get_strategy_class(name)
        if not strategy_class:
            raise ValueError(f"Strategy '{name}' not registered. Available: {cls.list_strategies()}")
        
        # Merge with saved config if exists
        full_config = cls._configs.get(name, {}).copy()
        full_config.update(config)
        full_config["name"] = name
        
        instance = strategy_class(full_config, event_engine, portfolio, zone_engine)
        cls._instances[name] = instance
        return instance
    
    @classmethod
    def create_all_strategies(
        cls,
        configs: Dict[str, Dict[str, Any]],
        event_engine: EventEngine,
        portfolio: Portfolio,
        zone_engine: Optional[Any] = None,
    ) -> Dict[str, BaseStrategy]:
        """
        Create multiple strategies from config dict.
        
        Args:
            configs: Dict of strategy_name -> config_dict.
            event_engine: Event engine instance.
            portfolio: Portfolio instance.
            zone_engine: Optional zone engine.
            
        Returns:
            Dict of strategy_name -> strategy_instance.
        """
        strategies = {}
        for name, config in configs.items():
            if config.get("enabled", True):
                try:
                    strategies[name] = cls.get_strategy(name, config, event_engine, portfolio, zone_engine)
                except Exception as e:
                    print(f"Failed to create strategy '{name}': {e}")
        return strategies
    
    @classmethod
    def load_config(cls, config_path: str) -> Dict[str, Dict[str, Any]]:
        """
        Load strategy configurations from YAML file.
        
        Args:
            config_path: Path to YAML config file.
            
        Returns:
            Dict of strategy configurations.
        """
        path = Path(config_path)
        if not path.exists():
            raise FileNotFoundError(f"Config file not found: {config_path}")
        
        with open(path, 'r') as f:
            data = yaml.safe_load(f) or {}
        
        strategies_config = data.get("strategies", {})
        
        # Store configs for later use
        for name, config in strategies_config.items():
            cls._configs[name] = config
        
        return strategies_config
    
    @classmethod
    def save_config(cls, config_path: str, configs: Dict[str, Dict[str, Any]]) -> None:
        """Save strategy configurations to YAML file."""
        data = {"strategies": configs}
        path = Path(config_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        
        with open(path, 'w') as f:
            yaml.dump(data, f, default_flow_style=False, sort_keys=False)
    
    @classmethod
    def get_instance(cls, name: str) -> Optional[BaseStrategy]:
        """Get an existing strategy instance."""
        return cls._instances.get(name)
    
    @classmethod
    def start_all(cls) -> None:
        """Start all instantiated strategies."""
        for strategy in cls._instances.values():
            strategy.start()
    
    @classmethod
    def stop_all(cls) -> None:
        """Stop all instantiated strategies."""
        for strategy in cls._instances.values():
            strategy.stop()
    
    @classmethod
    def clear(cls) -> None:
        """Clear all registered strategies and instances."""
        cls._strategies.clear()
        cls._instances.clear()
        cls._configs.clear()


# Decorator for easy strategy registration
def register_strategy(name: str):
    """Decorator to register a strategy class."""
    def decorator(cls: Type[BaseStrategy]) -> Type[BaseStrategy]:
        StrategyRegistry.register_strategy(name, cls)
        return cls
    return decorator


# Auto-discovery of strategies in a module
def auto_register_strategies(module) -> List[str]:
    """
    Automatically register all BaseStrategy subclasses in a module.
    
    Args:
        module: Module to scan for strategies.
        
    Returns:
        List of registered strategy names.
    """
    registered = []
    for attr_name in dir(module):
        attr = getattr(module, attr_name)
        if isinstance(attr, type) and issubclass(attr, BaseStrategy) and attr is not BaseStrategy:
            name = getattr(attr, 'STRATEGY_NAME', attr_name)
            StrategyRegistry.register_strategy(name, attr)
            registered.append(name)
    return registered
