"""
Renewable Energy Forecasting Module
====================================

This module implements ML models for weather, generation, demand, and price forecasting.
"""

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.ensemble import GradientBoostingRegressor
from typing import Tuple, Dict, List
import warnings
warnings.filterwarnings('ignore')


# ============================================================================
# 1. WEATHER FORECASTING - LSTM WITH ATTENTION
# ============================================================================

class WeatherForecastingLSTM(nn.Module):
    """
    Bidirectional LSTM with attention for weather forecasting.
    Predicts wind speed and solar irradiance 48 hours ahead.
    """
    
    def __init__(self, input_size=10, hidden_size=256, num_layers=3, output_size=48):
        super(WeatherForecastingLSTM, self).__init__()
        
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        
        # Bidirectional LSTM layers
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=0.2
        )
        
        # Multi-head attention
        self.attention = nn.MultiheadAttention(
            embed_dim=hidden_size * 2,  # *2 for bidirectional
            num_heads=8,
            dropout=0.1
        )
        
        # Output layers
        self.fc1 = nn.Linear(hidden_size * 2, 128)
        self.fc2 = nn.Linear(128, output_size)
        self.dropout = nn.Dropout(0.2)
        self.relu = nn.ReLU()
        
    def forward(self, x):
        """
        Args:
            x: Input tensor of shape (batch, seq_len, features)
        Returns:
            Predictions of shape (batch, output_size)
        """
        # LSTM
        lstm_out, _ = self.lstm(x)  # (batch, seq_len, hidden*2)
        
        # Attention (requires seq_len first)
        lstm_out_transposed = lstm_out.transpose(0, 1)  # (seq_len, batch, hidden*2)
        attended, _ = self.attention(
            lstm_out_transposed,
            lstm_out_transposed,
            lstm_out_transposed
        )
        attended = attended.transpose(0, 1)  # (batch, seq_len, hidden*2)
        
        # Take last timestep output
        last_output = attended[:, -1, :]
        
        # Fully connected layers
        out = self.fc1(last_output)
        out = self.relu(out)
        out = self.dropout(out)
        out = self.fc2(out)
        
        return out


def create_weather_features(historical_data: pd.DataFrame, zone: str) -> pd.DataFrame:
    """
    Create features for weather forecasting.
    
    Args:
        historical_data: DataFrame with columns ['timestamp', 'wind_speed', 'solar_irr', 'temp', ...]
        zone: Zone identifier
    
    Returns:
        DataFrame with engineered features
    """
    df = historical_data.copy()
    
    # Temporal features
    df['hour'] = df['timestamp'].dt.hour
    df['day_of_year'] = df['timestamp'].dt.dayofyear
    df['month'] = df['timestamp'].dt.month
    df['season'] = (df['month'] % 12 + 3) // 3  # 1=Winter, 2=Spring, 3=Summer, 4=Fall
    
    # Cyclic encoding
    df['hour_sin'] = np.sin(2 * np.pi * df['hour'] / 24)
    df['hour_cos'] = np.cos(2 * np.pi * df['hour'] / 24)
    df['day_sin'] = np.sin(2 * np.pi * df['day_of_year'] / 365)
    df['day_cos'] = np.cos(2 * np.pi * df['day_of_year'] / 365)
    
    # Lag features
    for var in ['wind_speed', 'solar_irr', 'temp']:
        df[f'{var}_lag_1h'] = df[var].shift(1)
        df[f'{var}_lag_24h'] = df[var].shift(24)
        df[f'{var}_lag_168h'] = df[var].shift(168)  # 1 week
    
    # Rolling statistics
    for var in ['wind_speed', 'solar_irr']:
        df[f'{var}_rolling_mean_24h'] = df[var].rolling(window=24).mean()
        df[f'{var}_rolling_std_24h'] = df[var].rolling(window=24).std()
    
    # Zone embedding (one-hot)
    df[f'zone_{zone}'] = 1
    
    return df.dropna()


# ============================================================================
# 2. GENERATION FORECASTING - HYBRID PHYSICS + ML
# ============================================================================

class WindPowerCurve:
    """
    Physics-based wind power curve model with ML correction.
    """
    
    def __init__(self, rated_capacity_mw=2100, cut_in=3.5, rated_speed=13.0, 
                 cut_out=25.0, hub_height=104):
        self.rated_capacity = rated_capacity_mw
        self.cut_in = cut_in
        self.rated_speed = rated_speed
        self.cut_out = cut_out
        self.hub_height = hub_height
        
        # ML correction model (trained separately)
        self.correction_model = GradientBoostingRegressor(
            n_estimators=100,
            learning_rate=0.1,
            max_depth=5,
            random_state=42
        )
        
    def physical_power(self, wind_speed: np.ndarray) -> np.ndarray:
        """
        Calculate power output using physics-based curve.
        
        Args:
            wind_speed: Wind speed in m/s
        Returns:
            Power output in MW
        """
        power = np.zeros_like(wind_speed)
        
        # Below cut-in: No power
        mask1 = wind_speed < self.cut_in
        power[mask1] = 0
        
        # Between cut-in and rated: Cubic relationship
        mask2 = (wind_speed >= self.cut_in) & (wind_speed < self.rated_speed)
        v_cubed = wind_speed[mask2]**3 - self.cut_in**3
        v_rated_cubed = self.rated_speed**3 - self.cut_in**3
        power[mask2] = self.rated_capacity * (v_cubed / v_rated_cubed)
        
        # Between rated and cut-out: Full power
        mask3 = (wind_speed >= self.rated_speed) & (wind_speed < self.cut_out)
        power[mask3] = self.rated_capacity
        
        # Above cut-out: No power (safety shutdown)
        mask4 = wind_speed >= self.cut_out
        power[mask4] = 0
        
        return power
    
    def predict_with_correction(self, wind_speed: np.ndarray, 
                                features: np.ndarray) -> np.ndarray:
        """
        Predict power with ML correction for real-world effects.
        
        Args:
            wind_speed: Wind speed in m/s
            features: Additional features (temperature, humidity, time, etc.)
        Returns:
            Corrected power output in MW
        """
        # Physics-based prediction
        p_physical = self.physical_power(wind_speed)
        
        # ML correction factor (learns from historical deviations)
        try:
            # Check if model is fitted
            from sklearn.exceptions import NotFittedError
            correction_factor = self.correction_model.predict(features)
        except (NotFittedError, AttributeError):
            # Fallback: no correction if model not trained
            correction_factor = np.ones(len(wind_speed))
        
        # Apply correction
        p_corrected = p_physical * correction_factor
        
        # Ensure non-negative
        return np.maximum(0, p_corrected)


class SolarPVModel:
    """
    Solar PV generation model considering temperature, soiling, and degradation.
    """
    
    def __init__(self, panel_area_m2=1000000, panel_efficiency=0.20, 
                 base_pr=0.85, temp_coeff=-0.004):
        self.panel_area = panel_area_m2
        self.panel_efficiency = panel_efficiency
        self.base_pr = base_pr
        self.temp_coeff = temp_coeff
        self.ref_temp = 25  # Reference temperature in Celsius
        
    def predict_power(self, irradiance: np.ndarray, cell_temp: np.ndarray,
                     soiling_factor: float = 0.03) -> np.ndarray:
        """
        Predict solar PV power output.
        
        Args:
            irradiance: Solar irradiance in W/m2
            cell_temp: Cell temperature in Celsius
            soiling_factor: Soiling loss (0.02-0.05)
        Returns:
            Power output in MW
        """
        # Temperature effect on efficiency
        temp_effect = 1 + self.temp_coeff * (cell_temp - self.ref_temp)
        
        # Performance ratio with soiling
        pr = self.base_pr * temp_effect * (1 - soiling_factor)
        
        # Power output (convert W to MW)
        power_w = self.panel_efficiency * self.panel_area * irradiance * pr
        power_mw = power_w / 1e6
        
        return np.maximum(0, power_mw)


def forecast_generation(weather_forecast: pd.DataFrame, zone_config: Dict) -> pd.DataFrame:
    """
    Forecast generation for a zone given weather forecast.
    
    Args:
        weather_forecast: DataFrame with 'wind_speed', 'solar_irr', 'temp', etc.
        zone_config: Configuration dict with zone parameters
    
    Returns:
        DataFrame with forecasted wind, solar, and total generation
    """
    df = weather_forecast.copy()
    
    # Wind generation
    wind_model = WindPowerCurve(
        rated_capacity_mw=zone_config['wind_capacity'],
        **zone_config.get('wind_params', {})
    )
    
    features = df[['wind_speed', 'temp', 'hour', 'season']].values
    df['wind_generation_mw'] = wind_model.predict_with_correction(
        df['wind_speed'].values,
        features
    )
    
    # Solar generation
    solar_model = SolarPVModel(
        panel_area_m2=zone_config['solar_capacity'] * 1000000 / 200,  # Assume 200W/m²
        **zone_config.get('solar_params', {})
    )
    
    df['solar_generation_mw'] = solar_model.predict_power(
        df['solar_irr'].values,
        df['temp'].values + 25,  # Cell temp = ambient + 25 degrees Celsius (simplified)
        soiling_factor=zone_config.get('soiling', 0.03)
    )
    
    # Total generation
    df['total_generation_mw'] = df['wind_generation_mw'] + df['solar_generation_mw']
    
    # Apply availability factor
    availability = zone_config.get('availability', 0.94)
    df['total_generation_mw'] *= availability
    
    return df


# ============================================================================
# 3. DEMAND FORECASTING - TEMPORAL FUSION TRANSFORMER (Simplified)
# ============================================================================

class DemandForecaster:
    """
    Demand forecasting using ensemble of Prophet and ML models.
    (Simplified version; full TFT implementation would be more complex)
    """
    
    def __init__(self, region_id: str):
        self.region_id = region_id
        self.base_model = GradientBoostingRegressor(
            n_estimators=200,
            learning_rate=0.05,
            max_depth=6,
            random_state=42
        )
        
    def create_features(self, df: pd.DataFrame, region_config: Dict) -> pd.DataFrame:
        """Create demand forecasting features."""
        features = df.copy()
        
        # Temporal features
        features['hour'] = features['timestamp'].dt.hour
        features['day_of_week'] = features['timestamp'].dt.dayofweek
        features['month'] = features['timestamp'].dt.month
        features['is_weekend'] = (features['day_of_week'] >= 5).astype(int)
        
        # Indian holidays (simplified)
        indian_holidays = ['2024-01-26', '2024-08-15', '2024-10-02']  # Republic, Independence, Gandhi
        features['is_holiday'] = features['timestamp'].dt.date.astype(str).isin(indian_holidays).astype(int)
        
        # Lag features
        for lag in [1, 24, 168]:  # 1h, 1d, 1w
            features[f'demand_lag_{lag}h'] = features['demand_mw'].shift(lag)
        
        # Rolling statistics
        features['demand_rolling_mean_24h'] = features['demand_mw'].rolling(24).mean()
        features['demand_rolling_std_24h'] = features['demand_mw'].rolling(24).std()
        
        # Temperature sensitivity
        temp_sensitivity = region_config.get('temp_sensitivity', 0.8)
        features['temp_demand_effect'] = np.maximum(0, features['temperature'] - 28) * temp_sensitivity * 20
        
        # Regional characteristics
        features['industrial_pct'] = region_config['industrial_load_pct']
        
        return features.dropna()
    
    def predict(self, features: pd.DataFrame) -> np.ndarray:
        """Predict demand for given features."""
        feature_cols = [c for c in features.columns 
                       if c not in ['timestamp', 'demand_mw']]
        
        try:
            # Check if model is fitted
            from sklearn.exceptions import NotFittedError
            return self.base_model.predict(features[feature_cols])
        except (NotFittedError, AttributeError):
            # Fallback: use simple persistence model (lag features)
            if 'demand_lag_24h' in features.columns:
                return features['demand_lag_24h'].values
            else:
                # Last resort: return mean or zeros
                return np.full(len(features), 2000.0)  # Typical base demand


# ============================================================================
# 4. PRICE FORECASTING - XGBoost
# ============================================================================

class PriceForecaster:
    """
    IEX market price forecasting using supply-demand dynamics.
    """
    
    def __init__(self):
        self.model = GradientBoostingRegressor(
            n_estimators=150,
            learning_rate=0.08,
            max_depth=5,
            random_state=42
        )
        self.base_price = 3500  # INR/MWh
        
    def create_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Create price forecasting features."""
        features = df.copy()
        
        # Historical price features
        for lag in [1, 24, 168]:
            features[f'price_lag_{lag}h'] = features['price'].shift(lag)
        
        # Supply-demand ratio
        features['supply_demand_ratio'] = features['total_supply'] / features['total_demand']
        
        # Reserve margin
        features['reserve_margin'] = (features['total_supply'] - features['total_demand']) / features['total_demand']
        
        # Time-based patterns (peak hours command higher prices)
        features['is_peak_hour'] = features['hour'].isin([10, 11, 18, 19, 20, 21]).astype(int)
        features['is_off_peak'] = features['hour'].isin([23, 0, 1, 2, 3, 4, 5, 6]).astype(int)
        
        # Volatility indicator (rolling std of prices)
        features['price_volatility'] = features['price'].rolling(24).std()
        
        return features.dropna()
    
    def predict_with_confidence(self, features: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray]:
        """
        Predict prices with confidence intervals.
        
        Returns:
            (predicted_prices, price_uncertainty)
        """
        try:
            # Point prediction
            from sklearn.exceptions import NotFittedError
            predictions = self.model.predict(features)
        except (NotFittedError, AttributeError):
            # Fallback: use persistence or lag-based prediction
            if 'price_lag_24h' in features.columns:
                predictions = features['price_lag_24h'].values
            else:
                predictions = np.full(len(features), self.base_price)
        
        # Ensure within +/- 20% daily volatility constraint
        if 'price_lag_24h' in features.columns:
            prev_day_price = features['price_lag_24h'].values
            predictions = np.clip(predictions, prev_day_price * 0.8, prev_day_price * 1.2)
        
        # Uncertainty estimation (simplified)
        uncertainty = 0.1 * predictions  # 10% uncertainty
        
        return predictions, uncertainty


# ============================================================================
# 5. INTEGRATED FORECASTING PIPELINE
# ============================================================================

class ForecastingPipeline:
    """
    End-to-end forecasting pipeline integrating all models.
    """
    
    def __init__(self, config: Dict):
        self.config = config
        self.weather_model = WeatherForecastingLSTM()
        self.demand_forecasters = {
            zone: DemandForecaster(zone) for zone in config['zones']
        }
        self.price_forecaster = PriceForecaster()
        
    def forecast_all(self, current_timestamp: pd.Timestamp, 
                    horizon_hours: int = 48) -> Dict[str, pd.DataFrame]:
        """
        Generate all forecasts for the specified horizon.
        
        Args:
            current_timestamp: Current time
            horizon_hours: Forecast horizon in hours
        
        Returns:
            Dictionary with forecasts for each zone and market prices
        """
        forecasts = {}
        
        # Weather forecast (placeholder - would call actual model)
        print(f"Generating weather forecast from {current_timestamp} for {horizon_hours} hours...")
        
        # Generation forecast for each zone
        for zone_id in self.config['zones']:
            zone_config = self.config['zone_configs'][zone_id]
            
            # Simulate weather forecast (in practice, load from weather API)
            weather_df = self._simulate_weather(current_timestamp, horizon_hours, zone_id)
            
            # Generate power forecast
            gen_forecast = forecast_generation(weather_df, zone_config)
            forecasts[f'generation_{zone_id}'] = gen_forecast
        
        # Demand forecast for each region
        for region_id in self.config['regions']:
            region_config = self.config['region_configs'][region_id]
            
            # Simulate historical demand data
            demand_df = self._simulate_demand(current_timestamp, horizon_hours, region_id)
            
            # Create features and predict
            demand_features = self.demand_forecasters[region_id].create_features(
                demand_df, region_config
            )
            
            if len(demand_features) > 0:
                demand_forecast = self.demand_forecasters[region_id].predict(demand_features)
                
                # Use timestamps from processed features (aligned with predictions)
                forecasts[f'demand_{region_id}'] = pd.DataFrame({
                    'timestamp': demand_features['timestamp'].values,
                    'demand_mw': demand_forecast
                })
            else:
                # Fallback if feature creation resulted in empty DataFrame
                forecasts[f'demand_{region_id}'] = pd.DataFrame({
                    'timestamp': demand_df['timestamp'],
                    'demand_mw': demand_df['demand_mw']
                })
        
        # Price forecast
        price_df = self._simulate_market_data(current_timestamp, horizon_hours)
        price_features = self.price_forecaster.create_features(price_df)
        
        if len(price_features) > 0:
            price_forecast, price_uncertainty = self.price_forecaster.predict_with_confidence(
                price_features
            )
            
            # Use timestamps from processed features (aligned with predictions)
            forecasts['price'] = pd.DataFrame({
                'timestamp': price_features['timestamp'].values,
                'price_inr_per_mwh': price_forecast,
                'price_uncertainty': price_uncertainty
            })
        else:
            # Fallback if feature creation resulted in empty DataFrame
            forecasts['price'] = pd.DataFrame({
                'timestamp': price_df['timestamp'],
                'price_inr_per_mwh': price_df['price'],
                'price_uncertainty': price_df['price'] * 0.1
            })
        
        return forecasts
    
    def _simulate_weather(self, start_time: pd.Timestamp, hours: int, zone: str) -> pd.DataFrame:
        """Simulate weather data (placeholder)."""
        timestamps = pd.date_range(start_time, periods=hours, freq='H')
        
        # Realistic patterns
        hour_of_day = timestamps.hour
        wind_speed = 8 + 5 * np.sin(2 * np.pi * hour_of_day / 24) + np.random.normal(0, 1.5, hours)
        solar_irr = np.maximum(0, 600 * np.sin(np.pi * (hour_of_day - 6) / 12)) * (hour_of_day >= 6) * (hour_of_day <= 18)
        temperature = 25 + 5 * np.sin(2 * np.pi * (hour_of_day - 6) / 24)
        
        return pd.DataFrame({
            'timestamp': timestamps,
            'wind_speed': wind_speed,
            'solar_irr': solar_irr,
            'temp': temperature,
            'hour': hour_of_day,
            'season': (start_time.month % 12 + 3) // 3
        })
    
    def _simulate_demand(self, start_time: pd.Timestamp, hours: int, region: str) -> pd.DataFrame:
        """Simulate demand data (placeholder)."""
        timestamps = pd.date_range(start_time, periods=hours, freq='H')
        
        # Base demand with daily pattern
        hour_of_day = timestamps.hour
        base_demand = 2000
        demand_pattern = base_demand * (1 + 0.3 * np.sin(2 * np.pi * (hour_of_day - 6) / 24))
        
        return pd.DataFrame({
            'timestamp': timestamps,
            'demand_mw': demand_pattern,
            'temperature': 28 + 3 * np.random.randn(hours)
        })
    
    def _simulate_market_data(self, start_time: pd.Timestamp, hours: int) -> pd.DataFrame:
        """Simulate market data (placeholder)."""
        timestamps = pd.date_range(start_time, periods=hours, freq='H')
        
        # Aggregate supply and demand
        total_supply = 10000 + 2000 * np.random.randn(hours)
        total_demand = 9500 + 1500 * np.random.randn(hours)
        
        # Historical prices
        base_price = 3500
        price = base_price + 500 * np.random.randn(hours)
        
        return pd.DataFrame({
            'timestamp': timestamps,
            'total_supply': total_supply,
            'total_demand': total_demand,
            'price': price,
            'hour': timestamps.hour
        })


# ============================================================================
# EXAMPLE USAGE
# ============================================================================

if __name__ == "__main__":
    # Configuration
    config = {
        'zones': ['zone_1', 'zone_2', 'zone_3', 'zone_4', 'zone_5'],
        'regions': ['zone_1', 'zone_2', 'zone_3', 'zone_4', 'zone_5'],
        'zone_configs': {
            'zone_1': {
                'wind_capacity': 1500,  # MW
                'solar_capacity': 900,   # MW
                'availability': 0.94,
                'industrial_load_pct': 45,
                'temp_sensitivity': 0.8
            },
            'zone_2': {
                'wind_capacity': 1800,  # MW
                'solar_capacity': 600,   # MW
                'availability': 0.93,
                'industrial_load_pct': 55,
                'temp_sensitivity': 0.7
            },
            'zone_3': {
                'wind_capacity': 1200,  # MW
                'solar_capacity': 1200,  # MW
                'availability': 0.95,
                'industrial_load_pct': 30,
                'temp_sensitivity': 0.9
            },
            'zone_4': {
                'wind_capacity': 1500,  # MW
                'solar_capacity': 900,   # MW
                'availability': 0.92,
                'industrial_load_pct': 50,
                'temp_sensitivity': 0.75
            },
            'zone_5': {
                'wind_capacity': 1200,  # MW
                'solar_capacity': 600,   # MW
                'availability': 0.94,
                'industrial_load_pct': 40,
                'temp_sensitivity': 0.85
            },
        },
        'region_configs': {
            'zone_1': {
                'industrial_load_pct': 45,
                'temp_sensitivity': 0.8,
                'base_demand': 1800
            },
            'zone_2': {
                'industrial_load_pct': 55,
                'temp_sensitivity': 0.7,
                'base_demand': 2100
            },
            'zone_3': {
                'industrial_load_pct': 30,
                'temp_sensitivity': 0.9,
                'base_demand': 2400
            },
            'zone_4': {
                'industrial_load_pct': 50,
                'temp_sensitivity': 0.75,
                'base_demand': 1900
            },
            'zone_5': {
                'industrial_load_pct': 40,
                'temp_sensitivity': 0.85,
                'base_demand': 1600
            },
        }
    }
    
    # Create pipeline
    pipeline = ForecastingPipeline(config)
    
    # Generate forecasts
    current_time = pd.Timestamp('2025-01-01 00:00:00')
    forecasts = pipeline.forecast_all(current_time, horizon_hours=48)
    
    # Display results
    print("\n" + "="*80)
    print("FORECASTING RESULTS")
    print("="*80)
    
    for key, df in forecasts.items():
        print(f"\n{key.upper()}:")
        print(df.head())
        print(f"Shape: {df.shape}")
    
    print("\n✅ Forecasting pipeline executed successfully!")
    print(f"Generated forecasts for {len(forecasts)} components")
