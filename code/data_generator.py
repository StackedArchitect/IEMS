"""
Realistic Historical Data Generator for Renewable Energy System
================================================================

This module generates synthetic but realistic historical data based on:
- 5 years of hourly data (43,800 hours)
- Indian weather patterns (monsoon, summer, winter)
- Realistic demand profiles (industrial/residential mix)
- IEX market price patterns
- Storage utilization patterns

Note: In production, this would be replaced with actual historical data from:
- IMD (India Meteorological Department)
- SCADA systems
- IEX market data
- Battery Management Systems
"""

import numpy as np
import pandas as pd
from datetime import datetime, timedelta
from typing import Dict, Tuple
import warnings
warnings.filterwarnings('ignore')


class RealisticDataGenerator:
    """
    Generate realistic 5-year historical data for renewable energy system.
    """
    
    def __init__(self, start_date: str = '2020-01-01', years: int = 5):
        self.start_date = pd.Timestamp(start_date)
        self.years = years
        self.hours = years * 8760  # 8760 hours per year
        
        # Indian seasons (approximate)
        self.seasons = {
            'winter': [11, 12, 1, 2],      # November to February
            'summer': [3, 4, 5, 6],        # March to June
            'monsoon': [7, 8, 9],          # July to September
            'post_monsoon': [10]            # October
        }
        
    def generate_complete_dataset(self, zones: list) -> Dict[str, pd.DataFrame]:
        """
        Generate complete historical dataset for all zones.
        
        Returns:
            Dictionary with datasets for weather, generation, demand, prices, storage
        """
        print(f"Generating {self.years} years of hourly data ({self.hours} records per zone)...")
        
        # Create timestamp index
        timestamps = pd.date_range(
            start=self.start_date,
            periods=self.hours,
            freq='H'
        )
        
        datasets = {}
        
        # Generate data for each zone
        for zone in zones:
            print(f"  Generating data for {zone}...")
            datasets[f'weather_{zone}'] = self._generate_weather_data(timestamps, zone)
            datasets[f'generation_{zone}'] = self._generate_generation_data(
                timestamps, zone, datasets[f'weather_{zone}']
            )
            datasets[f'demand_{zone}'] = self._generate_demand_data(timestamps, zone)
        
        # Generate market data (common across zones)
        print("  Generating IEX market price data...")
        datasets['market_prices'] = self._generate_market_prices(timestamps, datasets)
        
        # Generate storage data
        print("  Generating storage utilization data...")
        datasets['storage'] = self._generate_storage_data(timestamps)
        
        print(f"✓ Dataset generation complete: {len(datasets)} datasets created\n")
        return datasets
    
    def _generate_weather_data(self, timestamps: pd.DatetimeIndex, zone: str) -> pd.DataFrame:
        """
        Generate realistic weather data with seasonal patterns.
        """
        n = len(timestamps)
        df = pd.DataFrame({'timestamp': timestamps})
        
        # Extract time features
        df['hour'] = df['timestamp'].dt.hour
        df['month'] = df['timestamp'].dt.month
        df['day_of_year'] = df['timestamp'].dt.dayofyear
        
        # Zone-specific baseline characteristics
        zone_configs = {
            'zone_1': {'wind_base': 9.0, 'solar_base': 650, 'temp_base': 28},  # Western India
            'zone_2': {'wind_base': 10.5, 'solar_base': 620, 'temp_base': 26},  # Southern coastal
            'zone_3': {'wind_base': 7.5, 'solar_base': 680, 'temp_base': 30},  # Central India
            'zone_4': {'wind_base': 8.5, 'solar_base': 640, 'temp_base': 27},  # Northern plains
            'zone_5': {'wind_base': 11.0, 'solar_base': 600, 'temp_base': 25},  # Eastern coastal
        }
        config = zone_configs.get(zone, zone_configs['zone_1'])
        
        # WIND SPEED with realistic patterns
        # Base seasonal pattern (monsoon has higher winds)
        seasonal_wind = config['wind_base'] + 3.5 * np.sin(2 * np.pi * (df['day_of_year'] - 150) / 365)
        
        # Monsoon boost (July-September)
        monsoon_boost = np.where(df['month'].isin([7, 8, 9]), 2.5, 0)
        
        # Daily pattern (winds stronger during day)
        daily_pattern = 1.5 * np.sin(2 * np.pi * (df['hour'] - 6) / 24)
        
        # Random variations (autocorrelated for realism)
        np.random.seed(hash(zone) % 10000)
        noise = np.random.normal(0, 1.2, n)
        # Apply autocorrelation (weather persists)
        for i in range(1, n):
            noise[i] = 0.7 * noise[i-1] + 0.3 * noise[i]
        
        df['wind_speed'] = np.maximum(0, seasonal_wind + monsoon_boost + daily_pattern + noise)
        
        # Add extreme events (storms, calm periods)
        extreme_events = np.random.choice([0, 1], size=n, p=[0.98, 0.02])
        df['wind_speed'] = df['wind_speed'] * (1 + extreme_events * np.random.uniform(-0.5, 1.5, n))
        df['wind_speed'] = np.clip(df['wind_speed'], 0, 28)  # Physical limits
        
        # SOLAR IRRADIANCE
        # Only during daylight hours (6 AM to 6 PM)
        is_day = (df['hour'] >= 6) & (df['hour'] <= 18)
        
        # Peak at noon
        hour_angle = 2 * np.pi * (df['hour'] - 12) / 24
        solar_curve = config['solar_base'] * np.maximum(0, np.cos(hour_angle))
        
        # Seasonal variation (lower in monsoon due to clouds)
        seasonal_solar = np.where(df['month'].isin([7, 8, 9]), 0.6, 1.0)
        seasonal_solar *= np.where(df['month'].isin([11, 12, 1, 2]), 0.85, 1.0)  # Winter
        
        # Cloud cover (random but persistent)
        cloud_noise = np.random.normal(0, 0.15, n)
        for i in range(1, n):
            cloud_noise[i] = 0.8 * cloud_noise[i-1] + 0.2 * cloud_noise[i]
        cloud_factor = np.clip(1 + cloud_noise, 0.3, 1.0)
        
        df['solar_irradiance'] = np.where(is_day, solar_curve * seasonal_solar * cloud_factor, 0)
        df['solar_irradiance'] = np.maximum(0, df['solar_irradiance'])
        
        # TEMPERATURE
        # Base seasonal pattern
        seasonal_temp = config['temp_base'] + 8 * np.sin(2 * np.pi * (df['day_of_year'] - 100) / 365)
        
        # Daily pattern (cooler at night)
        daily_temp = -5 * np.cos(2 * np.pi * (df['hour'] - 14) / 24)
        
        # Random variations
        temp_noise = np.random.normal(0, 2, n)
        for i in range(1, n):
            temp_noise[i] = 0.85 * temp_noise[i-1] + 0.15 * temp_noise[i]
        
        df['temperature'] = seasonal_temp + daily_temp + temp_noise
        df['temperature'] = np.clip(df['temperature'], 5, 48)  # Realistic range for India
        
        # Additional weather features
        df['humidity'] = np.clip(50 + 20 * np.sin(2 * np.pi * df['day_of_year'] / 365) + 
                                 np.random.normal(0, 10, n), 20, 95)
        df['air_pressure'] = 1013 + np.random.normal(0, 5, n)
        
        return df[['timestamp', 'wind_speed', 'solar_irradiance', 'temperature', 
                   'humidity', 'air_pressure']]
    
    def _generate_generation_data(self, timestamps: pd.DatetimeIndex, zone: str, 
                                  weather_df: pd.DataFrame) -> pd.DataFrame:
        """
        Generate realistic generation data based on weather and equipment constraints.
        """
        df = pd.DataFrame({'timestamp': timestamps})
        
        # Zone capacity configuration
        zone_capacities = {
            'zone_1': {'wind': 1500, 'solar': 900},
            'zone_2': {'wind': 1800, 'solar': 600},
            'zone_3': {'wind': 1200, 'solar': 1200},
            'zone_4': {'wind': 1500, 'solar': 900},
            'zone_5': {'wind': 1200, 'solar': 1400},
        }
        capacity = zone_capacities.get(zone, zone_capacities['zone_1'])
        
        # Wind generation (using power curve physics)
        wind_speed = weather_df['wind_speed'].values
        v_cut_in, v_rated, v_cut_out = 3.5, 13.0, 25.0
        
        # Power curve calculation
        wind_power = np.zeros_like(wind_speed)
        
        # Region 2: Between cut-in and rated
        region2 = (wind_speed >= v_cut_in) & (wind_speed < v_rated)
        wind_power[region2] = capacity['wind'] * (
            (wind_speed[region2]**3 - v_cut_in**3) / (v_rated**3 - v_cut_in**3)
        )
        
        # Region 3: Rated power
        region3 = (wind_speed >= v_rated) & (wind_speed < v_cut_out)
        wind_power[region3] = capacity['wind']
        
        # Apply availability factor (equipment downtime)
        availability = np.random.choice([0, 1], size=len(wind_speed), p=[0.06, 0.94])
        wind_power *= availability
        
        # Add measurement noise
        wind_power *= (1 + np.random.normal(0, 0.02, len(wind_speed)))
        df['wind_generation_mw'] = np.maximum(0, wind_power)
        
        # Solar generation (using solar panel physics)
        solar_irr = weather_df['solar_irradiance'].values
        temp = weather_df['temperature'].values
        
        # Panel efficiency with temperature derating
        panel_efficiency = 0.20  # 20% base efficiency
        temp_coefficient = -0.004  # -0.4% per degree C
        temp_derating = 1 + temp_coefficient * (temp - 25)
        
        # Performance ratio (soiling, shading, etc.)
        performance_ratio = 0.82
        
        # Assume 200 W/m2 equivalent capacity per MW
        panel_area = capacity['solar'] * 5000  # m2 per MW
        
        solar_power = (panel_efficiency * panel_area * solar_irr * 
                      temp_derating * performance_ratio / 1e6)
        
        # Apply availability
        availability = np.random.choice([0, 1], size=len(solar_irr), p=[0.05, 0.95])
        solar_power *= availability
        
        # Add measurement noise
        solar_power *= (1 + np.random.normal(0, 0.01, len(solar_irr)))
        df['solar_generation_mw'] = np.maximum(0, solar_power)
        
        # Total generation
        df['total_generation_mw'] = df['wind_generation_mw'] + df['solar_generation_mw']
        
        # Curtailment events (when generation exceeds demand or grid limits)
        curtailment_prob = np.random.random(len(timestamps))
        curtailment = np.where(
            (curtailment_prob < 0.03) & (df['total_generation_mw'] > capacity['wind'] * 0.6),
            np.random.uniform(0.05, 0.15, len(timestamps)),
            0
        )
        df['curtailed_mw'] = df['total_generation_mw'] * curtailment
        df['delivered_generation_mw'] = df['total_generation_mw'] - df['curtailed_mw']
        
        return df
    
    def _generate_demand_data(self, timestamps: pd.DatetimeIndex, zone: str) -> pd.DataFrame:
        """
        Generate realistic demand data with industrial/residential patterns.
        """
        df = pd.DataFrame({'timestamp': timestamps})
        df['hour'] = df['timestamp'].dt.hour
        df['day_of_week'] = df['timestamp'].dt.dayofweek
        df['month'] = df['timestamp'].dt.month
        df['day_of_year'] = df['timestamp'].dt.dayofyear
        
        # Zone demand characteristics
        zone_demand_config = {
            'zone_1': {'base': 1800, 'industrial_pct': 0.45},
            'zone_2': {'base': 2100, 'industrial_pct': 0.55},
            'zone_3': {'base': 2400, 'industrial_pct': 0.30},
            'zone_4': {'base': 1900, 'industrial_pct': 0.50},
            'zone_5': {'base': 1600, 'industrial_pct': 0.40},
        }
        config = zone_demand_config.get(zone, zone_demand_config['zone_1'])
        
        base_demand = config['base']
        industrial_pct = config['industrial_pct']
        residential_pct = 1 - industrial_pct
        
        # INDUSTRIAL DEMAND (flatter profile, runs 24/7)
        industrial_base = base_demand * industrial_pct
        # Small daily variation
        industrial_pattern = 1 + 0.1 * np.sin(2 * np.pi * (df['hour'] - 10) / 24)
        # Weekend reduction
        weekend_factor = np.where(df['day_of_week'].isin([5, 6]), 0.75, 1.0)
        industrial_demand = industrial_base * industrial_pattern * weekend_factor
        
        # RESIDENTIAL DEMAND (strong daily pattern)
        residential_base = base_demand * residential_pct
        # Morning and evening peaks
        morning_peak = 0.3 * np.exp(-((df['hour'] - 8)**2) / 8)
        evening_peak = 0.5 * np.exp(-((df['hour'] - 20)**2) / 6)
        night_valley = -0.4 * np.exp(-((df['hour'] - 2)**2) / 8)
        residential_pattern = 1 + morning_peak + evening_peak + night_valley
        residential_demand = residential_base * residential_pattern
        
        # SEASONAL VARIATION (air conditioning in summer)
        seasonal_factor = 1 + 0.3 * np.sin(2 * np.pi * (df['day_of_year'] - 100) / 365)
        
        # TEMPERATURE-DRIVEN DEMAND (cooling load)
        # Simulate temperature effect
        temp_variation = np.random.normal(28, 5, len(timestamps))
        cooling_demand = np.maximum(0, (temp_variation - 28) * 15)  # 15 MW per degree above 28C
        
        # Total demand
        df['base_demand_mw'] = (industrial_demand + residential_demand) * seasonal_factor
        df['temperature_driven_mw'] = cooling_demand
        df['total_demand_mw'] = df['base_demand_mw'] + df['temperature_driven_mw']
        
        # Add random variations (load fluctuations)
        noise = np.random.normal(0, 0.03, len(timestamps))
        df['total_demand_mw'] *= (1 + noise)
        
        # Special events (festivals, holidays)
        special_events = np.random.choice([0, 1], size=len(timestamps), p=[0.98, 0.02])
        event_impact = special_events * np.random.uniform(-0.15, 0.25, len(timestamps))
        df['total_demand_mw'] *= (1 + event_impact)
        
        df['total_demand_mw'] = np.maximum(100, df['total_demand_mw'])  # Minimum demand
        
        return df[['timestamp', 'base_demand_mw', 'temperature_driven_mw', 'total_demand_mw']]
    
    def _generate_market_prices(self, timestamps: pd.DatetimeIndex, 
                                datasets: Dict) -> pd.DataFrame:
        """
        Generate realistic IEX market prices based on supply-demand dynamics.
        """
        df = pd.DataFrame({'timestamp': timestamps})
        df['hour'] = df['timestamp'].dt.hour
        df['day_of_week'] = df['timestamp'].dt.dayofweek
        
        # Aggregate supply and demand across all zones
        total_generation = sum([
            datasets[f'generation_{zone}']['total_generation_mw'].values
            for zone in ['zone_1', 'zone_2', 'zone_3', 'zone_4', 'zone_5']
        ])
        
        total_demand = sum([
            datasets[f'demand_{zone}']['total_demand_mw'].values
            for zone in ['zone_1', 'zone_2', 'zone_3', 'zone_4', 'zone_5']
        ])
        
        # Supply-demand ratio
        supply_demand_ratio = total_generation / (total_demand + 1)  # Avoid division by zero
        
        # Base price (INR/MWh)
        base_price = 3500
        
        # Price increases when supply is tight, decreases when abundant
        scarcity_multiplier = np.where(
            supply_demand_ratio < 0.95,
            1 + (0.95 - supply_demand_ratio) * 5,  # Price spikes when short
            1 - (supply_demand_ratio - 1) * 0.3    # Price drops when excess
        )
        
        # Peak hour premium (higher demand = higher price)
        peak_hours = df['hour'].isin([10, 11, 18, 19, 20, 21])
        peak_premium = np.where(peak_hours, 1.25, 0.95)
        
        # Weekend discount
        weekend_discount = np.where(df['day_of_week'].isin([5, 6]), 0.90, 1.0)
        
        # Market volatility
        daily_volatility = np.random.normal(0, 0.08, len(timestamps))
        for i in range(1, len(daily_volatility)):
            daily_volatility[i] = 0.6 * daily_volatility[i-1] + 0.4 * daily_volatility[i]
        
        # Calculate price
        df['price_inr_per_mwh'] = (base_price * scarcity_multiplier * 
                                   peak_premium * weekend_discount * 
                                   (1 + daily_volatility))
        
        # Apply +/- 20% daily constraint
        for i in range(24, len(df)):
            prev_day_price = df.loc[i-24, 'price_inr_per_mwh']
            df.loc[i, 'price_inr_per_mwh'] = np.clip(
                df.loc[i, 'price_inr_per_mwh'],
                prev_day_price * 0.80,
                prev_day_price * 1.20
            )
        
        # Ensure realistic bounds
        df['price_inr_per_mwh'] = np.clip(df['price_inr_per_mwh'], 2000, 8000)
        
        # Add market metadata
        df['supply_demand_ratio'] = supply_demand_ratio
        df['total_generation_mw'] = total_generation
        df['total_demand_mw'] = total_demand
        
        return df
    
    def _generate_storage_data(self, timestamps: pd.DatetimeIndex) -> pd.DataFrame:
        """
        Generate historical storage utilization data (suboptimal baseline).
        """
        df = pd.DataFrame({'timestamp': timestamps})
        
        # Current suboptimal storage usage (45% utilization)
        # Simulate rule-based charging (charge during day, discharge evening)
        hour = pd.to_datetime(timestamps).hour
        
        # Battery storage (720 MWh capacity, 200 MW power limit)
        battery_soc = np.zeros(len(timestamps))
        battery_power = np.zeros(len(timestamps))
        battery_soc[0] = 0.5  # Start at 50%
        
        for i in range(1, len(timestamps)):
            h = hour[i]
            
            # Simple rule: charge 10am-4pm, discharge 6pm-10pm
            if 10 <= h <= 16:
                battery_power[i] = -100 + np.random.normal(0, 20)  # Charging
            elif 18 <= h <= 22:
                battery_power[i] = 150 + np.random.normal(0, 30)   # Discharging
            else:
                battery_power[i] = np.random.normal(0, 10)         # Idle
            
            # Update SOC (0.25 hour timestep, 87% efficiency)
            if battery_power[i] < 0:  # Charging
                delta_soc = abs(battery_power[i]) * 0.25 * 0.87 / 720
            else:  # Discharging
                delta_soc = -battery_power[i] * 0.25 / 0.87 / 720
            
            battery_soc[i] = np.clip(battery_soc[i-1] + delta_soc, 0.20, 0.90)
        
        df['battery_state_of_charge'] = battery_soc
        df['battery_power_mw'] = battery_power
        
        # Pumped hydro storage (480 MWh capacity, 150 MW power limit)
        hydro_soc = np.zeros(len(timestamps))
        hydro_power = np.zeros(len(timestamps))
        hydro_soc[0] = 0.5
        
        for i in range(1, len(timestamps)):
            h = hour[i]
            
            # Less frequent operation than battery
            if 11 <= h <= 15:
                hydro_power[i] = -80 + np.random.normal(0, 15)
            elif 19 <= h <= 22:
                hydro_power[i] = 120 + np.random.normal(0, 25)
            else:
                hydro_power[i] = np.random.normal(0, 5)
            
            # Update SOC (77% efficiency for pumped hydro)
            if hydro_power[i] < 0:
                delta_soc = abs(hydro_power[i]) * 0.25 * 0.77 / 480
            else:
                delta_soc = -hydro_power[i] * 0.25 / 0.77 / 480
            
            hydro_soc[i] = np.clip(hydro_soc[i-1] + delta_soc, 0.20, 0.90)
        
        df['hydro_state_of_charge'] = hydro_soc
        df['hydro_power_mw'] = hydro_power
        
        # Calculate utilization (low because of rule-based operation)
        df['battery_utilization'] = np.abs(battery_power) / 200
        df['hydro_utilization'] = np.abs(hydro_power) / 150
        
        return df


# ============================================================================
# SAVE AND LOAD FUNCTIONS
# ============================================================================

def generate_and_save_dataset(output_dir: str = 'data/historical'):
    """
    Generate complete dataset and save to CSV files.
    """
    import os
    os.makedirs(output_dir, exist_ok=True)
    
    print("="*80)
    print("REALISTIC HISTORICAL DATA GENERATION")
    print("="*80)
    print(f"\nOutput directory: {output_dir}\n")
    
    zones = ['zone_1', 'zone_2', 'zone_3', 'zone_4', 'zone_5']
    generator = RealisticDataGenerator(start_date='2020-01-01', years=5)
    
    datasets = generator.generate_complete_dataset(zones)
    
    print("Saving datasets to CSV files...")
    for name, df in datasets.items():
        filepath = os.path.join(output_dir, f'{name}.csv')
        df.to_csv(filepath, index=False)
        print(f"  ✓ Saved {filepath} ({len(df)} rows, {df.shape[1]} columns)")
    
    # Generate summary statistics
    print("\n" + "="*80)
    print("DATASET SUMMARY STATISTICS")
    print("="*80)
    
    for zone in zones:
        weather_df = datasets[f'weather_{zone}']
        gen_df = datasets[f'generation_{zone}']
        demand_df = datasets[f'demand_{zone}']
        
        print(f"\n{zone.upper()}:")
        print(f"  Wind speed: {weather_df['wind_speed'].mean():.2f} ± {weather_df['wind_speed'].std():.2f} m/s")
        print(f"  Solar irradiance: {weather_df['solar_irradiance'].mean():.1f} ± {weather_df['solar_irradiance'].std():.1f} W/m2")
        print(f"  Generation: {gen_df['total_generation_mw'].mean():.1f} ± {gen_df['total_generation_mw'].std():.1f} MW")
        print(f"  Demand: {demand_df['total_demand_mw'].mean():.1f} ± {demand_df['total_demand_mw'].std():.1f} MW")
        print(f"  Curtailment rate: {(gen_df['curtailed_mw'].sum() / gen_df['total_generation_mw'].sum() * 100):.2f}%")
    
    market_df = datasets['market_prices']
    print(f"\nMARKET PRICES:")
    print(f"  Average: {market_df['price_inr_per_mwh'].mean():.0f} INR/MWh")
    print(f"  Range: {market_df['price_inr_per_mwh'].min():.0f} - {market_df['price_inr_per_mwh'].max():.0f} INR/MWh")
    print(f"  Peak hour avg: {market_df[market_df['timestamp'].dt.hour.isin([10,11,18,19,20,21])]['price_inr_per_mwh'].mean():.0f} INR/MWh")
    
    storage_df = datasets['storage']
    print(f"\nSTORAGE (BASELINE):")
    print(f"  Battery utilization: {storage_df['battery_utilization'].mean():.1%}")
    print(f"  Hydro utilization: {storage_df['hydro_utilization'].mean():.1%}")
    
    print("\n" + "="*80)
    print("✓ Dataset generation complete!")
    print("="*80)


# ============================================================================
# EXAMPLE USAGE
# ============================================================================

if __name__ == "__main__":
    generate_and_save_dataset(output_dir='data/historical')
