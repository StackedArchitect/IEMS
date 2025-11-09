"""
Data Loading Utilities
======================

Load and prepare the generated historical data for model training and simulation.
"""

import pandas as pd
import numpy as np
from typing import Dict, Tuple, List
import os


class HistoricalDataLoader:
    """
    Load and manage historical data for training and validation.
    """
    
    def __init__(self, data_dir: str = 'data/historical'):
        self.data_dir = data_dir
        self.zones = ['zone_1', 'zone_2', 'zone_3', 'zone_4', 'zone_5']
        self.data_cache = {}
        
    def load_all_data(self) -> Dict[str, pd.DataFrame]:
        """
        Load all historical datasets.
        
        Returns:
            Dictionary with all datasets keyed by name
        """
        print(f"Loading historical data from {self.data_dir}...")
        
        data = {}
        
        # Load weather data
        for zone in self.zones:
            filepath = os.path.join(self.data_dir, f'weather_{zone}.csv')
            data[f'weather_{zone}'] = pd.read_csv(filepath, parse_dates=['timestamp'])
            print(f"  ✓ Loaded weather_{zone}: {len(data[f'weather_{zone}'])} records")
        
        # Load generation data
        for zone in self.zones:
            filepath = os.path.join(self.data_dir, f'generation_{zone}.csv')
            data[f'generation_{zone}'] = pd.read_csv(filepath, parse_dates=['timestamp'])
            print(f"  ✓ Loaded generation_{zone}: {len(data[f'generation_{zone}'])} records")
        
        # Load demand data
        for zone in self.zones:
            filepath = os.path.join(self.data_dir, f'demand_{zone}.csv')
            data[f'demand_{zone}'] = pd.read_csv(filepath, parse_dates=['timestamp'])
            print(f"  ✓ Loaded demand_{zone}: {len(data[f'demand_{zone}'])} records")
        
        # Load market prices
        filepath = os.path.join(self.data_dir, 'market_prices.csv')
        data['market_prices'] = pd.read_csv(filepath, parse_dates=['timestamp'])
        print(f"  ✓ Loaded market_prices: {len(data['market_prices'])} records")
        
        # Load storage data
        filepath = os.path.join(self.data_dir, 'storage.csv')
        data['storage'] = pd.read_csv(filepath, parse_dates=['timestamp'])
        print(f"  ✓ Loaded storage: {len(data['storage'])} records")
        
        self.data_cache = data
        print(f"\n✓ Loaded {len(data)} datasets successfully\n")
        
        return data
    
    def get_train_test_split(self, test_size_months: int = 6) -> Tuple[Dict, Dict]:
        """
        Split data into training and test sets.
        
        Args:
            test_size_months: Number of months to reserve for testing
        
        Returns:
            (train_data, test_data) dictionaries
        """
        if not self.data_cache:
            self.load_all_data()
        
        train_data = {}
        test_data = {}
        
        # Calculate split point
        sample_df = self.data_cache[f'weather_{self.zones[0]}']
        total_hours = len(sample_df)
        test_hours = test_size_months * 30 * 24  # Approximate
        split_index = total_hours - test_hours
        
        print(f"Splitting data: {split_index} hours for training, {test_hours} hours for testing")
        
        for key, df in self.data_cache.items():
            train_data[key] = df.iloc[:split_index].copy()
            test_data[key] = df.iloc[split_index:].copy()
        
        return train_data, test_data
    
    def get_zone_data(self, zone: str, data_type: str = 'all') -> pd.DataFrame:
        """
        Get data for a specific zone.
        
        Args:
            zone: Zone identifier (e.g., 'zone_1')
            data_type: 'weather', 'generation', 'demand', or 'all'
        
        Returns:
            DataFrame with requested data
        """
        if not self.data_cache:
            self.load_all_data()
        
        if data_type == 'all':
            # Merge all data for this zone
            weather_df = self.data_cache[f'weather_{zone}']
            gen_df = self.data_cache[f'generation_{zone}']
            demand_df = self.data_cache[f'demand_{zone}']
            
            # Merge on timestamp
            merged = weather_df.merge(gen_df, on='timestamp', suffixes=('_weather', '_gen'))
            merged = merged.merge(demand_df, on='timestamp', suffixes=('', '_demand'))
            
            # Add market prices
            merged = merged.merge(self.data_cache['market_prices'], on='timestamp', suffixes=('', '_market'))
            
            return merged
        else:
            return self.data_cache[f'{data_type}_{zone}']
    
    def calculate_baseline_metrics(self) -> Dict:
        """
        Calculate baseline system performance metrics.
        
        Returns:
            Dictionary with baseline metrics
        """
        if not self.data_cache:
            self.load_all_data()
        
        print("Calculating baseline metrics...")
        
        # Aggregate across all zones
        total_generation = sum([
            self.data_cache[f'generation_{zone}']['delivered_generation_mw'].sum()
            for zone in self.zones
        ])
        
        total_curtailed = sum([
            self.data_cache[f'generation_{zone}']['curtailed_mw'].sum()
            for zone in self.zones
        ])
        
        total_demand = sum([
            self.data_cache[f'demand_{zone}']['total_demand_mw'].sum()
            for zone in self.zones
        ])
        
        # Calculate metrics
        total_generated = total_generation + total_curtailed
        
        # Assume 11% losses in baseline
        losses_mwh = total_generated * 0.11
        available_after_losses = total_generated - losses_mwh
        
        # Reliability: energy delivered / energy demanded
        energy_delivered = min(available_after_losses, total_demand)
        reliability = energy_delivered / total_demand
        
        # Storage utilization from data
        storage_df = self.data_cache['storage']
        battery_utilization = storage_df['battery_utilization'].mean()
        hydro_utilization = storage_df['hydro_utilization'].mean()
        
        # Calculate financial metrics
        market_df = self.data_cache['market_prices']
        avg_price = market_df['price_inr_per_mwh'].mean()
        
        # Revenue (delivered energy * price)
        revenue_inr = (energy_delivered / 1000) * avg_price  # Convert to MWh, multiply by price
        
        # Penalties for shortfall (500 INR/MWh)
        shortfall_mwh = total_demand - energy_delivered
        penalty_inr = (shortfall_mwh / 1000) * 500
        
        # Curtailment cost
        curtailment_cost_inr = (total_curtailed / 1000) * avg_price
        
        metrics = {
            'total_generated_mwh': total_generated / 1000,
            'total_delivered_mwh': energy_delivered / 1000,
            'total_demand_mwh': total_demand / 1000,
            'curtailed_mwh': total_curtailed / 1000,
            'losses_percentage': 11.0,  # Baseline assumption
            'reliability_percentage': reliability * 100,
            'battery_utilization': battery_utilization,
            'hydro_utilization': hydro_utilization,
            'avg_price_inr_per_mwh': avg_price,
            'revenue_inr_million': revenue_inr / 1e6,
            'penalty_inr_million': penalty_inr / 1e6,
            'curtailment_cost_inr_million': curtailment_cost_inr / 1e6,
        }
        
        print("\nBASELINE SYSTEM METRICS:")
        print("="*60)
        print(f"Total Generated: {metrics['total_generated_mwh']:,.0f} MWh")
        print(f"Total Delivered: {metrics['total_delivered_mwh']:,.0f} MWh")
        print(f"Total Demand: {metrics['total_demand_mwh']:,.0f} MWh")
        print(f"Curtailed: {metrics['curtailed_mwh']:,.0f} MWh ({metrics['curtailed_mwh']/metrics['total_generated_mwh']*100:.2f}%)")
        print(f"Losses: {metrics['losses_percentage']:.1f}%")
        print(f"Reliability: {metrics['reliability_percentage']:.1f}%")
        print(f"Storage Utilization: Battery {metrics['battery_utilization']:.1%}, Hydro {metrics['hydro_utilization']:.1%}")
        print(f"\nFinancial:")
        print(f"Revenue: INR {metrics['revenue_inr_million']:,.0f}M")
        print(f"Penalties: INR {metrics['penalty_inr_million']:,.0f}M")
        print(f"Curtailment Loss: INR {metrics['curtailment_cost_inr_million']:,.0f}M")
        print("="*60 + "\n")
        
        return metrics


def prepare_forecasting_data(data_loader: HistoricalDataLoader, 
                             zone: str) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Prepare data for forecasting model training.
    
    Args:
        data_loader: HistoricalDataLoader instance
        zone: Zone to prepare data for
    
    Returns:
        (features_df, targets_df)
    """
    # Get zone data
    df = data_loader.get_zone_data(zone, 'all')
    
    # Create features
    features = df[['timestamp', 'wind_speed', 'solar_irradiance', 'temperature',
                   'humidity', 'air_pressure']].copy()
    
    # Create targets
    targets = df[['timestamp', 'total_generation_mw', 'total_demand_mw', 
                  'price_inr_per_mwh']].copy()
    
    return features, targets


def prepare_storage_optimization_data(data_loader: HistoricalDataLoader) -> pd.DataFrame:
    """
    Prepare data for storage optimization training.
    
    Returns:
        DataFrame with generation, demand, prices for all timesteps
    """
    market_df = data_loader.data_cache['market_prices'].copy()
    
    # Add aggregated generation and demand
    total_generation = np.zeros(len(market_df))
    total_demand = np.zeros(len(market_df))
    
    for zone in data_loader.zones:
        gen_df = data_loader.data_cache[f'generation_{zone}']
        demand_df = data_loader.data_cache[f'demand_{zone}']
        
        total_generation += gen_df['total_generation_mw'].values
        total_demand += demand_df['total_demand_mw'].values
    
    market_df['total_generation'] = total_generation
    market_df['total_demand'] = total_demand
    
    return market_df


# ============================================================================
# EXAMPLE USAGE
# ============================================================================

if __name__ == "__main__":
    # Load data
    loader = HistoricalDataLoader()
    data = loader.load_all_data()
    
    # Calculate baseline metrics
    baseline = loader.calculate_baseline_metrics()
    
    # Get train/test split
    train_data, test_data = loader.get_train_test_split(test_size_months=6)
    
    print(f"Training set size: {len(train_data['market_prices'])} hours")
    print(f"Test set size: {len(test_data['market_prices'])} hours")
    
    # Example: Get data for zone 1
    zone1_data = loader.get_zone_data('zone_1', 'all')
    print(f"\nZone 1 merged data shape: {zone1_data.shape}")
    print(f"Columns: {list(zone1_data.columns)}")
