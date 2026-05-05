import pandas as pd
import numpy as np
from datetime import datetime

class RealEstateDataPipeline:
    def __init__(self, appreciation_rate=0.04):
        """
        Initializes the pipeline with a nominal annual appreciation rate.
        """
        self.appreciation_rate = appreciation_rate
        self.numeric_features = ['sqft', 'lot_size_sqft', 'bedrooms', 'bathrooms']
        self.categorical_features = ['property_type', 'zip_code', 'county', 'city', 'state']
        self.geo_features = ['latitude', 'longitude']
        
    def _clean_strings(self, df: pd.DataFrame) -> pd.DataFrame:
        """Private method to handle currency and numeric string cleaning."""

        df = df.copy()
        cols_to_strip = self.numeric_features + ['last_sale_price', 'annual_tax', 'assessed_value']
        
        for col in cols_to_strip:
            if col in df.columns:
                df[col] = (df[col].astype(str)
                           .str.replace('"', '', regex=False)
                           .str.replace(',', '', regex=False))
                df[col] = pd.to_numeric(df[col], errors='coerce')
        return df

    def _engineer_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Applies feature engineering logic discussed."""

        df = df.copy()
        # 1. Structural Ratios
        # Avoid division by zero with small epsilon
        df['bath_per_bed'] = df['bathrooms'] / (df['bedrooms'] + 0.1)
        df['living_ratio'] = df['sqft'] / (df['lot_size_sqft'] + 0.1)
        
        # If 'unit' exists and isn't empty, it's likely a condo/apartment.
        df['is_multi_unit_complex'] = df['unit'].notna().astype(int)
        df['owner_occupied'] = df['owner_occupied'].astype(int)
        
        # 3. Tax Efficiency (Even if not using Assessed Value as a feature, 
        # the tax rate is a useful economic indicator for the area)
        if 'annual_tax' in df.columns and 'assessed_value' in df.columns:
            df['tax_rate'] = df['annual_tax'] / (df['assessed_value'] + 1)

        present_year = 2026 
        df['building_age'] = present_year - df['year_built']
        # Bins: 0-10 (New), 10-30 (Modern), 30-60 (Mid-Century), 60+ (Vintage)
        bins = [0, 30, 70, 500]
        labels = ['Modern', 'Mid-Century', 'Vintage']
        df['age_bin'] = pd.cut(df['building_age'], bins=bins, labels=labels)
            
        return df

    def _remove_outliers(self, df: pd.DataFrame, target_col: str) -> pd.DataFrame:
        """
        Removes extreme outliers based on the target price.
        Uses the 1.5 * IQR rule.
        """
        df = df.copy()
        q1 = df[target_col].quantile(0.25)
        q3 = df[target_col].quantile(0.75)
        iqr = q3 - q1
        
        lower_bound = q1 - 1.5 * iqr
        upper_bound = q3 + 1.5 * iqr
        
        # Filtering: Keep only rows within bounds
        # Note: We keep the lower bound > 0 because real estate can't be free
        clean_df = df[(df[target_col] >= max(0, lower_bound)) & 
                    (df[target_col] <= upper_bound)]
        
        removed_count = len(df) - len(clean_df)
        print(f"--- Outlier Removal: Dropped {removed_count} rows ---")
        
        return clean_df


    def process_training_data(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Specific flow for Training: Includes target variable adjustment (Appreciation).
        """
        df = df.copy()

        df = self._clean_strings(df)
        temp_df = df.copy()
        
        # Target Normalization: Adjusting historical prices to '2026 Dollars'
        temp_df['last_sale_date'] = pd.to_datetime(temp_df['last_sale_date'].astype(str).str.replace('"', ''))
        present_day = temp_df['last_sale_date'].max()
        
        # Calculate years between sale and our 'present' anchor
        days_diff = (present_day - temp_df['last_sale_date']).dt.days
        years_ago = days_diff / 365.25
        
        # Apply Appreciation Formula 
        price_adj = df['price_per_sqft'] * (1 + self.appreciation_rate) ** years_ago
        temp_df['last_sale_price_adj'] = price_adj
        df['last_sale_price_adj'] = price_adj
        # df['target_price_sqft'] = df['last_sale_price_adj'] / df['sqft']
        # Remove target outliers
        filtered_df = self._remove_outliers(temp_df, 'last_sale_price_adj')
        valid_indices = filtered_df.index

        X_raw = df.loc[valid_indices]

        y = df.loc[valid_indices, 'last_sale_price_adj']
                        
        return X_raw, y

    def process_inference_data(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Specific flow for Inference: No target calculation, handles 'current' context.
        """
        df = df.copy()
        df = self._clean_strings(df)
        df = self._engineer_features(df)
        return df

# --- Implementation Example ---
# pipeline = RealEstateDataPipeline(appreciation_rate=0.04)
# X_train, y_train = pipeline.process_training_data(raw_df)
