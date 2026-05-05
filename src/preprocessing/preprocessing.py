from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import TargetEncoder, StandardScaler, OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer

import sys
from pathlib import Path
current_file = Path(__file__).resolve()
project_root = current_file.parent.parent.parent
# Add the project root to sys.path
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

def get_preprocessing_pipeline():
    """
    Constructs a professional ColumnTransformer.
    Target Encoding for high-cardinality features (Zip, City).
    One-Hot Encoding for low-cardinality features (Property Type).
    Scaling for numeric features.
    """
    
    # 1. High Cardinality (Target Encoding)
    # These have too many unique values for One-Hot Encoding
    target_encode_cols = ['zip_code', 'city', 'county']
    
    # 2. Low Cardinality (One-Hot Encoding)
    # Categorical variables with few unique options
    one_hot_cols = ['property_type', 'state', 'age_bin']
    
    # 3. Numeric Features (Standard Scaling)
    numeric_cols = [
        'living_ratio', 'latitude', 'longitude', 'bath_per_bed',
        'owner_occupied' ,'living_ratio', 'is_multi_unit_complex',
    ]

    # Defining the individual transformers
    # Note: smooth='auto' in TargetEncoder prevents overfitting in small datasets
    preprocessor = ColumnTransformer(
        transformers=[
            ('num', Pipeline([
                ('imputer', SimpleImputer(strategy='median')),
                ('scaler', StandardScaler())
            ]), numeric_cols),
            
            ('target_enc', TargetEncoder(smooth='auto'), target_encode_cols),
            
            ('one_hot', OneHotEncoder(handle_unknown='ignore', sparse_output=False), one_hot_cols)
        ],
        remainder='drop' # Drop columns like IDs or addresses
    )
    
    return preprocessor