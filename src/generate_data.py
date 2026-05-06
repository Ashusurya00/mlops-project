import pandas as pd
import numpy as np
import os
from src.logger import get_logger

logger = get_logger(__name__)

def generate_insurance_data(n_samples=1000):
    """Generates a synthetic insurance fraud dataset."""
    np.random.seed(42)
    
    data = {
        'policy_id': range(1, n_samples + 1),
        'age': np.random.randint(18, 75, n_samples),
        'policy_annual_premium': np.random.uniform(500, 2000, n_samples),
        'umbrella_limit': np.random.choice([0, 1000000, 2000000, 5000000], n_samples),
        'insured_sex': np.random.choice(['MALE', 'FEMALE'], n_samples),
        'insured_education_level': np.random.choice(['High School', 'College', 'Masters', 'PhD'], n_samples),
        'incident_type': np.random.choice(['Single Vehicle Collision', 'Multi-vehicle Collision', 'Parked Car', 'Vehicle Theft'], n_samples),
        'collision_type': np.random.choice(['Side Collision', 'Rear Collision', 'Front Collision', 'None'], n_samples),
        'incident_severity': np.random.choice(['Trivial Damage', 'Minor Damage', 'Major Damage', 'Total Loss'], n_samples),
        'authorities_contacted': np.random.choice(['Police', 'Fire', 'Other', 'None'], n_samples),
        'number_of_vehicles_involved': np.random.randint(1, 5, n_samples),
        'property_damage': np.random.choice(['YES', 'NO', '?'], n_samples),
        'bodily_injuries': np.random.randint(0, 3, n_samples),
        'witnesses': np.random.randint(0, 4, n_samples),
        'police_report_available': np.random.choice(['YES', 'NO', '?'], n_samples),
        'total_claim_amount': np.random.uniform(100, 100000, n_samples),
        'auto_make': np.random.choice(['Audi', 'BMW', 'Ford', 'Honda', 'Toyota', 'Volkswagen'], n_samples),
        'fraud_reported': np.random.choice([0, 1], n_samples, p=[0.75, 0.25])
    }
    
    df = pd.DataFrame(data)
    
    # Save to data directory
    os.makedirs('data', exist_ok=True)
    df.to_csv('data/insurance_fraud.csv', index=False)
    logger.info(f"Generated {n_samples} samples and saved to data/insurance_fraud.csv")
    return df

if __name__ == "__main__":
    generate_insurance_data()
