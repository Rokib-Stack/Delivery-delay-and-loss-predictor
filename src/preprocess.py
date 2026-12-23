import pandas as pd
import numpy as np


df = pd.read_csv('data/train.csv')
print("number of rows in initial dataset(Rows):", len(df))


df['Time_taken(min)'] = df['Time_taken(min)'].astype(str).str.replace('(min) ', '', regex=False).str.strip()
df['Weatherconditions'] = df['Weatherconditions'].astype(str).str.replace('conditions ', '', regex=False).str.strip()


for col in df.select_dtypes(include='object').columns:
    df[col] = df[col].str.strip()
    df[col] = df[col].replace('NaN', np.nan)


num_cols = ['Delivery_person_Age', 'Delivery_person_Ratings', 'Vehicle_condition', 'Time_taken(min)']
for col in num_cols:
    df[col] = pd.to_numeric(df[col], errors='coerce')


df = df.dropna(subset=[
    'Restaurant_latitude', 'Restaurant_longitude',
    'Delivery_location_latitude', 'Delivery_location_longitude',
    'Delivery_person_Age', 'Delivery_person_Ratings',
    'Weatherconditions', 'Road_traffic_density', 'Vehicle_condition',
    'Type_of_order', 'Time_taken(min)'
]).copy()


def calculate_distance(lat1, lon1, lat2, lon2):
    R = 6371  
    phi1, phi2 = np.radians(lat1), np.radians(lat2)
    dphi = np.radians(lat2 - lat1)
    dlambda = np.radians(lon2 - lon1)
    a = np.sin(dphi/2)**2 + np.cos(phi1)*np.cos(phi2)*np.sin(dlambda/2)**2
    return 2 * R * np.arctan2(np.sqrt(a), np.sqrt(1 - a))

df['order_distance_km'] = calculate_distance(
    df['Restaurant_latitude'], df['Restaurant_longitude'],
    df['Delivery_location_latitude'], df['Delivery_location_longitude']
)

df = df[(df['order_distance_km'] > 0.1) & (df['order_distance_km'] < 50)]

df['partner_experience_score'] = (df['Delivery_person_Age'] - 18) * 0.5 + (df['Delivery_person_Ratings'] * 2)


df['vehicle_condition'] = df['Vehicle_condition'].astype(int)
df['weather_condition'] = df['Weatherconditions']
df['traffic_condition'] = df['Road_traffic_density']
df['product_category'] = df['Type_of_order']


df['delayed'] = (df['Time_taken(min)'] > 30).astype(int)


final_columns = [
    'order_distance_km',
    'vehicle_condition',
    'partner_experience_score',
    'weather_condition',
    'traffic_condition',
    'product_category',
    'Time_taken(min)',
    'delayed'
]
clean_df = df[final_columns]
clean_df.to_csv('data/clean_delivery_data.csv', index=False)

print("Number of rows after cleaning:", len(clean_df))
print("Delayed (1) vs On-time (0) ratio:\n", clean_df['delayed'].value_counts())
print("successfully data/clean_delivery_data.csv !")
