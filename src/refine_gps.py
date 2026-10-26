import os
import sys
import pandas as pd
import numpy as np
from scipy import signal
import gpxpy

gpx_path = os.environ.get("S4A_GPX_PATH", r"C:\Users\maxie\Downloads\Research\Sidewalks4All_YOLO\data_collection\Track_2026-07-21_10_43_34.gpx")
csv_path = os.environ.get("S4A_CSV_PATH", r"C:\Users\maxie\Downloads\Research\Sidewalks4All_YOLO\data_collection\sensor_continuous_20260721_092008.csv")
log_path = csv_path.replace("sensor_continuous", "log") if "sensor_continuous" in csv_path else r"C:\Users\maxie\Downloads\Research\Sidewalks4All_YOLO\data_collection\log_20260721_092008.csv"

# 1. Read GPX
with open(gpx_path, 'r') as gpx_file:
    gpx = gpxpy.parse(gpx_file)

gpx_data = []
for track in gpx.tracks:
    for segment in track.segments:
        for pt in segment.points:
            # GPX times are UTC, convert to timezone naive for simple math
            dt = pt.time.replace(tzinfo=None)
            gpx_data.append({'time': dt, 'lat': pt.latitude, 'lon': pt.longitude})

df_gpx = pd.DataFrame(gpx_data)
df_gpx = df_gpx.sort_values('time')

gpx_start = df_gpx['time'].iloc[0]
df_gpx['t_sec'] = (df_gpx['time'] - gpx_start).dt.total_seconds()

# 2. Read CSV
df_csv = pd.read_csv(csv_path)
df_csv['Timestamp'] = pd.to_datetime(df_csv['Timestamp'])
df_csv = df_csv.sort_values('Timestamp')

csv_start = df_csv['Timestamp'].iloc[0]
df_csv['t_sec'] = (df_csv['Timestamp'] - csv_start).dt.total_seconds()

# 3. Resample both to 1Hz for Cross-Correlation
max_t_gpx = df_gpx['t_sec'].max()
max_t_csv = df_csv['t_sec'].max()

grid_gpx = np.arange(0, max_t_gpx, 1.0)
grid_csv = np.arange(0, max_t_csv, 1.0)

lat_gpx_interp = np.interp(grid_gpx, df_gpx['t_sec'], df_gpx['lat'])
lat_csv_interp = np.interp(grid_csv, df_csv['t_sec'], df_csv['Lat'])

# Normalize for correlation (subtract mean, divide by std)
lat_gpx_norm = (lat_gpx_interp - np.mean(lat_gpx_interp)) / np.std(lat_gpx_interp)
lat_csv_norm = (lat_csv_interp - np.mean(lat_csv_interp)) / np.std(lat_csv_interp)

# 4. Cross-Correlate
corr = signal.correlate(lat_gpx_norm, lat_csv_norm, mode='full')
lags = signal.correlation_lags(len(lat_gpx_norm), len(lat_csv_norm), mode='full')

best_lag = lags[np.argmax(corr)]
print(f"Optimal time shift (lag): {best_lag} seconds")

df_gpx['t_sec_aligned'] = df_gpx['t_sec'] - best_lag

# 5. Interpolate GPX Lat/Lon onto original CSV timestamps
df_csv['Refined_Lat'] = np.interp(df_csv['t_sec'], df_gpx['t_sec_aligned'], df_gpx['lat'])
df_csv['Refined_Lon'] = np.interp(df_csv['t_sec'], df_gpx['t_sec_aligned'], df_gpx['lon'])

df_csv['Lat'] = df_csv['Refined_Lat'].round(6)
df_csv['Lon'] = df_csv['Refined_Lon'].round(6)
df_csv = df_csv.drop(columns=['t_sec', 'Refined_Lat', 'Refined_Lon'])

refined_csv_path = csv_path.replace('.csv', '_refined.csv')
df_csv.to_csv(refined_csv_path, index=False)
print(f"Saved refined continuous log to {refined_csv_path}")

# 6. Interpolate for the YOLO log
df_log = pd.read_csv(log_path)
df_log['Timestamp'] = pd.to_datetime(df_log['Timestamp'])
df_log['t_sec'] = (df_log['Timestamp'] - csv_start).dt.total_seconds()

df_log['Refined_Lat'] = np.interp(df_log['t_sec'], df_gpx['t_sec_aligned'], df_gpx['lat'])
df_log['Refined_Lon'] = np.interp(df_log['t_sec'], df_gpx['t_sec_aligned'], df_gpx['lon'])

df_log['Lat'] = df_log['Refined_Lat'].round(6)
df_log['Lon'] = df_log['Refined_Lon'].round(6)
df_log = df_log.drop(columns=['t_sec', 'Refined_Lat', 'Refined_Lon'])

refined_log_path = log_path.replace('.csv', '_refined.csv')
df_log.to_csv(refined_log_path, index=False)
print(f"Saved refined YOLO log to {refined_log_path}")

print("Alignment and Refinement Complete!")
