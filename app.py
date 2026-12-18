import pandas as pd
import folium
import streamlit as st
from streamlit_folium import st_folium
from math import radians, cos, sin, asin, sqrt
import numpy as np
from scipy.signal import butter, filtfilt
import matplotlib.pyplot as plt


# Title
st.title('Walking route to mailbox and back')

# Data
df_acc = pd.read_csv("https://raw.githubusercontent.com/JannePaaso71/Walking-Analysis-application/refs/heads/main/Data/Linear_Accelerometer.csv")
df_gps = pd.read_csv("https://raw.githubusercontent.com/JannePaaso71/Walking-Analysis-application/refs/heads/main/Data/Location.csv")

# print(df.columns)

df_gps = df_gps[df_gps['Horizontal Accuracy (m)'] < 6]
df_gps = df_gps.reset_index(drop=True)

if len(df_gps) < 2:
    st.write('No data')
    st.stop()

# Haversine formula
def haversine(lon1, lat1, lon2, lat2):
    lon1, lat1, lon2, lat2 = map(radians, [lon1, lat1, lon2, lat2])
    dlon = lon2 - lon1
    dlat = lat2 - lat1
    a = sin(dlat/2)**2 + cos(lat1) * cos(lat2) * sin(dlon/2)**2
    c = 2 * asin(sqrt(a))
    r = 6371000
    return c * r

# Calculate walking distance
df_gps['distance_calc'] = np.zeros(len(df_gps))

for i in range(len(df_gps) - 1):
    lon_1 = df_gps['Longitude (°)'][i]
    lon_2 = df_gps['Longitude (°)'][i + 1]
    lat_1 = df_gps['Latitude (°)'][i]
    lat_2 = df_gps['Latitude (°)'][i + 1]
    df_gps.loc[i + 1, 'distance_calc'] = haversine(lon_1, lat_1, lon_2, lat_2)

# Calculate total distance
df_gps['total_distance'] = df_gps['distance_calc'].cumsum()

total_distance = df_gps['total_distance'].iloc[-1]

# Calculate walking duration
gps_duration = df_gps["Time (s)"].iloc[-1] - df_gps["Time (s)"].iloc[0]

# Calculate average speed
average_speed = total_distance / gps_duration

# Display results
st.subheader("Analysis")

st.metric("Total distance", f"{total_distance:.2f} m")

st.metric("Average speed", f"{average_speed:.2f} m/s")

# Acceleration components
time = df_acc["Time (s)"]

x_acc = df_acc["X (m/s^2)"]
y_acc = df_acc["Y (m/s^2)"]
z_acc = df_acc["Z (m/s^2)"]

# Visualization of acceleration components
st.subheader("Acceleration components")

fig, ax = plt.subplots(3, 1, figsize=(12, 8), sharex=True)

ax[0].plot(time, x_acc)
ax[0].set_title("X-axis acceleration")
ax[0].set_ylabel("m/s²")
ax[0].grid()

ax[1].plot(time, y_acc)
ax[1].set_title("Y-axis acceleration")
ax[1].set_ylabel("m/s²")
ax[1].grid()

ax[2].plot(time, z_acc)
ax[2].set_title("Z-axis acceleration")
ax[2].set_ylabel("m/s²")
ax[2].set_xlabel("Time (s)")
ax[2].grid()

plt.xlim(100, 110)
plt.tight_layout()

st.pyplot(fig)
plt.close(fig)

# Selected acceleration component
acc = z_acc

st.write("Z-axis acceleration was selected for the analysis.")

# Sampling interval
dt = np.diff(time)
mean_dt = np.mean(dt)

# Sampling frequency
fs = 1 / mean_dt

# Step frequency based on manual calculation
freqOfSteps = 18 / 10

# Filtering parameters
lowLimit = freqOfSteps - 1.3
upLimit = freqOfSteps + 1.3

# Band-pass filter
b, a = butter(4, [lowLimit, upLimit], btype="bandpass", fs=fs)

# Filter acceleration data
filtered_acc = filtfilt(b, a, acc)

# Visualization of filtered acceleration
st.subheader("Filtered acceleration")

fig, ax = plt.subplots(figsize=(12, 4))

ax.plot(time, filtered_acc)
ax.set_title("Filtered Z-axis acceleration")
ax.set_xlabel("Time (s)")
ax.set_ylabel("Acceleration (m/s²)")
ax.grid()

st.pyplot(fig)
plt.close(fig)

# Total steps
total_steps = 0

for i in range(1, len(filtered_acc) - 1):
    if filtered_acc[i - 1] < filtered_acc[i] > filtered_acc[i + 1]:
        total_steps += 1

st.metric("Total steps", f"{total_steps}")

# Calculate step length
step_length = total_distance / total_steps

st.metric("Step length", f"{step_length:.2f} m")

# Visualization of walking route
st.subheader("Walking route")

lat1 = df_gps['Latitude (°)'].mean()
lon1 = df_gps['Longitude (°)'].mean()

my_map = folium.Map(location=[lat1, lon1], zoom_start=15)

coordinates = df_gps[["Latitude (°)", "Longitude (°)"]].values.tolist()

folium.PolyLine(coordinates, color="blue", weight= 3.5, opacity=1).add_to(my_map) # reitti

my_map.fit_bounds(coordinates)

st_folium(my_map, use_container_width=True, height=600)



st.line_chart(df_gps, x ='Time (s)', y ='total_distance', x_label='Time (s)', y_label='Total Distance (m)')

# Fourier

# Number of samples
N = len(acc)

# Remove DC component
acc_fft = acc - np.mean(acc)

# Fourier transform
fft_res = np.fft.rfft(acc_fft)

# Frequency axis
frequencies = np.fft.rfftfreq(N, mean_dt)

# Power spectral density
psd = np.abs(fft_res)**2 / (fs * N)

if N % 2 == 0:
    psd[1:-1] *= 2
else:
    psd[1:] *= 2

# Walking frequency range
mask = (frequencies >= lowLimit) & (frequencies <= upLimit)

# Dominant frequency
dominant_freq = frequencies[mask][np.argmax(psd[mask])]

# Walking duration
total_duration = time.iloc[-1] - time.iloc[0]

# Number of steps
fft_steps = round(dominant_freq * total_duration)

st.metric("Total steps (FFT)", fft_steps)

# Power spectral density
st.subheader("Power spectral density")

plt.figure(figsize=(12, 4))

plt.plot(frequencies, psd)
plt.xlabel("Frequency (Hz)")
plt.ylabel("PSD ((m/s²)²/Hz)")
plt.xlim(0, 5)
plt.grid()

st.pyplot(plt.gcf())
plt.close()
