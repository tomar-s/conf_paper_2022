import timesynth as ts
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np


# np.random.seed(1)

time_sampler = ts.TimeSampler(stop_time=20)
irregular_time_samples = time_sampler.sample_irregular_time(num_points=1000, keep_percentage=50)
regular_time_samples = time_sampler.sample_regular_time(num_points=500)

# First concept - Sinusoidal signals
sinusoid = ts.signals.Sinusoidal(frequency=0.25)
white_noise = ts.noise.GaussianNoise(std=0.3)
timeseries = ts.TimeSeries(sinusoid, noise_generator=white_noise)
sin_samples, sin_signals, sin_errors = timeseries.sample(irregular_time_samples)
df_sin = pd.DataFrame(sin_samples, columns=['samples'])

sin_samples2, sin_signals2, sin_errors2 = timeseries.sample(irregular_time_samples)
df_sin2 = pd.DataFrame(sin_samples2, columns=['samples'])

sin_samples3, sin_signals3, sin_errors3 = timeseries.sample(irregular_time_samples)
df_sin3 = pd.DataFrame(sin_samples3, columns=['samples'])

# Second concept - AutoRegressive signals
ar = ts.signals.AutoRegressive(ar_param=[1.5, -0.75])
ar_timeseries = ts.TimeSeries(signal_generator=ar, noise_generator=white_noise)
ar_samples, ar_signals, ar_errors = ar_timeseries.sample(regular_time_samples)
df_ar = pd.DataFrame(ar_samples, columns=['samples'])

ar_samples2, ar_signals2, ar_errors2 = ar_timeseries.sample(regular_time_samples)
df_ar2 = pd.DataFrame(ar_samples2, columns=['samples'])

ar_samples3, ar_signals3, ar_errors3 = ar_timeseries.sample(regular_time_samples)
df_ar3 = pd.DataFrame(ar_samples3, columns=['samples'])

# Third concept - Gaussian
gp = ts.signals.GaussianProcess(kernel="Exponential")
gp_timeseries = ts.TimeSeries(signal_generator=gp, noise_generator=white_noise)
gp_samples, gp_signals, gp_errors = gp_timeseries.sample(irregular_time_samples)
df_gp = pd.DataFrame(gp_samples, columns=['samples'])

gp_samples2, gp_signals2, gp_errors2 = gp_timeseries.sample(irregular_time_samples)
df_gp2 = pd.DataFrame(gp_samples2, columns=['samples'])

gp_samples3, gp_signals3, gp_errors3 = gp_timeseries.sample(irregular_time_samples)
df_gp3 = pd.DataFrame(gp_samples3, columns=['samples'])

gp_samples4, gp_signals4, gp_errors4 = gp_timeseries.sample(irregular_time_samples)
df_gp4 = pd.DataFrame(gp_samples4, columns=['samples'])

# Fourth concept
mg = ts.signals.MackeyGlass()
noise = ts.noise.GaussianNoise(std=0.1)
mg_series = ts.TimeSeries(signal_generator=mg, noise_generator=noise)
mg_samples, mg_signals, mg_errors = mg_series.sample(irregular_time_samples)
df_mg = pd.DataFrame(mg_samples, columns=['samples'])

mg_samples2, mg_signals2, mg_errors2 = mg_series.sample(irregular_time_samples)
df_mg2 = pd.DataFrame(mg_samples2, columns=['samples'])

mg_samples3, mg_signals3, mg_errors3 = mg_series.sample(irregular_time_samples)
df_mg3 = pd.DataFrame(mg_samples3, columns=['samples'])

mg_samples4, mg_signals4, mg_errors4 = mg_series.sample(irregular_time_samples)
df_mg4 = pd.DataFrame(mg_samples4, columns=['samples'])


# concat_df = pd.concat([df_sin, df_ar, df_gp, df_mg, df_ar2, df_sin2, df_mg2, df_gp2])
concat_df = pd.concat([df_sin, df_ar, df_gp, df_mg , df_ar2, df_sin2, df_mg2, df_gp2, df_mg3, df_sin3, df_gp3, df_ar3, df_gp4, df_mg4 ])
concat_df = concat_df.reset_index(drop=True)
concat_df.to_csv("/Users/shivani.tomar1/Documents/Implementations/confpaper/os-pgsm/incremental_code/datasets/synthetic_ts_order6.csv", index=False)

# plt.plot(regular_time_samples,mg_samples,marker='o', markersize=4)
# plt.plot(regular_time_samples,mg_samples2,marker='s', markersize=4, color='green' )
# plt.xlabel("Time")
# plt.ylabel("Magnitude")
# plt.title("Irregularly sampled sin")
# plt.show()