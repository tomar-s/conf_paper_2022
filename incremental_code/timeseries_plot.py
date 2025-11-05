import seaborn as sns
import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_csv("/Users/shivanitomar/Documents/Implementations/confpaper/os-pgsm/incremental_code/datasets/bike-total-rents.csv")
df = df[1700:2200]


# df = df.set_index(['total_rents'])
df['hourly_timestep'] = df.index
print(df.head())
sns.lineplot(x="hourly_timestep", y="total_rents",data=df)
plt.savefig("timeseries.png")
plt.show()