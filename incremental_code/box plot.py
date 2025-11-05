import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

df = pd.read_csv("/Users/shivani.tomar1/Documents/Implementations/confpaper/os-pgsm/incremental_code/final/concat_dfs_for_datasets/final_concat_Energy_T4_df.csv")
# until 15 iterations

df1 = df[df['Iteration'].isin([1,2,3,4,5,6,7,8,9,10,11,12,13,14,15])]
# df1["Iteration"] = 15

df2 = df[df['Iteration'].isin([16,17,18,19,20,21,22])]
# df2["Iteration"] = 22

# df1 = df1.groupby("model_name")["SMAPE error"].mean()
# df1 = df1.groupby('model_name')['SMAPE error'].std()


sns.set()
fig, axes = plt.subplots(1, 2)
# # sns.set_theme(style="whitegrid")
# # sns.set(rc={'figure.figsize':(25.7,8.27)})
# sns.boxplot(x="Iteration", y="SMAPE error", data=df1, hue="model_name", palette="Paired", ax=axes[0])
# # g.axes.set_ylim(0,1.4)
sns.boxplot(x="model_name", y="SMAPE error",
            palette="Paired", hue="model_name",
            data=df1, width=0.9,  ax=axes[0])
axes[0].set_ylim(0,1.4)
axes[0].set(xticklabels=[])
axes[0].set_xlabel("Average of first 15 iterations", fontsize = 15)
# ax.set(xticklabels=[])
# ax.set_xlabel("Average of first 15 iterations", fontsize = 15)
# ax.set_ylabel("SMAPE", fontsize = 15)


# plt.savefig("/Users/shivani.tomar1/Documents/Implementations/confpaper/os-pgsm/incremental_code/final/plots/1stboxplot_bike_total_rents.png")
# plt.show()

# after 15 iterations



# # sns.set_theme(style="whitegrid")
# # sns.set(rc={'figure.figsize':(25.7,8.27)})
# sns.boxplot(x="Iteration", y="SMAPE error", data=df2, hue="model_name", palette="Paired", ax=axes[1])
# # g.axes.set_ylim(0,1.4)

sns.boxplot(x="model_name", y="SMAPE error",
            palette="Paired", hue="model_name",
            data=df2, width=0.9,  ax=axes[1])
axes[1].set_ylim(0,1.4)
axes[1].set(xticklabels=[])
axes[1].set_xlabel("Average of last 7 iterations", fontsize = 15)
# ax.set(xticklabels=[])
# ax.set_xlabel("Average of last 7 iterations", fontsize = 15)
# ax.set_ylabel("SMAPE", fontsize = 15)
# plt.savefig("/Users/shivani.tomar1/Documents/Implementations/confpaper/os-pgsm/incremental_code/final/plots/2ndboxplot_bike_total_rents.png")
plt.show()




#
# sns.violinplot(data=df, x='team', y='points', ax=axes[0])
# sns.violinplot(data=df, x='team', y='assists', ax=axes[1])