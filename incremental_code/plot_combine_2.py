import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

df = pd.read_csv("/Users/shivani.tomar1/Documents/Implementations/confpaper/os-pgsm/incremental_code/big_data_runs/big_data_concat_dfs/concat_SynTS_order6_df_20runs.csv")
# df_mult = pd.read_csv("/Users/shivani.tomar1/Documents/Implementations/confpaper/os-pgsm/incremental_code/concat_dfs_fixed/concat_multForecasters_AbnormalHeartbeat.csv")
# df_offline_1500 = pd.read_csv("/Users/shivani.tomar1/Documents/Implementations/confpaper/os-pgsm/incremental_code/df_offline_1.csv")
# df_offline_1500 = df_offline_1500[df_offline_1500.model_name == "os_pgsm"]
# df_offline_1500["iteration"] = df_offline_1500["iteration"]+14
# df_offline_1500 = df_offline_1500.head(131)
#
# df_offline_1500["model_name"] = "Offline OS-PGSM"





sns.set(font_scale=1.0)
# pal = sns.color_palette("cubehelix", n_colors=4)

ax = sns.relplot(x="Iteration", y="SMAPE error", data=df, hue="model_name", style="model_name", kind="line", height=8.27, aspect=11.7/8.27)
# ax= sns.scatterplot(x="Iteration", y="SMAPE error", data=df_mult, hue="model_name", s=100, palette=pal)
plt.ylim(0, 1.5)
# plt.axvline(10, color='red')
# plt.axvline(5, color='red')
# plt.text(10, 1.0, "Concept change", horizontalalignment='left', size='small', color='black')
leg = ax._legend
leg.set_bbox_to_anchor([0.6,0.9])
leg._loc = 2
plt.title("Synthetic Time Series with Concept Drift")
ax.set_axis_labels(x_var="Iteration", y_var="SMAPE Error")
plt.savefig("/Users/shivani.tomar1/Documents/Implementations/confpaper/os-pgsm/incremental_code/big_data_runs/big_data_plots/SynTS_order6_lineplot_20runs.png")
plt.show()



