import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

# load CSVs
df_online_random = pd.read_csv("/os-pgsm/incremental_code/obsolete/1run_Random_df.csv")
df_online_random = df_online_random[df_online_random.model_name == "random_model"]
df_online_random["model_name"] = "Random forecaster"

df_online_prev = pd.read_csv("/os-pgsm/incremental_code/obsolete/1run_Prev_df.csv")
df_online_prev = df_online_prev[df_online_prev.model_name == "prev_forecaster"]
df_online_prev["model_name"] = "Previous best forecaster"

df_online_selected = pd.read_csv("/os-pgsm/incremental_code/obsolete/1run_Selected_df.csv")
df_online_selected = df_online_selected[df_online_selected.model_name == "selected_forecaster"]
df_online_selected["model_name"] = "Selected Forecaster"


# df_offline_1500 = pd.read_csv("/Users/shivani.tomar1/Documents/Implementations/offline_mode/os-pgsm/code/df_offline_1500.csv")
# df_offline_1500 = df_offline_1500[df_offline_1500.model_name == "os_pgsm"]
# df_offline_1500["iteration"] = df_offline_1500["iteration"]+14
# df_offline_1500 = df_offline_1500.head(131)
#
# df_offline_1500["model_name"] = "Offline OS-PGSM"

# Plot

pal = sns.color_palette("cubehelix", n_colors=1)
# ax = plt.axes([15, 10, 10, 10])

sns.lineplot(x="Iteration", y="SMAPE error", data=df_online_prev, hue="model_name", palette=['r']).set_xlabel("Iteration",fontsize=10)
sns.scatterplot(x="Iteration", y="SMAPE error", data=df_online_prev, hue="model_name", s=150, palette=['r']).set_ylabel("Smape Error",fontsize=10)


sns.lineplot(x="Iteration", y="SMAPE error", data=df_online_random, hue="model_name", palette=['c']).set_xlabel("Iteration",fontsize=10)
sns.scatterplot(x="Iteration", y="SMAPE error", data=df_online_random, hue="model_name", s=150, palette=['c']).set_ylabel("Smape Error",fontsize=10)


ax = sns.lineplot(x="Iteration", y="SMAPE error", data=df_online_selected, hue="model_name", palette=['b']).set_xlabel("Iteration",fontsize=10)
sns.scatterplot(x="Iteration", y="SMAPE error", data=df_online_selected, hue="model_name", s=150, palette=['b']).set_ylabel("Smape Error",fontsize=10)

# sns.lineplot(x="iteration", y="error", data=df_offline_1500, hue="model_name", palette=['g']).tick_params(labelsize=10)
# ax = sns.scatterplot(x="iteration", y="error", data=df_offline_1500, hue="model_name", s=150, palette=['g'])


handles, labels = ax.get_legend_handles_labels()
color_map = {0:"r", 2:"c", 4:"b"}
new_handles = []
new_labels = []
for index, (ha, label) in enumerate(zip(handles,labels)):
    if index in color_map and index%2==0:
        ha.set_linewidth(3)
        ha.set_color(color_map[index])
        new_handles.append(ha)
        new_labels.append(label)

ax.legend(
    new_handles, 
    new_labels,
    bbox_to_anchor=(1.01, 1), loc=2, borderaxespad=0., prop={'size': 10}, markerscale=2,
)

plt.savefig('trial_batch.png')
plt.show()