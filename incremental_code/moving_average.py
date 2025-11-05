import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns


df = pd.read_csv("/Users/shivani.tomar1/Documents/Implementations/confpaper/os-pgsm/incremental_code/big_data_runs/big_data_concat_dfs/concat_NycBike_df_batch100_10runs80k.csv")
df_prev_best = df[df.model_name == "Prev Best"]
df_orig = df[df.model_name == "PS-PGSM"]

df_prev_best = df_prev_best.drop(['index', 'Iteration', 'model_name','model_no', 'model_index','run'], axis=1)
df_orig = df_orig.drop(['index', 'Iteration', 'model_name','model_no', 'model_index','run'], axis=1)

df[ '100itr_rolling_avg_PrevBest' ] = df_prev_best.rolling(100).mean()
df[ '100itr_rolling_avg_PS-PGSM' ] = df_orig.rolling(100).mean()




sns.set(font_scale=1.0)


# ax = sns.relplot(x="Iteration", y="SMAPE error", data=df, hue="model_name", style="model_name", kind="line", height=8.27, aspect=11.7/8.27)
ax = sns.lineplot( x = 'Iteration',
             y = '100itr_rolling_avg_PrevBest',
             data = df,
             label = 'Prev Best',color='red')
ax = sns.lineplot( x = 'Iteration',
             y = '100itr_rolling_avg_PS-PGSM',
             data = df,
             label = 'PS-PGSM',color='green')

plt.ylim(0.2, 1.2)



# leg = ax._legend
# leg.set_bbox_to_anchor([0.6,0.8])
# leg._loc = 2
plt.title("NYC Bike")
ax.set(xlabel='Iteration', ylabel='SMAPE Error')
# ax.set_axis_labels(x_var="Iteration", y_var="SMAPE Error")
plt.savefig("/Users/shivani.tomar1/Documents/Implementations/confpaper/os-pgsm/incremental_code/big_data_runs/big_data_plots/MovingAverage_NYCBike_correct_scale.png")
plt.show()