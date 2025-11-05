import pandas as pd

df = pd.read_csv("/Users/shivani.tomar1/Documents/Implementations/confpaper/os-pgsm/incremental_code/big_data_runs/big_data_concat_dfs/concat_SynTS_order6_df_20runs.csv")

# until 15 iterations

df1 = df[df['Iteration'].isin([1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23,24,25,26,27,28,29,30,31,32])]
# df1["Iteration"] = 15

df1_mean = df1.groupby("model_name")["SMAPE error"].mean()
df1_std = df1.groupby('model_name')['SMAPE error'].std()

df_train = pd.concat([df1_mean, df1_std])
df_train = df_train.reset_index()
df_train.to_csv("/Users/shivani.tomar1/Documents/Implementations/confpaper/os-pgsm/incremental_code/big_data_runs/summary/SynTS_training_70iter.csv", index=False)

df2 = df[df['Iteration'].isin([33,34,35,36,37,38,39,40,41,42,43,44,45,46,47,48,49,50,51,52,53,54,55,56,57,58,59,60,61,62,63,64,65,66,67,68,69,70])]
# df2["Iteration"] = 22

df2_mean = df2.groupby("model_name")["SMAPE error"].mean()
df2_std = df2.groupby('model_name')['SMAPE error'].std()

df_test = pd.concat([df2_mean, df2_std])
df_test = df_test.reset_index()
df_test.to_csv("/Users/shivani.tomar1/Documents/Implementations/confpaper/os-pgsm/incremental_code/big_data_runs/summary/SynTS_testing_70iter.csv", index=False)



# df_mean = df.groupby("model_name")["SMAPE error"].mean()
# df_std = df.groupby('model_name')['SMAPE error'].std()
# df_comb = pd.concat([df_mean, df_std])
# df_comb = df_comb.reset_index()
# df_comb.to_csv("/Users/shivani.tomar1/Documents/Implementations/confpaper/os-pgsm/incremental_code/big_data_runs/summary/summary_SynTS_1 run.csv", index=False)