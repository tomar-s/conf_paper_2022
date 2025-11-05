import pandas as pd
import os



runs_directory = "/Users/shivani.tomar1/Documents/Implementations/confpaper/os-pgsm/incremental_code/big_data_runs/runs_synthetic_ts_order6"
runs_type = ["offline", "orig", "PCnew"]
# "random","offline", PCnew
# "offline"
for run in runs_type:
    df_main = None
    for csv_file in os.listdir(runs_directory):
        if run in csv_file:
            if df_main is None:
                df_main = pd.read_csv(runs_directory + "/" + csv_file)
                df_main["run"] = csv_file.split("run")[0]
            else:
                df = pd.read_csv(runs_directory + "/" + csv_file)
                df["run"] = csv_file.split("run")[0]
                df_main = pd.concat([df_main, df])
    df_main.to_csv("df_"+run+".csv", index=False)


df_previous = pd.read_csv("df_PCnew.csv")
df_previous = df_previous[df_previous.model_name == "prev_forecaster"]
df_previous["model_name"] = "Prev Best"
df_selected = pd.read_csv("df_orig.csv")
df_selected = df_selected[df_selected.model_name == "selected_forecaster"]
df_selected["model_name"] = "PS-PGSM"
# df_random = pd.read_csv("df_random.csv")
# df_random = df_random[df_random.model_name == "random_model"]
# df_random["model_name"] = "Random"
df_offline = pd.read_csv("df_offline.csv")
df_offline = df_offline[df_offline.model_name == "os_pgsm"]
df_offline["model_name"] = "Offline"


df = pd.concat([df_offline, df_selected,df_previous])
# df_random,df_offline, df_previous
# df_offline
df = df.reset_index()
df.to_csv("/Users/shivani.tomar1/Documents/Implementations/confpaper/os-pgsm/incremental_code/big_data_runs/big_data_concat_dfs/concat_SynTS_order6_df_20runs.csv", index=False)