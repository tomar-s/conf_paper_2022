import pandas as pd
import os

runs_directory = "/Users/shivani.tomar1/Documents/Implementations/confpaper/os-pgsm/incremental_code/big_data_runs/trials"
runs_type = ["orig", "PCnew"]
dataset = ["NycBike"]
for run in runs_type:
    df_main = None
    for csv_file in os.listdir(runs_directory):
        if dataset[0] in csv_file:
            if run in csv_file:
                if df_main is None:
                    df_main = pd.read_csv(runs_directory + "/" + csv_file)
                    df_main["run"] = csv_file.split("run")[0]
                else:
                    df = pd.read_csv(runs_directory + "/" + csv_file)
                    df["run"] = csv_file.split("run")[0]
                    df_main = pd.concat([df_main, df])
    df_main.to_csv("df_"+run+".csv", index=False)


df_previous = pd.read_csv("df_Prev.csv")
df_previous = df_previous[df_previous.model_name == "prev_forecaster"]
df_previous["model_name"] = "Prev Forecaster"
df_selected = pd.read_csv("df_Selected.csv")
df_selected = df_selected[df_selected.model_name == "selected_forecaster"]
df_selected["model_name"] = "Selected Forecaster"



df = pd.concat([df_previous, df_selected])
df = df.reset_index()
df.to_csv("/Users/shivani.tomar1/Documents/Implementations/confpaper/os-pgsm/incremental_code/concat_dfs/new_concat_df_RUSSELL.csv", index=False)