import pandas as pd
import os

runs_directory = "/Users/shivani.tomar1/Documents/Implementations/confpaper/os-pgsm/incremental_code/ensemble/runs_bike_total_rents"
runs_type = ["ensemble", "average"]
dataset = ["bike_total_rents"]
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

# for ensemble

df_ensemble = pd.read_csv("df_ensemble.csv")
df_ensemble = df_ensemble[df_ensemble.model_name == "Ensemble"]
df_ensemble["model_name"] = "ROC Ensemble"

df_average = pd.read_csv("df_average.csv")
df_average = df_average[df_average.model_name == "Average"]
df_average["model_name"] = "Average"


df_mult = pd.concat([df_ensemble, df_average])
df_mult = df_mult.reset_index()
df_mult.to_csv("/Users/shivani.tomar1/Documents/Implementations/confpaper/os-pgsm/incremental_code/ensemble/concat_dfs_ensemble/concat_bike_total_rents.csv", index=False)





# df_previous = pd.read_csv("df_PCnew.csv")
# df_previous = df_previous[df_previous.model_name == "prev_forecaster"]
# df_previous["model_name"] = "Prev Forecaster"
# df_orig = pd.read_csv("df_orig.csv")
# df_orig = df_orig[df_orig.model_name == "selected_forecaster"]
# df_orig["model_name"] = "Selected Forecaster"
#
# # different df for 4 selected forecasters to plot them as markers
#
# # df_selected0 = pd.read_csv("df_Selected.csv")
# # df_selected0 = df_selected0[df_selected0.model_name == "selected_forecaster0"]
# # df_selected0["model_name"] = "Selected_forecaster0"
# # df_selected1 = pd.read_csv("df_Selected.csv")
# # df_selected1 = df_selected1[df_selected1.model_name == "selected_forecaster1"]
# # df_selected1["model_name"] = "Selected_forecaster1"
# # df_selected2 = pd.read_csv("df_Selected.csv")
# # df_selected2 = df_selected2[df_selected2.model_name == "selected_forecaster2"]
# # df_selected2["model_name"] = "Selected_forecaster2"
# # df_selected3 = pd.read_csv("df_Selected.csv")
# # df_selected3 = df_selected3[df_selected3.model_name == "selected_forecaster3"]
# # df_selected3["model_name"] = "Selected_forecaster3"
#
# # df_mult = pd.concat([df_selected0, df_selected1, df_selected2, df_selected3])
# # df_mult = df_mult.reset_index()
# # df_selected0, df_selected1, df_selected2, df_selected3
# df = pd.concat([df_previous,df_orig])
# df = df.reset_index()
# df.to_csv("/Users/shivani.tomar1/Documents/Implementations/confpaper/os-pgsm/incremental_code/concat_dfs_fixed/concat_bike_total_rents_PCnew.csv", index=False)
# # df.to_csv("/Users/shivani.tomar1/Documents/Implementations/confpaper/os-pgsm/incremental_code/concat_dfs_fixed/concat_multForecasters_NASDAQ.csv", index=False)