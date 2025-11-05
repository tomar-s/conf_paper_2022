import torch
import random
import numpy as np
import matplotlib.pyplot as plt
import argparse
import colorcet as cc
import seaborn as sns
import pandas as pd
import time
from tsx.metrics import smape
from datasets.utils import windowing, _apply_window, train_test_split
from experiments import single_models, implemented_datasets, lag_mapping
from os.path import exists
#from experiments import load_model, skip_models_composit, comps
from compositors import OS_PGSM, BaseAdaptive
from torch.utils.data import Dataset, DataLoader


def train_model(model, x_train, y_train, x_val, y_val, lag, model_name, ds_name, verbose=True):
        save_path = "/Users/shivani.tomar1/Documents/Implementations/confpaper/os-pgsm/models/{}/{}_lag{}.pth".format(model_name, ds_name, lag)
        model_instances = []
        model_logs = []
        model_scores = []
        model_bests = []
        for i in range(5):
            logs, best = model.partial_fit(x_train, y_train, X_val=x_val, y_val=y_val, model_save_path=save_path, verbose=verbose)
            model_instances.append(model)
            model_logs.append(logs)
            model_scores.append(logs["val_mse"][best])
            model_bests.append(best)

        # find model which is nearest to average performance
        model_scores = np.array(model_scores)
        perf_average = np.mean(model_scores)
        rel_scores = np.abs(model_scores-perf_average)
        nearest_model_idx = np.argmin(rel_scores)

        logs = model_logs[nearest_model_idx]
        best = model_bests[nearest_model_idx]

        # model_instances[nearest_model_idx].save(save_path)
        return model_instances[nearest_model_idx]


def main(lag):

    use_models = single_models.keys()
    use_ds = implemented_datasets.keys()

    for n_ds in use_ds:
        ds = implemented_datasets[n_ds]
        X = ds["ds"]().torch()

        epochs = ds["epochs"]
        batch_size = ds["batch_size"]
        lr = ds["lr"]
        length = ds["length"]

        #[x_train_small, x_val_small], [y_train_small, y_val_small], X_train, X_test = windowing(X, train_input_width=lag, val_input_width=lag_mapping[str(lag)], use_torch=True)


        for index, seed in enumerate([23, 32, 66, 78, 11, 88, 42, 54, 2, 93, 100, 9001, 4062, 628, 111, 4444, 3000, 90, 7777, 786]):

            models_error_list = []
            start_time_full_run = time.time()
            # 23, 32, 66, 78, 11, 88, 42, 54, 2, 93, 100, 9001, 4062, 628, 111, 4444, 3000, 90, 7777, 786
            # X_train in mini batches of 100
            loader = iter(DataLoader(X, batch_size=100, shuffle=False))
            X_train_batch = loader.next()
            [x_train_small, x_val_small], [y_train_small, y_val_small], X_train = windowing(X_train_batch, train_input_width=lag, val_input_width=lag_mapping[str(lag)], use_torch=True)
            first_compositor_run = True

            # single models
            trained_models = {}
            for m_name in use_models:
                model_obj = single_models[m_name]
                model = model_obj["obj"]
                nr_filters = model_obj["nr_filters"]
                hidden_states = model_obj["hidden_states"]

                try:
                    initial_m = model(batch_size=batch_size, nr_filters=nr_filters, epochs=epochs, ts_length=x_train_small.shape[-1], hidden_states=hidden_states, learning_rate=lr,random_seed=seed)
                except TypeError:
                    # TODO: FCN does not accept "hidden_states" variable. Maybe pass configs as dictionary?
                    initial_m = model(batch_size=batch_size, nr_filters=nr_filters, epochs=epochs, ts_length=x_train_small.shape[-1], learning_rate=lr,random_seed=seed)

                trained_models[m_name] = initial_m

            loader = iter(DataLoader(X, batch_size=100, shuffle=False))
            prev_error_dict = {}
            for itr in range(0, length//100):

                itr = itr + 1
                print("Current iteration is", itr)
                X_train_batch = loader.next()

                #apply windowing function on the mini batch of X_train
                [x_train_small, x_val_small], [y_train_small, y_val_small], X_train = windowing(X_train_batch,
                                                                                                        train_input_width=lag,
                                                                                                        val_input_width=
                                                                                                        lag_mapping[
                                                                                                            str(lag)],
                                                                                                        use_torch=True)


                if itr==1:

                    # incremental learning of single models
                    for m_name, model in trained_models.items():
                        trained_m = train_model(model, x_train_small, y_train_small, x_val_small, y_val_small, lag, m_name, n_ds, verbose=False)
                        trained_models[m_name] = trained_m

                else:


                    # taking out predictions for each trained model to calculate error
                    rem_pred = np.zeros(shape=(12, len(X_train_batch)))
                    # prev_pred = np.zeros(shape=(1,len(X_test)))

                    # if itr != 1:
                    #     for x_j in range(lag, len(X_test)):
                    #         x = X_test[:lag]
                    #         prev_pred[0][:lag] = x
                    #         x = X_test[x_j - lag:x_j].unsqueeze(0)
                    #         prev_pred[0][x_j] = np.squeeze(previous_best_model.predict(x.unsqueeze(0)))
                    #     prev_error = smape(X_test.numpy(), prev_pred[0])

                    curr_error_list = []
                    for i, (m_name, model) in enumerate(trained_models.items()):
                        print(m_name)
                        # for m_name, model in trained_models.items():
                        for x_j in range(lag, len(X_train_batch)):
                            x = X_train_batch[:lag]
                            rem_pred[i][:lag] = x
                            x = X_train_batch[x_j - lag:x_j].unsqueeze(0)
                            rem_pred[i][x_j] = np.squeeze(list(trained_models.values())[i].predict(x.unsqueeze(0)))
                        error = smape(X_train_batch.numpy(), rem_pred[i])
                        curr_error_list.append(error)
                        #error_dict[m_name] = error
                        error_dict = {}
                        error_dict.update({
                            "Iteration": itr,
                            "model_name": m_name,
                            "model": "m"+str(i+1),
                            "error_rate": error,
                            "model_index": -1
                        })
                        models_error_list.append(list(error_dict.values()))


                    curr_best_error_index = np.argmin(curr_error_list)
                    # previous_best_model = list(trained_models.values())[prev_best_error_index]
                    # prev_error = curr_error_list[prev_best_error_index]

                    prev_error_dict[itr]= curr_best_error_index

                    if itr >= 3:
                        prev_forecaster_error_dict = {}
                        prev_forecaster_error_dict.update({
                            "Iteration": itr,
                            "model_name": "prev_forecaster",
                            "model": "m"+str(i+1),
                            "error_rate": curr_error_list[prev_error_dict[itr-1]],
                            "model_index": prev_error_dict[itr-1]
                        })
                        models_error_list.append(list(prev_forecaster_error_dict.values()))

                    # incremental learning of single models
                    for m_name, model in trained_models.items():
                        trained_m = train_model(model, x_train_small, y_train_small, x_val_small, y_val_small, lag,
                                                m_name, n_ds, verbose=False)
                        trained_models[m_name] = trained_m

            # Create pandas dataframe and plot
            df = pd.DataFrame(models_error_list, columns=["Iteration", "model_name", "model_no", "SMAPE error", "model_index"])
            df.head(5)
            df.to_csv("/Users/shivani.tomar1/Documents/Implementations/confpaper/os-pgsm/incremental_code/big_data_runs/runs_synthetic_ts_order6/"+str(index)+"run"+str(n_ds)+"_PCnew_batch100.csv", index=False)

            print("Time taken by 1run of all iterations")
            print("--- %s seconds ---" % (time.time() - start_time_full_run))

    # http://man.hubwiz.com/docset/Seaborn.docset/Contents/Resources/Documents/tutorial/color_palettes.html

    # plt.axes([3, 2, 2, 2])
    # sns.color_palette("hls", 8)
    # sns.color_palette("cubehelix", n_colors=13)
    # sns.color_palette(cc.glasbey, n_colors=13)
    # sns.scatterplot(x="Iteration", y="SMAPE error", data=df, hue="model_name", s = 150, palette=sns.color_palette(cc.glasbey, n_colors=13))
    # plt.legend(bbox_to_anchor=(1.01, 1), loc=2, borderaxespad=0., prop={'size': 10}, markerscale=2)
    # plt.savefig('prev_best_model_comparison_error_plot_25itr.png')
    # plt.show()


if __name__ == "__main__":
    main(lag=5)

