import torch
import random
import json
import math
from tsx.distances import dtw
from explain import plot_viz_rocs, viz_rocs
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


def plot_compositor_selection_cc( X_test, comp1, offset=0, lag=5, best=11, name="compositor_selection_cc"):
    # res = get_comp_cc(seed=seed, lag=lag)
    # comp1 = res['comp']
    # X_test = res['X_test']
    # X_val = res['X_val']
    # lag = res['lag']

    x_input = X_test[offset:offset + lag].unsqueeze(0).unsqueeze(0).float()
    y_output = X_test[offset + lag]

    # Plot shows: Why was which model chosen to predict point x
    best_forecaster, r = comp1.find_best_forecaster(x_input, return_closest_roc=True)
    best_prediction = None

    for i in range(len(comp1.models)):
        prediction = comp1.models[i].predict(x_input)
        l = smape(np.concatenate([np.squeeze(x_input), np.expand_dims(prediction, 0)]),
                  np.concatenate([np.squeeze(x_input), np.expand_dims(y_output.numpy(), 0)]))
        if i == best_forecaster:
            best_prediction = np.squeeze(prediction)
            print("best forecaster ({}):".format(i), l)
        elif i == 5:
            second_best = np.squeeze(prediction)
            print("model {}:".format(i), l)
        else:
            print("model {}:".format(i), l)

    x = np.squeeze(x_input)
    fig = plt.figure(figsize=(10, 3))
    ax1 = fig.add_subplot(1, 2, 1)
    ax1.plot(offset + np.arange(len(x)), x, "k")
    ax1.plot(offset + np.array([len(x) - 1, len(x)]), [x[-1], y_output], "g-.", label="Ground truth")
    ax1.plot(offset + np.array([len(x) - 1, len(x)]), [x[-1], best_prediction], "r--", label="Prediction_C1")
    # ax1.plot(offset + np.array([len(x) - 1, len(x)]), [x[-1], second_best], "b--", label="Prediction_C5")
    ax1.legend()
    ax1.set_title("Prediction using model $C_{" + str(best) + "}$ and ground truth")
    ax1.set_ylabel("$y$")
    ax1.set_xlabel("$t$")

    ax2 = fig.add_subplot(1, 2, 2)
    ax2.plot(r)
    ax2.get_xaxis().set_ticks(np.arange(len(r)))
    ax2.set_title("Closest time-series in ROC of $C_{" + str(best) + "}$")
    ax2.set_ylabel("$y$")
    ax2.set_xlabel("$t$")

    fig.tight_layout()
    fig.savefig("/Users/shivani.tomar1/Documents/Implementations/confpaper/os-pgsm/plots/{}.pdf".format(name))
    plt.close(fig)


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


        for index, seed in enumerate([23, 32, 66, 78, 11, 88, 42, 54, 2, 93, 100, 9001, 4062, 628, 111, 4444, 3000, 90, 7777, 786]):

            start_time_full_run = time.time()
            models_error_list = []
            # 23, 32, 66, 78, 11, 88, 42, 54, 2, 93, 100, 9001, 4062, 628, 111, 4444, 3000, 90, 7777, 786

            #[x_train_small, x_val_small], [y_train_small, y_val_small], X_train, X_test = windowing(X, train_input_width=lag, val_input_width=lag_mapping[str(lag)], use_torch=True)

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
                    initial_m = model(batch_size=batch_size, nr_filters=nr_filters, epochs=epochs, ts_length=x_train_small.shape[-1], hidden_states=hidden_states, learning_rate=lr, random_seed=seed)
                except TypeError:
                    # TODO: FCN does not accept "hidden_states" variable. Maybe pass configs as dictionary?
                    initial_m = model(batch_size=batch_size, nr_filters=nr_filters, epochs=epochs, ts_length=x_train_small.shape[-1], learning_rate=lr, random_seed=seed)

                trained_models[m_name] = initial_m

            loader = iter(DataLoader(X, batch_size=100, shuffle=False))
            error_list = []
            for itr in range(0, length//100):
                # length//2000

                itr = itr + 1
                print("Current iteration is", itr)

                X_train_batch = loader.next()

                x_new_val = X_train_batch

                # x_new_val = X_train_batch[0:100]
                # x_new_test = X_train_batch[100:110]

                #apply windowing function on the mini batch of X_train
                [x_train_small, x_val_small], [y_train_small, y_val_small], X_train = windowing(X_train_batch,
                                                                                                        train_input_width=lag,
                                                                                                        val_input_width=
                                                                                                        lag_mapping[
                                                                                                            str(lag)],
                                                                                                        use_torch=True)


                if itr==1:

                    # incremental learning of single models for 1st iteration
                    for m_name, model in trained_models.items():
                        trained_m = train_model(model, x_train_small, y_train_small, x_val_small, y_val_small, lag, m_name,
                                                n_ds, verbose=False)
                        trained_models[m_name] = trained_m

                else:

                    # composite model: OS_PGSM
                    if first_compositor_run is True:
                        os_pgsm_compositor = OS_PGSM(list(trained_models.values()), lag, lag_mapping[str(lag)])
                        first_compositor_run = False
                    else:
                        os_pgsm_compositor.models = list(trained_models.values())

                    start_time_roc = time.time()
                    # for j in range(5):
                    #     os_pgsm_compositor.run(x_new_val,10 , big_lag=lag_mapping[str(lag)], verbose=True)

                    os_pgsm_compositor.run(x_new_val, 10, big_lag=lag_mapping[str(lag)], verbose=True)
                    print("Time taken by ROC Block")
                    print("--- %s seconds ---" % (time.time() - start_time_roc))

                    # Display calculated ROCs
                    # print(os_pgsm_compositor.rocs)
                    # viz_rocs(os_pgsm_compositor, subset_indices=[ 0, 1, 2, 3, 4, 5, 7],name="ROC_to_verify" + str(itr) + "iteration")








                    # # find a random model from the pool
                    # models_list = list(trained_models.values())
                    # rand_idx = random.randrange(len(models_list))
                    #
                    # predictions = np.zeros_like(X_train_batch)
                    # x = X_train_batch[:lag]
                    # predictions[:lag] = x
                    # for x_i in range(lag, len(X_train_batch)):
                    #     x = X_train_batch[x_i - lag:x_i].unsqueeze(0)
                    #     predictions[x_i] = np.squeeze(list(trained_models.values())[rand_idx].predict(x.unsqueeze(0)))
                    #
                    # # print predictions
                    # # print(predictions)
                    #
                    # # Symmetric mean absolute percentage error
                    # random_model_error = smape(X_train_batch.numpy(), predictions)
                    # error_list.append(random_model_error)





                    # taking out predictions for each trained model to calculate error
                    rem_pred = np.zeros(shape=(12, len(X_train_batch)))
                    prev_error_list = []

                    start_time_rem_pred = time.time()
                    for i, (m_name, model) in enumerate(trained_models.items()):

                        print(m_name)
                        # for m_name, model in trained_models.items():
                        for x_j in range(lag, len(X_train_batch)):
                            x = X_train_batch[:lag]
                            rem_pred[i][:lag] = x
                            x = X_train_batch[x_j - lag:x_j].unsqueeze(0)
                            rem_pred[i][x_j] = np.squeeze(list(trained_models.values())[i].predict(x.unsqueeze(0)))
                        error = smape(X_train_batch.numpy(), rem_pred[i])
                        prev_error_list.append(error)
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

                    print("Time taken by Remaining Predictions block")
                    print("--- %s seconds ---" % (time.time() - start_time_rem_pred))

                    # find the best forecaster to make predictions
                    best_model_idx = os_pgsm_compositor.find_best_forecaster(X_train_batch)
                    print("The best model index is ", best_model_idx)


                    # plot_compositor_selection_cc(X_train_batch, os_pgsm_compositor, offset=70, best=best_model_idx, name="fig_2_compositor_cc_trial")  # Figure 2

                    if best_model_idx == -1:
                        best_model_idx = np.argmin(prev_error_list)

                    predictions = np.zeros_like(X_train_batch)
                    x = X_train_batch[:lag]
                    predictions[:lag] = x
                    for x_i in range(lag, len(X_train_batch)):
                        x = X_train_batch[x_i - lag:x_i].unsqueeze(0)
                        predictions[x_i] = np.squeeze(
                            list(trained_models.values())[best_model_idx].predict(x.unsqueeze(0)))

                    # print predictions
                    # print(predictions)

                    # Symmetric mean absolute percentage error
                    best_forecaster_error = smape(X_train_batch.numpy(), predictions)
                    error_list.append(best_forecaster_error)

                    print("smape for chosen forecaster: ", best_forecaster_error)

                    best_forecaster_error_dict = {}
                    best_forecaster_error_dict.update({
                        "Iteration": itr,
                        "model_name": "selected_forecaster",
                        "model": "m"+str(i+1),
                        "error_rate": best_forecaster_error,
                        "model_index": best_model_idx

                    })
                    models_error_list.append(list(best_forecaster_error_dict.values()))

                    # random_model_error_dict = {}
                    # random_model_error_dict.update({
                    #     "Iteration": itr,
                    #     "model_name": "random_model",
                    #     "model": "m" + str(i + 1),
                    #     "error_rate": random_model_error,
                    #     "model_index": rand_idx
                    #
                    # })
                    # models_error_list.append(list(random_model_error_dict.values()))

                    # incremental learning of single models

                    start_time_inc_train = time.time()
                    for m_name, model in trained_models.items():
                        trained_m = train_model(model, x_train_small, y_train_small, x_val_small, y_val_small, lag, m_name,
                                                n_ds, verbose=False)
                        trained_models[m_name] = trained_m

                    print("Time taken by incremental training block")
                    print("--- %s seconds ---" % (time.time() - start_time_inc_train))

            # viz_rocs(os_pgsm_compositor, subset_indices=[0,1,4,5,9,10,11], name="Roc_bikeRental")

            # Create pandas dataframe and plot
            df = pd.DataFrame(models_error_list, columns=["Iteration", "model_name", "model_no", "SMAPE error","model_index" ])
            df.head(5)
            df.to_csv("/Users/shivani.tomar1/Documents/Implementations/confpaper/os-pgsm/incremental_code/big_data_runs/runs_synthetic_ts_order6/"+str(index)+"run"+str(n_ds)+"_orig_batch100.csv", index = False)
            # df.to_csv("/Users/shivani.tomar1/Documents/Implementations/confpaper/os-pgsm/incremental_code/" + str(index) + "run" + str(n_ds) + "_orig.csv", index=False)

            print("Time taken by 1run of all iterations")
            print("--- %s seconds ---" % (time.time() - start_time_full_run))
    # http://man.hubwiz.com/docset/Seaborn.docset/Contents/Resources/Documents/tutorial/color_palettes.html

    # # plt.axes([3, 2, 2, 2])
    # sns.color_palette("hls", 8)
    # sns.color_palette("cubehelix", n_colors=13)
    # sns.color_palette(cc.glasbey, n_colors=13)
    # sns.scatterplot(x="Iteration", y="SMAPE error", data=df, hue="model_name", s = 150, palette=sns.color_palette(cc.glasbey, n_colors=13))
    # plt.legend(bbox_to_anchor=(1.01, 1), loc=2, borderaxespad=0., prop={'size': 10}, markerscale=2)
    # plt.savefig('new_approach.png')
    # plt.show()


if __name__ == "__main__":
    main(lag=5)

