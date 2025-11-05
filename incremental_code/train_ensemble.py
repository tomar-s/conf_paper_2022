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
from tsx.metrics import smape
from datasets.utils import windowing, _apply_window, train_test_split
from experiments import single_models, implemented_datasets, lag_mapping
from os.path import exists
#from experiments import load_model, skip_models_composit, comps
from compositors import OS_PGSM, BaseAdaptive
from torch.utils.data import Dataset, DataLoader


def plot_compositor_selection_cc( X_test, comp1, offset=0, lag=5, best=11, name="compositor_selection_cc"):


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

        for idx, seed in enumerate([23, 32, 66, 78, 11, 88, 42, 54, 2, 93]):
            models_error_list = []
            # 23, 32, 66, 78, 11, 88, 42, 54, 2, 93, 100, 9001, 4062, 628, 111, 4444, 3000, 90, 7777, 786

            #[x_train_small, x_val_small], [y_train_small, y_val_small], X_train, X_test = windowing(X, train_input_width=lag, val_input_width=lag_mapping[str(lag)], use_torch=True)

            # X_train in mini batches of 100
            loader = iter(DataLoader(X, batch_size=110, shuffle=False))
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

            error_list = []
            for itr in range(0, length//110):
                # length//110

                itr = itr + 1
                print("Current iteration is", itr)
                X_train_batch = loader.next()

                x_new_val = X_train_batch[0:100]
                x_new_test = X_train_batch[100:110]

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
                    # if first_compositor_run is True:
                    #     os_pgsm_compositor = OS_PGSM(list(trained_models.values()), lag, lag_mapping[str(lag)])
                    #     first_compositor_run = False
                    # else:
                    #     os_pgsm_compositor.models = list(trained_models.values())
                    #
                    # for j in range(5):
                    #     os_pgsm_compositor.run(x_new_val, x_new_test, big_lag=lag_mapping[str(lag)], verbose=True)


                    # Display calculated ROCs
                    # print(os_pgsm_compositor.rocs)
                    # viz_rocs(os_pgsm_compositor, subset_indices=[ 0, 1, 2, 3, 4, 5, 7],name="ROC_to_verify" + str(itr) + "iteration")


                    # taking out predictions for each trained model to calculate error
                    rem_pred = np.zeros(shape=(12, len(X_train_batch)))
                    prev_error_list = []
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

                    # Taking final prediction as the weighted sum of predictions from all models with ROCs
                    # model_distances={}
                    #
                    # for index, roc in enumerate(os_pgsm_compositor.rocs):
                    #
                    #     if roc:
                    #         x = X_train_batch.squeeze()
                    #         min_distance = []
                    #         for r in roc:
                    #             distance = dtw(r, x)
                    #             min_distance.append(distance)
                    #
                    #         d = min(min_distance)
                    #         model_distances[index]=d

                    model_weights = {}
                    for id in range(12):
                        model_weights[id] = 1/12
                    # for index,dist in model_distances.items():
                    #     weight = dist/sum(list(model_distances.values()))
                    #     model_weights[index] = weight

                    y = np.zeros(shape=(1, len(X_train_batch)))
                    for index,weights in model_weights.items():
                        y += weights*rem_pred[index]

                    # ensemble_error = smape(X_train_batch.numpy(), y)
                    avg_error = smape(X_train_batch.numpy(), y)
                    # plot_compositor_selection_cc(X_train_batch, os_pgsm_compositor, offset=70, best=best_model_idx, name="fig_2_compositor_cc_trial")  # Figure 2


                    # Symmetric mean absolute percentage error

                    error_list.append(avg_error)

                    print("smape for average of forecasters: ", avg_error)

                    best_forecaster_error_dict = {}
                    best_forecaster_error_dict.update({
                        "Iteration": itr,
                        "model_name": "Average",
                        "model": "m"+str(i+1),
                        "error_rate": avg_error,
                        "model_index": "None"

                    })
                    models_error_list.append(list(best_forecaster_error_dict.values()))

                    # incremental learning of single models
                    for m_name, model in trained_models.items():
                        trained_m = train_model(model, x_train_small, y_train_small, x_val_small, y_val_small, lag, m_name,
                                                n_ds, verbose=False)
                        trained_models[m_name] = trained_m

            # viz_rocs(os_pgsm_compositor, subset_indices=[0,1,4,5,9,10,11], name="Roc_bikeRental")

            # Create pandas dataframe and plot
            df = pd.DataFrame(models_error_list, columns=["Iteration", "model_name", "model_no", "SMAPE error","model_index" ])
            df.head(5)
            df.to_csv("/Users/shivani.tomar1/Documents/Implementations/confpaper/os-pgsm/incremental_code/ensemble/runs_"+str(n_ds)+"/"+str(idx)+"run"+str(n_ds)+"_average.csv", index = False)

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

