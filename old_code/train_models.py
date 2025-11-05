import torch
import numpy as np
import argparse
from tsx.metrics import smape
from datasets.utils import windowing, _apply_window, train_test_split
from experiments import single_models, implemented_datasets, lag_mapping
from os.path import exists
from experiments import load_model, skip_models_composit, comps
from compositors import OS_PGSM, BaseAdaptive
from torch.utils.data import Dataset, DataLoader


def train_model(model, x_train, y_train, x_val, y_val, lag, model_name, ds_name, nr_filters, batch_size, epochs,
                hidden_states, learning_rate, verbose=True):
    save_path = "models/{}/{}_lag{}.pth".format(model_name, ds_name, lag)
    model_instances = []
    model_logs = []
    model_scores = []
    model_bests = []
    for i in range(5):
        try:
            if "lstm" in model_name or "adaptive_mixture" in model_name:
                m = model(lag, batch_size=batch_size, nr_filters=nr_filters, epochs=epochs, ts_length=x_train.shape[-1],
                          hidden_states=hidden_states, learning_rate=learning_rate)
            else:
                m = model(batch_size=batch_size, nr_filters=nr_filters, epochs=epochs, ts_length=x_train.shape[-1],
                          hidden_states=hidden_states, learning_rate=learning_rate)
        except TypeError:
            # TODO: FCN does not accept "hidden_states" variable. Maybe pass configs as dictionary?
            m = model(batch_size=batch_size, nr_filters=nr_filters, epochs=epochs, ts_length=x_train.shape[-1],
                      learning_rate=learning_rate)

        logs, best = m.fit(x_train, y_train, X_val=x_val, y_val=y_val, model_save_path=save_path, verbose=verbose)
        model_instances.append(m)
        model_logs.append(logs)
        model_scores.append(logs["val_mse"][best])
        model_bests.append(best)

    # find model which is nearest to average performance
    model_scores = np.array(model_scores)
    perf_average = np.mean(model_scores)
    rel_scores = np.abs(model_scores - perf_average)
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

        [x_train_small, x_val_small], [y_train_small, y_val_small], X_train, X_test = windowing(X,
                                                                                                train_input_width=lag,
                                                                                                val_input_width=
                                                                                                lag_mapping[str(lag)],
                                                                                                use_torch=True)

        # X_train in mini batches of 100
        loader = iter(DataLoader(X_train, batch_size=100, shuffle=False))
        first_compositor_run = True

        for i in range(0, 5):
            X_train_batch = loader.next()
            x_new_val = X_train_batch[0:95]
            x_new_test = X_train_batch[95:100]

            # single modelstrfwe
            trained_models = []
            for m_name in use_models:
                model_obj = single_models[m_name]
                model = model_obj["obj"]
                nr_filters = model_obj["nr_filters"]
                hidden_states = model_obj["hidden_states"]
                m = train_model(model, x_train_small, y_train_small, x_val_small, y_val_small, lag, m_name, n_ds,
                                nr_filters, batch_size, epochs, hidden_states, lr, verbose=False)
                predictions = np.zeros_like(X_test)
                x = X_test[:lag]
                predictions[:lag] = x
                for x_i in range(lag, len(X_test)):
                    x = X_test[x_i - lag:x_i].unsqueeze(0)
                    predictions[x_i] = np.squeeze(m.predict(x.unsqueeze(0)))
                error = smape(X_test.numpy(), predictions)
                print("model name is", m_name)
                print("smape: ", error)
                if model not in skip_models_composit:
                    trained_models.append(m)


            # composite model: OS_PGSM
            if first_compositor_run is True:
                os_pgsm_compositor = OS_PGSM(trained_models, lag, lag_mapping[str(lag)])
                first_compositor_run = False
            else:
                os_pgsm_compositor.models = trained_models

            for j in range(5):
                os_pgsm_compositor.run(x_new_val, x_new_test, big_lag=lag_mapping[str(lag)], verbose=True)

            # Display ROCs
            print(os_pgsm_compositor.rocs)

            # find the best forecaster and make predictions
            best_model_idx = os_pgsm_compositor.find_best_forecaster(X_test)
            predictions = np.zeros_like(X_test)
            x = X_test[:lag]
            predictions[:lag] = x
            for x_i in range(lag, len(X_test)):
                x = X_test[x_i - lag:x_i].unsqueeze(0)
                predictions[x_i] = np.squeeze(trained_models[best_model_idx].predict(x.unsqueeze(0)))

            # print predictions
            print(predictions)

            # Symmetric mean absolute percentage error
            error = smape(X_test.numpy(), predictions)
            print("smape: ", error)


if __name__ == "__main__":
    main(lag=5)
