#%% md
# # This is a sample Jupyter Notebook
#
# Below is an example of a code cell.
# Put your cursor into the cell and press Shift+Enter to execute it and select the next one, or click 'Run Cell' button.
#
# Press Double Shift to search everywhere for classes, files, tool windows, actions, and settings.
#
# To learn more about Jupyter Notebooks in PyCharm, see [help](https://www.jetbrains.com/help/pycharm/ipython-notebook-support.html).
# For an overview of PyCharm, go to Help -> Learn IDE features or refer to [our documentation](https://www.jetbrains.com/help/pycharm/getting-started.html).
#%%
from dotenv import load_dotenv
load_dotenv()

import time
import argparse
import glob
import re
import json
import pandas as pd
import numpy as np
import os
import warnings
warnings.filterwarnings("ignore", category=DeprecationWarning)
warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)

# --- Equivalent PyTorch de :
# from keras.callbacks import EarlyStopping, History, Callback
# from keras.models import load_model
# NOTE : EarlyStopping, Callback et History sont maintenant definis dans
# model.py (History.history se comporte comme l'objet Keras d'origine),
# et MetricsLogger y est deja integree (plus besoin de la redefinir ici).
from data_preprocessing import preprocess_lstm_input, compute_pdr_rolling
from model import (
    build_lstm_model, build_gru_model, build_rnn_model,
    predict_and_retrain, automatic_train, rmse, plot_losses,
    EarlyStopping, MetricsLogger,
    save_model_torch, load_model_torch,
)

#%%
TIMESTEPS = 10
FEATURES = 6
EPOCHS = 100  # number of epochs to train the model (early stopping set at 5)
SAMPLES = 20000  # number of samples to generate when testing
TRAIN_RATIO = 0.4  # ratio of samples to use for training
BATCH_SIZE = 32  # batch size for training, e.g. what is the number of samples to use for each epoch
VALIDATION_SPLIT = 0.15
TX_INTERVAL_MS = 20  # in ms, 50 packets per second
PDR_WINDOW = 10  # in seconds
TARGET_COLS = ['latency_ms', 'pdr']
MODEL_DIR = "models"
NAN = "NaN"
MIN_LAT, MAX_LAT = 43.554669, 43.568290
MIN_LON, MAX_LON = 1.463952, 1.472176

# Extension des fichiers modele : ".keras" -> ".pt" (PyTorch ne serialise
# que les poids, pas l'architecture - voir save_model_torch/load_model_torch
# dans model.py).
MODEL_EXT = ".pt"


#%%
# Ensure the models directory exists
if not os.path.exists(MODEL_DIR):
    os.makedirs(MODEL_DIR)


def find_files_with_string(directory, search_string):
    all_files = os.listdir(directory)  # Get all files and directories
    matching_files = [f for f in all_files if search_string in f]  # Filter files
    return matching_files


def get_latest_model(model_type, rat):
    """
    Finds the most recent model file based on the RAT type.
    :param type: Model type ('lstm', 'gru', 'rnn').
    :param rat: RAT type ('pc5' or 'dsrc').
    :return: Path to the most recent model file.
    """
    model_files = glob.glob(os.path.join(MODEL_DIR, model_type + "_" + rat + "_" + "*" + MODEL_EXT))
    model_files_with_time = []
    regex = re.compile(rf"{model_type}_{rat}_(\d+)\{MODEL_EXT}")
    for file in model_files:
        match = regex.search(os.path.basename(file))
        if match:
            model_files_with_time.append((file, int(match.group(1))))
    if not model_files_with_time:
        print("No existing models found.")
        return None
    # Sort by extracted timecode (newest first)
    latest_model = max(model_files_with_time, key=lambda x: x[1])[0]
    print("Found a model:", latest_model)
    return latest_model


#%%

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="LSTM Model Training and Prediction")
    parser.add_argument('--npz', type=str, help="Path to the archive containing processed training and new data")
    parser.add_argument('--data', type=str, help="Path to the folder for training data log files")
    parser.add_argument('--new_data', type=str, help="Path to the folder for the new data log file")
    parser.add_argument('--rat', type=str, required=True, choices=['5g', 'pc5', 'dsrc'], help="RAT type (5g, pc5 or dsrc)")
    parser.add_argument("--load", type=str, help="Path to load the model, or empty for most recent, or 'none' to train a new one")
    parser.add_argument("--epochs", type=int, help="Number of epochs to train the model")
    parser.add_argument("--model", type=str, required=True, choices=['lstm', 'gru', 'rnn'], help="Type of model to use (lstm, gru, rnn.)")
    args = parser.parse_args()

    # Set constants
    PATH = args.data
    PATH_NEW = args.new_data
    RAT = args.rat
    MODEL_TYPE = args.model
    DATA_NPZ = args.npz
    if args.epochs:
        EPOCHS = int(args.epochs)
    if PATH:
        if not os.path.exists(PATH):
            raise ValueError(f"!!! Log file not found. {PATH}")

    if RAT == "pc5":
        FEATURES = 4
        if PATH:
            files = find_files_with_string(PATH, "trim_pc5")
            new_file = find_files_with_string(PATH_NEW, "trim_pc5")[0]
    elif RAT == "dsrc":
        FEATURES = 6
        if PATH:
            files = find_files_with_string(PATH, "trim_dsrc")
            new_file = find_files_with_string(PATH_NEW, "trim_dsrc")[0]
    elif RAT == "5g":
        FEATURES = 6
        TX_INTERVAL_MS = 50
        if PATH:
            files = find_files_with_string(PATH, "trim_5g")
            new_file = find_files_with_string(PATH_NEW, "trim_5g")[0]
    else:
        raise ValueError("Invalid RAT type. Must be '5g', 'pc5' or 'dsrc'.")

    if args.load == "none":
        MODEL_PATH = None
        LOAD = False
    elif args.load:
        MODEL_PATH = os.path.join(MODEL_DIR, os.path.basename(args.load))
        LOAD = True
    else:
        part_lstm = get_latest_model("lstm", RAT)
        part_gru = get_latest_model("gru", RAT)
        part_rnn = get_latest_model("rnn", RAT)
        if part_lstm and part_gru and part_rnn:
            MODEL_PATH = part_lstm
            LOAD = True
        else:
            MODEL_PATH = None
            LOAD = False

    # Import data from log file
    if PATH and not DATA_NPZ:
        dfs = []
        for file in files:
            print(f"___ Processing file: {file}")
            df_part = pd.read_csv(os.path.join(PATH, file))
            # Fill NaN values in latitude/longitude (interpolate or forward-fill)
            df_part["tx_latitude"] = df_part["tx_latitude"].interpolate().bfill()
            df_part["tx_longitude"] = df_part["tx_longitude"].interpolate().bfill()
            # Compute PDR and add it to dataframe
            print("___ Time to compute PDR...")
            df_part = compute_pdr_rolling(df_part, "tx_timestamp_ms", PDR_WINDOW, TX_INTERVAL_MS)
            dfs.append(df_part)

        # Add to main dataframe
        df = pd.concat(dfs, ignore_index=True)

        print(f"___ Processing file: {new_file}")
        df_new = pd.read_csv(os.path.join(PATH_NEW, new_file))
        # Fill NaN values in latitude/longitude (interpolate or forward-fill)
        df_new["tx_latitude"] = df_new["tx_latitude"].interpolate().bfill()
        df_new["tx_longitude"] = df_new["tx_longitude"].interpolate().bfill()
        # Compute PDR and add it to dataframe
        print("___ Time to compute PDR...")
        compute_pdr_rolling(df_new, "tx_timestamp_ms", PDR_WINDOW, TX_INTERVAL_MS)

    # Load or preprocess data
    if DATA_NPZ and os.path.exists(DATA_NPZ):
        # Load preprocessed data
        data = np.load(DATA_NPZ)
        X_train = data["x_train"]
        y_train = data["y_train"]
        X_new_data = data["x_new_data"]
        y_new_data = data["y_new_data"]
        print("Preprocessed data loaded!")

    else:
        print("___ Starting data preprocessing.")
        print("______ Training set.")
        (X_train, y_train, scalers) = preprocess_lstm_input(df, new=True, rat=RAT, target_cols=TARGET_COLS, seq_length=TIMESTEPS)
        print("______ New set.")
        (X_new_data, y_new_data, scalers) = preprocess_lstm_input(df_new, new=True, rat=RAT, target_cols=TARGET_COLS, seq_length=TIMESTEPS)
        print("___ Preprocessing complete.")
        # Save preprocessed data
        np.savez_compressed(RAT + "_lstm_data.npz",
                             x_train=X_train, y_train=y_train,
                             x_new_data=X_new_data, y_new_data=y_new_data)
        print("Preprocessed data saved! " + RAT + "_lstm_data.npz")

    # Load existing model or train new one
    # Check for consistency of arguments
    if LOAD and os.path.exists(MODEL_PATH):
        if not MODEL_PATH.__contains__(MODEL_TYPE):
            raise ValueError("!!! Model file and model type do not match.")

        # Load existing model
        # equivalent de : load_model(part_lstm, custom_objects={'rmse': rmse})
        # -> PyTorch ne serialise pas l'architecture : on la reconstruit avec
        # build_*_model AVANT de charger les poids. Pas de "custom_objects"
        # necessaire (specifique a Keras) : on ne serialise que les poids.
        print("___ Loading existing model: " + MODEL_PATH)
        model_lstm = load_model_torch(build_lstm_model, TIMESTEPS, FEATURES, part_lstm)
        model_gru = load_model_torch(build_gru_model, TIMESTEPS, FEATURES, part_gru)
        model_rnn = load_model_torch(build_rnn_model, TIMESTEPS, FEATURES, part_rnn)
        with open("lstm_" + RAT + "_training_history.json", "r") as f:
            history_lstm = json.load(f)
        with open("gru_" + RAT + "_training_history.json", "r") as f:
            history_gru = json.load(f)
        with open("rnn_" + RAT + "_training_history.json", "r") as f:
            history_rnn = json.load(f)
        if model_lstm and history_lstm:
            print("___ Model loaded successfully: " + part_lstm)
        if model_gru and history_gru:
            print("___ Model loaded successfully: " + part_gru)
        if model_rnn and history_rnn:
            print("___ Model loaded successfully: " + part_rnn)

    else:
        # Train new model
        if not LOAD:
            print("___ No model selected. Building...")
        elif not os.path.exists(MODEL_PATH):
            print("___ No model found. Building...")

        model_lstm = build_lstm_model(TIMESTEPS, FEATURES)
        model_gru = build_gru_model(TIMESTEPS, FEATURES)
        model_rnn = build_rnn_model(TIMESTEPS, FEATURES)
        # model.summary() n'existe pas en PyTorch -> print(model_lstm) donne
        # un resume de l'architecture si besoin.
        # equivalent de :
        # EarlyStopping(monitor='loss', patience=5, restore_best_weights=True)
        # Une SEULE instance reutilisee pour les 3 modeles (comme l'original) :
        # EarlyStopping.on_train_begin() reinitialise son etat a chaque appel
        # de .fit(), donc pas de contamination entre les 3 entrainements
        # successifs (verifie par test).
        early_stopping = EarlyStopping(monitor='loss', patience=5,
                                        restore_best_weights=True)

        print("___ Initial training...")
        print("______ LSTM")
        metrics_logger = MetricsLogger("lstm", RAT)
        history_lstm = model_lstm.fit(X_train, y_train, epochs=EPOCHS, batch_size=BATCH_SIZE,
                                       callbacks=[metrics_logger, early_stopping],
                                       validation_split=VALIDATION_SPLIT, verbose=1)
        save_path = os.path.join(MODEL_DIR, "lstm_" + RAT + "_" + str(int(time.time())) + MODEL_EXT)
        save_model_torch(model_lstm, save_path)
        print(f"______ Model saved to {save_path}")

        print("______ GRU")
        metrics_logger = MetricsLogger("gru", RAT)
        history_gru = model_gru.fit(X_train, y_train, epochs=EPOCHS, batch_size=BATCH_SIZE,
                                     callbacks=[metrics_logger, early_stopping],
                                     validation_split=VALIDATION_SPLIT, verbose=1)
        save_path = os.path.join(MODEL_DIR, "gru_" + RAT + "_" + str(int(time.time())) + MODEL_EXT)
        save_model_torch(model_gru, save_path)
        print(f"______ Model saved to {save_path}")

        print("______ RNN")
        metrics_logger = MetricsLogger("rnn", RAT)
        history_rnn = model_rnn.fit(X_train, y_train, epochs=EPOCHS, batch_size=BATCH_SIZE,
                                     callbacks=[metrics_logger, early_stopping],
                                     validation_split=VALIDATION_SPLIT, verbose=1)
        save_path = os.path.join(MODEL_DIR, "rnn_" + RAT + "_" + str(int(time.time())) + MODEL_EXT)
        save_model_torch(model_rnn, save_path)
        print(f"______ Model saved to {save_path}")

        # Save history
        # NOTE : history_lstm/history_gru/history_rnn sont des objets History
        # (definis dans model.py, comme keras.callbacks.History) -> on
        # accede a .history exactement comme dans le script Keras d'origine.
        with open("lstm_" + RAT + "_training_history.json", "w") as f:
            json.dump(history_lstm.history, f)
        with open("gru_" + RAT + "_training_history.json", "w") as f:
            json.dump(history_gru.history, f)
        with open("rnn_" + RAT + "_training_history.json", "w") as f:
            json.dump(history_rnn.history, f)

    # Automatic retraining
    print("____________________________________________________")
    print("Automatic retraining.")
    automatic_train(model_lstm, X_new_data, y_new_data, 32, 500, 0.15, "prediction_log_" + "lstm" + "_" + RAT + ".csv")
    automatic_train(model_gru, X_new_data, y_new_data, 32, 500, 0.15, "prediction_log_" + "gru" + "_" + RAT + ".csv")
    automatic_train(model_rnn, X_new_data, y_new_data, 32, 500, 0.15, "prediction_log_" + "rnn" + "_" + RAT + ".csv")

    # Plot losses
    plot_losses(history_lstm)
    plot_losses(history_gru)
    plot_losses(history_rnn)

#%%


# TODO list
    # Cleanup and reorganize, remove unused code