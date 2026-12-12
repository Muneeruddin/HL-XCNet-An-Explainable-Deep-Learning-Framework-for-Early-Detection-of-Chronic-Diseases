import os
import wfdb
import glob
import librosa
import numpy as np
import pandas as pd
from termcolor import cprint
import matplotlib.pyplot as plt
from mahotas import median_filter
from function.Analysis import TP_COMPARTIVE
from sklearn.preprocessing import LabelEncoder
from sklearn.preprocessing import MinMaxScaler
from function.features import featurextraction, HRV, short_time_Fourier_transform
import warnings
warnings.filterwarnings("ignore")



def mainfile(db, execute):
    if execute:
        if db == 1:
            feature = []
            label = []
            count = 0
            # Load .hea files from dataset
            hea_files = glob.glob('dataset1/heart_sound_recordings/training-a/a0001.dat', recursive=True)

            for hea_file in hea_files:
                record_path = os.path.splitext(hea_file)[0]
                signals, fields = wfdb.rdsamp(record_path)
                count += 1
                signals[np.isnan(signals)] = 0
                # Display progress
                cprint(f"[⚠️] Record #{count}", 'grey', on_color='on_magenta')
                cprint("[⚠️] Preprocessing...", 'grey', on_color='on_magenta')

                # Get label (assuming label is last field value)
                lab = list(fields.values())[-1]

                # Median filter for denoising
                denoised_signal = median_filter(signals)

                # Feature extraction
                feat = featurextraction(denoised_signal)
                feature.append(feat)
                label.append(lab)

            # Encode labels
            le = LabelEncoder()
            encoded_labels = le.fit_transform(label)
            LL = np.array(encoded_labels)

            feature_array = np.array(feature)
            # label_array = np.array(LL)
            np.save("feature.npy", feature_array)
            np.save("label.npy", LL)
            return feature_array, LL


        elif db == 2:
            c = 0
            feature = []
            lab = []
            main_folder_path = 'dataset2'

            csv_files = glob.glob(f"{main_folder_path}/**/**/*.csv", recursive=True)[15:]
            for file in csv_files:
                c = + 1
                cprint(f"[⚠️] Record #{c}", 'grey', on_color='on_magenta')
                cprint("[⚠️] Preprocessing...", 'grey', on_color='on_magenta')

                dataframes = pd.read_csv(file)
                da = dataframes['EcgWaveform']
                #HRV
                # denoised_signal = median_filter(da)
                feat = featurextraction(da)
                feature.append(feat)
            featarray = np.array(feature)
            np.save("featt2.npy", featarray)
            np.save("labb2.npy", lab)
            return featarray, lab


    else:
        if db == 1:
            # Load saved data
            feat = np.load("npy_file/feature.npy", allow_pickle=True)[:, :2200]
            lab = np.load("npy_file/label.npy", allow_pickle=True)[:]
            feat[np.isnan(feat)] = 0
            feat[np.isinf(feat)] = 0
            feat.astype(int)
        else:
            feat = np.load("npy_file/feat2.npy", allow_pickle=True)[:, :6327]
            lab = np.load("npy_file/lab2.npy", allow_pickle=True)[:]
        return feat, lab

