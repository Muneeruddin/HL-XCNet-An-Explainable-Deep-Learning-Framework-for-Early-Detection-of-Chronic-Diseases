import numpy as np
import pandas as pd
from dataclasses import dataclass
import glob
import matplotlib.pyplot as plt
import os
from hrvanalysis import get_time_domain_features, plot_psd
import tqdm
from scipy.signal import medfilt
from scipy.stats import skew, kurtosis
from scipy.signal import stft
import librosa
import torch
import torchvision.models as models
import torchvision.transforms as transforms
from PIL import Image
import warnings
warnings.filterwarnings("ignore")

DATASET_PATH = "G:\\D1NAMO"

class Preprocessing:
    def __init__(self, show, save):
        self.show = show
        self.save = save



    def preprocess_signal(self, signal):
        filtered_signal = medfilt(signal, kernel_size=3)
        # if self.show:
        # Plot the original and filtered signal
        plt.figure(figsize=(10, 6))
        plt.plot(signal, label='Original Signal', alpha=0.7)
        plt.legend()
        plt.xlabel('Time (s)')
        plt.show()
        plt.plot(filtered_signal, label='Filtered Signal (Median Filter)', linewidth=2)
        plt.legend()
        # if self.save:
        plt.xlabel('Time (s)')
        plt.show()
        return filtered_signal



class MFCCResnet(object):
    def __init__(self):
        # Load pretrained ResNet-101
        self.resnet_model = models.resnet101(pretrained=True)
        # Preprocess image
        self.preprocess = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                 std=[0.229, 0.224, 0.225])
        ])
        self.resnet_model.eval()
        #Removing Final Classification Layer
        self.feature_extractor = torch.nn.Sequential(*list(self.resnet_model.children())[:-1])



    def extract_mfcc(self, y, sr=22050, n_mfcc=13):
        mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=n_mfcc)
        plt.figure(figsize=(10, 4))
        librosa.display.specshow(mfcc, x_axis='time', sr=sr)
        plt.colorbar(label='MFCC Coefficient Magnitude')
        plt.xlabel('Time (s)')
        plt.tight_layout()
        plt.show()
        return mfcc

90

    def mfcc_to_image(self, mfcc, size=(224, 224)):
        """
        Convert MFCC array to a 3-channel image suitable for ResNet input.
        """
        # Normalize MFCC
        mfcc_norm = (mfcc - np.min(mfcc)) / (np.max(mfcc) - np.min(mfcc))
        mfcc_resized = np.uint8(mfcc_norm * 255)

        # Convert to PIL image and resize
        img = Image.fromarray(mfcc_resized)
        img = img.convert("RGB")  # Convert to 3-channel
        img = img.resize(size)
        return img



    def extract_resnet101_features(self, image):

        input_tensor = self.preprocess(image).unsqueeze(0)

        with torch.no_grad():
            features = self.feature_extractor(input_tensor)

        return features.squeeze().numpy()

    def extract_mfcc_resnet_features(self, signal, length):

        mfcc = self.extract_mfcc(signal.astype(float), sr=length)
        mfcc_image = self.mfcc_to_image(mfcc)
        # mfcc_image.save('im/d1/one/mfcc_resnet.png')
        resnet_features = self.extract_resnet101_features(mfcc_image)
        return resnet_features



@dataclass
class FeatureExtraction(Preprocessing):
    db: int
    show: bool = True
    save: bool = True
    mfcc_resnet: MFCCResnet = MFCCResnet()

    def extract_hrv_features(self, nn_intervals_list):

        #Extracting the time domain HRV features from the signal
        time_domain_features = get_time_domain_features(nn_intervals_list)

        # if self.show:

        plt.figure(figsize=(10, 6))
        plot_psd(nn_intervals_list, method="welch")
        plt.show(block=False)

        plt.figure(figsize=(10, 6))
        plot_psd(nn_intervals_list, method="welch")

        plt.show(block=False)
        return list(time_domain_features.values())

    @staticmethod
    def compute_stft(signal, fs=1.0, window='hann', nperseg=256, noverlap=None):
        """
        Computes the Short-Time Fourier Transform (STFT) of a signal.plt.figure
        Parameters:
        signal (array-like): Input 1D signal.
        fs (float): Sampling frequency of the signal. Default is 1.0.
        window (str or tuple or array_like): Desired window to use. Default is 'hann'.
        nperseg (int): Length of each segment. Default is 256.
        noverlap (int): Number of points to overlap between segments. Default is None.

        Returns:
        f (ndarray): Array of sample frequencies.
        t (ndarray): Array of segment times.
        Zxx (ndarray): STFT of signal (complex values).
        """
        f, t, Zxx = stft(signal, fs=fs, window=window, nperseg=nperseg, noverlap=noverlap)
        return f, t, Zxx



    def extract_stft_features(self, signal, fs):
        # Compute STFT
        frequencies, times, stft_matrix = self.compute_stft(signal, nperseg=fs)


        if self.show:
            # Plot STFT magnitude
            plt.pcolormesh(times, frequencies, np.abs(stft_matrix), shading='gouraud')
            plt.ylabel('Frequency [Hz]')
            plt.xlabel('Time [sec]')
            plt.colorbar(label='Magnitude')
            plt.tight_layout()
            plt.savefig("stft1.png")
            plt.show(block=False)
            plt.close()

        return np.mean(stft_matrix, axis=1)



    def extract_statistical_features(self, signal):
        """
        Extracts statistical features from a 1D signal.

        Parameters:
        signal (list or np.ndarray): Input signal data.

        Returns:
        dict: Dictionary of statistical features.
        """

        features = {
            'mean': np.mean(signal),
            'std_dev': np.std(signal),
            'variance': np.var(signal),
            'skewness': skew(signal),
            'kurtosis': kurtosis(signal),
            'median': np.median(signal),
            'min': np.min(signal),
            'max': np.max(signal),
            'range': np.max(signal) - np.min(signal),
            'rms': np.sqrt(np.mean(signal ** 2))
        }
        if self.show:
            print(f"Statistical Features: {features}")

        return list(features.values())

    def get_features(self, signal, interval, signal_type=None):
        signal = signal[:100000]
        # Preprocess the signal
        preprocessed_signal = self.preprocess_signal(signal)
        sliced_signal = preprocessed_signal[:100000]
        if signal_type == 'ECG':
            # Extracting the HRV features
            hrv_features = self.extract_hrv_features(sliced_signal) #Size = Nx16
        # Extracting the statistical features
        statistical_features = self.extract_statistical_features(sliced_signal) #Size = Nx10
        # Extracting the STFT features
        stft_features = self.extract_stft_features(sliced_signal, interval)
        print(f"STFT Features: {stft_features.shape}")
        #Extracting the MFCC-ResNet features
        resnet_features = self.mfcc_resnet.extract_mfcc_resnet_features(sliced_signal, interval)

        if signal_type == 'ECG':
            out = np.concatenate((hrv_features, statistical_features, stft_features, resnet_features))
        else:
            out = np.concatenate((statistical_features, stft_features, resnet_features))
        return out

    def get_all_features(self, folder):
        csv_files = ['Accel', "Breathing", 'ECG', 'Summary']
        fol_name = folder.split("\\")[-2]
        out = {}
        for file in csv_files:
            df = pd.read_csv(f"{folder}{fol_name}_{file}.csv")
            out[file] = df
            print("===================================")
            print(out[file].keys())
            print(f"Shape: {out[file].shape}")
        # Extracting the features from the ECG signal
        ecg_feat = self.get_features(out['ECG']['EcgWaveform'], interval = 250, signal_type = 'ECG')
        # Extracting the features from the Breathing signal
        breathing_feat = self.get_features(out['Breathing']['BreathingWaveform'], interval = 25, signal_type = 'Breathing')
        # Extracting the features from the Accelerometer signal
        accl_feat1 = self.get_features(out['Accel']['Vertical'], interval = 100, signal_type = 'Accelerometer')
        accl_feat2 = self.get_features(out['Accel']['Lateral'], interval = 100, signal_type = 'Accelerometer')
        accl_feat3 = self.get_features(out['Accel']['Sagittal'], interval = 100, signal_type = 'Accelerometer')
        # Concatenating all the features
        accl_feat = np.concatenate((accl_feat1, accl_feat2, accl_feat3))

        if self.show:
            n = 1000
            fig, ax = plt.subplots(1, 3, figsize=(15, 10))
            ax[0].plot(out['ECG']['Time'][::n], out['ECG']['EcgWaveform'][::n])
            ax[0].tick_params(axis='x', rotation=90)

            # ax[0].set_title('ECG Waveform')
            # ax[1].plot(out['Breathing']['Time'][::n], out['Breathing']['BreathingWaveform'][::n])
            # ax[1].set_title('Breathing Waveform')
            # ax[1].tick_params(axis='x', rotation=90)

            # ax[2].plot(out['Accel']['Time'][::n], out['Accel']['Vertical'][::n])
            # ax[2].plot(out['Accel']['Time'][::n], out['Accel']['Lateral'][::n])
            ax[2].plot(out['Accel']['Time'][::n], out['Accel']['Sagittal'][::n])
            ax[2].set_title('Accelerometer Data')
            ax[2].tick_params(axis='x', rotation=90)

            # plt.show()  # Showing the plot

        return [ecg_feat, breathing_feat, accl_feat, np.array(out['Summary'])]



@dataclass
class ReadDataset(FeatureExtraction):
    db: int
    show: bool = False
    save: bool = True


    def _read_data(self):
        # Reading the dataset paths
        diabetes_subset = sorted(glob.glob(f"{DATASET_PATH}/D1NAMO/diabetes_subset/**/"))
        healthy_subset = sorted(glob.glob(f"{DATASET_PATH}/D1NAMO/healthy_subset/**/"))
        subset = healthy_subset[0]
        # Reading the dataset files
        all_features = {'ECG': [], 'Breathing': [], 'Accelerometer': [], 'Data': []}
        # Preprocess the signal        for subset in diabetes_subset:
        sensor_dat_fol = sorted(glob.glob(f"{subset}sensor_data/**/"))
        for folder in sensor_dat_fol:
            [ecg_feat, breathing_feat, accl_feat, data] = self.get_all_features(folder)
            all_features['ECG'].append(ecg_feat)
            all_features['Breathing'].append(breathing_feat)
            all_features['Accelerometer'].append(accl_feat)
            all_features['Data'].append(data)

ReadDataset(1)._read_data()