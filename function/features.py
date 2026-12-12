import cv2
import librosa
import statistics
import numpy as np
import librosa.display
from keras import Model
from nltk import entropy
from termcolor import cprint
import matplotlib.pyplot as plt
from scipy.stats import skew, kurtosis
from fontTools.unicodedata import block
from keras.applications import ResNet101
from transformers import add_end_docstrings
from hrvanalysis import get_time_domain_features



def HRV(signal):
    # for si in signal:
    arr = np.array(signal)
    arrmean = np.mean(arr)
    x = np.asanyarray(arr - arrmean)
    try:
        hrvsignal = x
    except:
        hrvsignal = x[:, 0]
    plt.figure(figsize=(12, 4))
    # plt.plot(hrvsignal, color='blue')
    # plt.xlabel("Sample Index")
    # plt.ylabel("Amplitude")
    # plt.savefig(f"image_result_1/HRV/HRV4.png")
    # plt.show(block=False)
    # plt.clf()
    hr_signal = abs(hrvsignal)
    time_domain_features = get_time_domain_features(hr_signal)
    numpy_array_from_values = np.array(list(time_domain_features.values()))
    return numpy_array_from_values



def mfcc_resnet101(signal):
    # signal = signal[:, 0]  # Use only the first channel
    sr = 1000
    # ---- 1. Compute MFCCs ----
    # mfccs = librosa.feature.mfcc(y=signal, sr=sr, n_mfcc=13)
    # plt.figure(figsize=(10, 4))
    # librosa.display.specshow(mfccs, x_axis='time', sr=sr)
    # plt.colorbar(format='%+2.0f dB')
    # plt.title('MFCC')
    # plt.tight_layout()
    # plt.savefig("image_result_1/mffc/mffc.png")
    # plt.show(block=False)
    # plt.clf()

    model = ResNet101(weights='imagenet', include_top=False)
    model = Model(inputs=model.inputs, outputs=model.get_layer('conv1_conv').output)
    normalized_signal = cv2.normalize(signal, None, alpha=0, beta=255, norm_type=cv2.NORM_MINMAX)
    image1d = normalized_signal.astype(np.uint8)
    image3ch = np.stack([image1d]*3, axis=-1)  # shape: (len, 3)
    image_resized = cv2.resize(image3ch, (224, 224))
    image_input = np.expand_dims(image_resized, axis=0)
    flow_map11 = model.predict(image_input)
    finalflowmap = cv2.cvtColor(image_resized, cv2.COLOR_BGR2GRAY)
    return finalflowmap


def stft(signal, window_size, hop_length):
    # If stereo, convert to mono by averaging channels
    if signal.ndim == 2:
        signal = np.mean(signal, axis=1)

    signal = np.abs(signal)

    n_frames = 1 + (len(signal) - window_size) // hop_length
    stft_matrix = np.empty((window_size // 2 + 1, n_frames), dtype=complex)

    for i in range(n_frames):
        frame = signal[i * hop_length: i * hop_length + window_size]
        windowed_frame = frame * np.hamming(window_size)
        stft_matrix[:, i] = np.fft.rfft(windowed_frame)

    return stft_matrix


window_size = 1024
hop_length = 512



def plot_spectrogram(stft_matrix, sample_rate, hop_length):
    magnitude_spectrogram = np.abs(stft_matrix)
    log_spectrogram = librosa.amplitude_to_db(magnitude_spectrogram)
    plt.figure()
    librosa.display.specshow(log_spectrogram, sr=sample_rate, hop_length=hop_length, x_axis="time", y_axis="linear")
    # plt.colorbar(format="%+2.0f dB")
    # plt.title("STFT Spectrogram")
    # plt.savefig("image_result_1/STFT/stft5.png")
    # plt.show(block=False)
    return log_spectrogram



def short_time_Fourier_transform(signal):
    try:
        signal = signal
    except:

        signal = signal[:, 0]
    # sig, samplerate = stftttt(signal)
    stft_matrix = stft(signal, window_size, hop_length)
    final_stft = plot_spectrogram(stft_matrix, 200, hop_length)
    return final_stft



def statistical_feature(data):
    mean1 = np.mean(data)  # mean
    stdev = np.std(data)  # standard deviation
    var1 = np.var(data)  # variance
    median1 = np.median(data)  # median
    skew1 = skew(data, axis=0, bias=False)  # skewness
    kurtosis1 = kurtosis(data, axis=0, bias=False)  # kurtosis
    gm = np.power(np.prod(data), 1 / len(data))  # geometric mean
    feat = np.hstack((mean1, stdev, var1, median1, skew1, kurtosis1,gm))
    return feat



def featurextraction(signaldata):
    cprint("[⚠️] HRV", 'grey', on_color='on_magenta')
    signal1 = HRV(signaldata)
    sig1 = signal1.flatten()

    cprint("[⚠️] short_time_Fourier_transform", 'grey', on_color='on_magenta')
    # signal_ecg = signaldata[:, 0]
    signal2 = short_time_Fourier_transform(signaldata)
    signal2_resized = np.resize(signal2, (80, 80))
    sig2 = signal2_resized.flatten()

    cprint("[⚠️] mfcc_resnet101", 'grey', on_color='on_magenta')
    signal3 = mfcc_resnet101(signaldata)
    signal3_resized = np.resize(signal3, (50, 50))
    sig3 = signal3_resized.flatten()

    signal4 = statistical_feature(signaldata)
    sig4 = signal4.flatten()

    finalfeature = np.concatenate([sig1, sig2, sig3, sig4], axis=0)
    return finalfeature
