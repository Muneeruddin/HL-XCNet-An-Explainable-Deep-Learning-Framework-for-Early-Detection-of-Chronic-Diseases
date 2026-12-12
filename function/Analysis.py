import shap
import numpy as np
from keras import Input
import tensorflow as tf
from termcolor import cprint
from keras.optimizers import Adam
from keras.utils import plot_model
from keras.utils import to_categorical
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from tensorflow.keras.models import Sequential, Model
from sklearn.metrics import multilabel_confusion_matrix
from keras.layers import Bidirectional, LSTM, Dense, Dropout, GlobalAveragePooling2D
from keras.layers import Conv1D, Activation, MaxPooling1D, SimpleRNN
from keras.layers import Conv2D, MaxPooling2D, LeakyReLU, Flatten, Concatenate

import warnings
warnings.filterwarnings("ignore")
def Metrics(Y_test, pred):
    cm = multilabel_confusion_matrix(Y_test, pred)
    cn = np.sum(cm, axis=0)
    TP = cn[0, 0]
    FP = cn[0, 1]
    FN = cn[1, 0]
    TN = cn[1, 1]
    SPE = TN / (TN + FP)

    sen = TP / (FN + TP)
    ACC = (TP + TN) / (TP + FP + FN + TN)
    TPR = TP / (TP + FN)
    FPR = FP / (FP + TN)
    PRE = TP / (TP + FP)
    REC = TP / (TP + FN)
    f1_score = 2 * PRE * REC / PRE + REC
    NPV = TN / (TN + FN)
    PPV = TP / (TP + FP)
    return ACC, sen, SPE



def DEEPShield(x_train, x_test, y_train,  y_test, epochs):
    cprint("[⚠️] DEEPShield ", 'grey', on_color='on_magenta')
    cprint("================================", color='blue')

    y_train = to_categorical(y_train)
    x_train = x_train.reshape(x_train.shape[0], x_train.shape[1], 1)
    x_test = x_test.reshape(x_test.shape[0], x_test.shape[1], 1)
    model = Sequential()
    # model.add(Embedding(2000, 32, input_length=x_train.shape[1]))
    model.add(Conv1D(128, kernel_size=4, input_shape=(x_train.shape[1], x_train.shape[2])))
    model.add(Activation('relu'))
    model.add(MaxPooling1D(pool_size=3))
    model.add(LSTM(64, recurrent_dropout=0.4))
    model.add(Dropout(0.2))
    model.add(Dense(y_train.shape[1]))
    model.compile(optimizer="Adam", loss=tf.keras.losses.categorical_crossentropy, metrics=["accuracy", "mae"])
    model.summary()
    model.fit(x_train, y_train, epochs=epochs, batch_size=32, shuffle=False, verbose=1)
    pred = model.predict(x_test)
    pred = np.argmax(pred, axis=-1)
    return pred



def GADAD(x_train, x_test, y_train,  y_test):
    cprint("[⚠️] GADAD ", 'grey', on_color='on_magenta')
    cprint("================================", color='blue')
    # x_test = x_test.reshape(x_test.shape[0], x_test.shape[1] * x_test.shape[2] * x_test.shape[3])
    model = RandomForestClassifier(max_depth=2, random_state=0)
    model.fit(x_train, y_train)
    pred = model.predict(x_test)
    return pred



def bilstm(X_train, X_test, Y_train, Y_test, epochs=2):
    cprint("[⚠️] BiLSTM", 'grey', on_color='on_magenta')

    # Ensure input shape is correct (samples, timesteps, features)
    x_train = X_train.reshape(X_train.shape[0], X_train.shape[1], 1)
    x_test = X_test.reshape(X_test.shape[0], X_test.shape[1], 1)
    Y_train1 = to_categorical(Y_train)

    model = Sequential()

    # Lighter architecture
    model.add(Bidirectional(LSTM(16, return_sequences=True, activation='tanh')))
    model.add(Dropout(0.3))
    model.add(Bidirectional(LSTM(8, activation='tanh')))
    model.add(Dropout(0.3))
    model.add(Dense(8, activation='relu'))
    model.add(Dense(Y_train1.shape[1], activation='softmax'))

    model.compile(loss='categorical_crossentropy',
                  optimizer='adam',
                  metrics=['accuracy'])

    # Use batch_size to improve speed/memory trade-off
    model.fit(x_train, Y_train1, epochs=epochs, batch_size=32, verbose=1)
    model.summary()
    # Predict
    pred6 = np.argmax(model.predict(x_test), axis=1)
    return pred6



def PHHO_ODLC(x_train, x_test, y_train,  y_test, epochs):
    cprint("[⚠️] PHHO_ODLC  ", 'grey', on_color='on_magenta')
    cprint("================================", color='blue')
    # One-hot encode the labels
    y_train = to_categorical(y_train)
    # Ensure input data is 3D for RNN (samples, time steps, features)
    x_train = x_train.reshape(x_train.shape[0], x_train.shape[1], 1)
    x_test = x_test.reshape(x_test.shape[0], x_test.shape[1], 1)
    # Create Sequential model
    model = Sequential()
    # Recurrent Neural Network using SimpleRNN
    model.add(SimpleRNN(10, input_shape=(x_train.shape[1], 1)))
    # Dropout layer
    model.add(Dropout(0.5))
    # Output layer
    model.add(Dense(y_train.shape[1], activation='softmax'))  # Number of classes
    # Compile the model
    model.compile(optimizer='Adam', loss='categorical_crossentropy', metrics=['accuracy'])
    # Fit the model for training data
    model.fit(x_train, y_train, epochs=2, batch_size=8)
    # Predict the model from test data
    pred = model.predict(x_test)
    pred = np.argmax(pred, axis=1)
    return pred


def explain_cnn(x_train, x_test, y_train, y_test, epochs):
    cprint("CNN is Running", 'cyan', on_color='on_grey')

    # Convert labels to categorical
    numclasses = 2
    y_train = to_categorical(y_train, numclasses)

    # ============== Split & Reshape Inputs ==============
    assert x_train.shape[1] >= 6327, "x_train must have at least 6327 features"

    # Slice inputs for each branch
    x_train0 = x_train[:, :2200]
    x_train1 = x_train[:, :2071]
    x_train2 = x_train[:, :6327]
    x_train3 = x_train[:, :35]

    x_test0 = x_test[:, :2200]
    x_test1 = x_test[:, :2071]
    x_test2 = x_test[:, :6327]
    x_test3 = x_test[:, :35]

    # Reshape to (samples, features, 1, 1)
    x_train0 = x_train0.reshape((-1, 2200, 1, 1))
    x_train1 = x_train1.reshape((-1, 2071, 1, 1))
    x_train2 = x_train2.reshape((-1, 6327, 1, 1))
    x_train3 = x_train3.reshape((-1, 35, 1, 1))

    x_test0 = x_test0.reshape((-1, 2200, 1, 1))
    x_test1 = x_test1.reshape((-1, 2071, 1, 1))
    x_test2 = x_test2.reshape((-1, 6327, 1, 1))
    x_test3 = x_test3.reshape((-1, 35, 1, 1))

    # ============== Branch 0 ==============
    input_layer0 = Input(shape=(2200, 1, 1))
    x1 = Conv2D(32, kernel_size=(1, 1), activation='relu')(input_layer0)
    x1 = MaxPooling2D((1, 1))(x1)
    x1 = LeakyReLU(alpha=0.1)(x1)
    x1 = Conv2D(64, kernel_size=(1, 1), activation='relu')(x1)
    x1 = MaxPooling2D((1, 1))(x1)
    x1 = Conv2D(64, kernel_size=(1, 1), activation='relu')(x1)
    x1 = MaxPooling2D((1, 1))(x1)
    x1 = LeakyReLU(alpha=0.1)(x1)
    x1 = Conv2D(8, (1, 1), activation='relu')(x1)
    x1 = MaxPooling2D(pool_size=(1, 1))(x1)

    # ============== Branch 1 ==============
    input_layer1 = Input(shape=(2071, 1, 1))
    x2 = Conv2D(32, kernel_size=(1, 1), activation='relu')(input_layer1)
    x2 = MaxPooling2D((1, 1))(x2)
    x2 = LeakyReLU(alpha=0.1)(x2)
    x2 = Conv2D(64, kernel_size=(1, 1), activation='relu')(x2)
    x2 = MaxPooling2D((1, 1))(x2)
    x2 = Conv2D(64, kernel_size=(1, 1), activation='relu')(x2)
    x2 = MaxPooling2D((1, 1))(x2)
    x2 = LeakyReLU(alpha=0.1)(x2)
    x2 = Conv2D(8, (1, 1), activation='relu')(x2)
    x2 = MaxPooling2D(pool_size=(1, 1))(x2)

    # ============= Branch 2 ==============
    input_layer2 = Input(shape=(6327, 1, 1))
    x3 = Conv2D(32, kernel_size=(1, 1), activation='relu')(input_layer2)
    x3 = MaxPooling2D((1, 1))(x3)
    x3 = LeakyReLU(alpha=0.1)(x3)
    x3 = Conv2D(64, kernel_size=(1, 1), activation='relu')(x3)
    x3 = MaxPooling2D((1, 1))(x3)
    x3 = Conv2D(64, kernel_size=(1, 1), activation='relu')(x3)
    x3 = MaxPooling2D((1, 1))(x3)
    x3 = LeakyReLU(alpha=0.1)(x3)
    x3 = Conv2D(8, (1, 1), activation='relu')(x3)
    x3 = MaxPooling2D(pool_size=(1, 1))(x3)

    # ============== Branch 3 ==============
    input_layer3 = Input(shape=(35, 1, 1))
    x4 = Conv2D(32, kernel_size=(1, 1), activation='relu')(input_layer3)
    x4 = MaxPooling2D((1, 1))(x4)
    x4 = LeakyReLU(alpha=0.1)(x4)
    x4 = Conv2D(64, kernel_size=(1, 1), activation='relu')(x4)
    x4 = MaxPooling2D((1, 1))(x4)
    x4 = Conv2D(64, kernel_size=(1, 1), activation='relu')(x4)
    x4 = MaxPooling2D((1, 1))(x4)
    x4 = LeakyReLU(alpha=0.1)(x4)
    x4 = Conv2D(8, (1, 1), activation='relu')(x4)
    x4 = MaxPooling2D(pool_size=(1, 1))(x4)

    # Apply GlobalAveragePooling2D to each branch
    x1 = GlobalAveragePooling2D()(x1)
    x2 = GlobalAveragePooling2D()(x2)
    x3 = GlobalAveragePooling2D()(x3)
    x4 = GlobalAveragePooling2D()(x4)

    # Concatenate pooled outputs
    concat_layer = Concatenate()([x1, x2, x3, x4])
    # ============== Merge ==============
    # concat_layer = Concatenate()([x1, x2, x3, x4])
    x = Dense(16, activation='relu')(concat_layer)
    x = Dense(8, activation='relu')(x)
    output = Dense(numclasses, activation='softmax')(x)

    # ============== Model Compile ==============
    model = Model(inputs=[input_layer0, input_layer1, input_layer2, input_layer3], outputs=output)
    model.compile(loss='categorical_crossentropy', optimizer=Adam(learning_rate=0.001), metrics=['accuracy'])

    # plot_model(model, to_file='CNNn2NEW.png', show_shapes=True, show_layer_names=True, dpi=800)

    # ============== Training ==============
    model.fit([x_train0, x_train1, x_train2, x_train3], y_train, epochs=epochs, batch_size=32, validation_split=0.2)

    # ============== SHAP Explanation (optional) ==============
    background = [x_train0[:50], x_train1[:50], x_train2[:50], x_train3[:50]]
    test_images = [x_test0[:10], x_test1[:10], x_test2[:10], x_test3[:10]]
    explainer = shap.DeepExplainer(model, background)
    # shap_values = explainer.shap_values(test_images)  # Uncomment to compute SHAP

    # ============== Prediction ==============
    pred = model.predict([x_test0, x_test1, x_test2, x_test3])
    return pred



def TP_COMPARTIVE(FEAT, LAB, db):
    n = 0
    ACC,  SEN, SPE = [], [], []
    T = [0.4, 0.5, 0.6, 0.7, 0.8]

    for i in range(len(T)):  # Training percentage
        # split the feat and lab
        x_train, x_test, y_train, y_test = train_test_split(FEAT, LAB, train_size=0.2)

        #compartive
        mod_1 = bilstm(x_train, x_test, y_train,  y_test, 10)
        mod_2 = DEEPShield(x_train, x_test, y_train,  y_test, 20)
        mod_3 = GADAD(x_train,x_test, y_train,  y_test)
        mod_4 = PHHO_ODLC(x_train, x_test, y_train,  y_test, 25)

        mod_5 = explain_cnn(x_train, x_test, y_train,  y_test, 20)
        mod_6 = explain_cnn(x_train, x_test, y_train, y_test, 40)
        mod_7 = explain_cnn(x_train, x_test, y_train, y_test, 60)
        mod_8 = explain_cnn(x_train, x_test, y_train, y_test, 80)

        # #performance
        mod_9 = explain_cnn(x_train, x_test, y_train, y_test, 100)
        mod_10 = explain_cnn(x_train, x_test, y_train, y_test, 120)
        mod_11 = explain_cnn(x_train, x_test, y_train, y_test, 140)
        mod_12 = explain_cnn(x_train, x_test, y_train, y_test, 160)

        metrics1 = Metrics(mod_1, y_test)
        metrics2 = Metrics(mod_2, y_test)
        metrics3 = Metrics(mod_3, y_test)
        metrics4 = Metrics(mod_4, y_test)
        metrics5 = Metrics(mod_5, y_test)
        metrics6 = Metrics(mod_6, y_test)
        metrics7 = Metrics(mod_7, y_test)
        metrics8 = Metrics(mod_8, y_test)
        metrics9 = Metrics(mod_9, y_test)
        metrics10 = Metrics(mod_10, y_test)
        metrics11 = Metrics(mod_11, y_test)
        metrics12 = Metrics(mod_12, y_test)


        ACC.append([metrics1[0], metrics2[0], metrics3[0], metrics4[0], metrics5[0], metrics6[0], metrics7[0], metrics8[0], metrics9[0], metrics10[0], metrics11[0], metrics12[0]])

        SEN.append([metrics1[1], metrics2[1], metrics3[1], metrics4[1], metrics5[1], metrics6[1], metrics7[1], metrics8[1],  metrics9[1], metrics10[1],  metrics11[1],   metrics12[1]])

        SPE.append([metrics1[2], metrics2[2], metrics3[2], metrics4[2], metrics5[2], metrics6[2], metrics7[2], metrics8[2], metrics9[2], metrics10[2], metrics11[2],   metrics12[2]])

        print(('\033[46m' + '\033[30m' + "________________________Save Metrics__________________________________" + '\x1b[0m'))

        if db == 1:
            ## Save metrics
            np.save(f"Analysis/db1/ACC_1.npy", np.array(ACC))
            np.save(f"Analysis/db1/SEN.npy", np.array(SEN))
            np.save(f"Analysis/db1/SPE.npy", np.array(SPE))

        else:
            np.save(f"Analysis/dataset_2/TP/ACC_2.npy", np.array(ACC))
            np.save(f"Analysis/dataset_2/TP/PRE_2.npy", np.array(SEN))
            np.save(f"Analysis/dataset_2/TP/REC_2.npy", np.array(SPE))
