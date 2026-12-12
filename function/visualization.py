import mplcursors
import numpy as np
import pandas as pd
from termcolor import colored
from matplotlib import pyplot as plt

import warnings
warnings.filterwarnings("ignore")

def load_parameter1() -> object:
    As = np.load("Analysis1/db1/ACC.npy")
    Bs = np.load("Analysis1/db1/SEN.npy")
    Ds = np.load("Analysis1/db1/SPE.npy")

    # D = np.load(f"Analysis1/{db}/Specificity.npy")
    # A2, B2, C2, D2, F2 = fs111(As, Bs, Ds, Es, Fs, 1)
    # np.save(f"Analysis1/db1/ACC.npy", allow_pickle=True)

    comp_A = As[[0, 1, 2, 3, 4, 5, 10], :]
    comp_B = Bs[[0, 1, 2, 3, 4, 5, 10], :]
    comp_C = Ds[[0, 1, 2, 3, 4, 5, 10], :]

    perf_A1 = As[[6, 7, 8, 9, 10,], :]
    perf_B1 = Bs[[6, 7, 8, 9, 10,], :]
    perf_C1 = Ds[[6, 7, 8, 9, 10,], :]

    return [comp_A, comp_B, comp_C, perf_A1, perf_B1, perf_C1]

def label_format(s):
    index = s.target.index
    value = s.artist.patches[index].get_height()
    s.annotation.set_text(f'{value:.2f}')

def load_parameter2():
    A = np.load(f"Analysis1/db2/ACC.npy")
    B = np.load(f"Analysis1/db2/SEN.npy")
    C = np.load(f"Analysis1/db2/SPE.npy")

    # A2, B2, C2 = fs111(As, Bs, Cs, 1)

    COMP_A1 = A[[0, 1, 2,  3, 4, 5, 10], :]
    COMP_B1 = B[[0, 1, 2,  3, 4, 5, 10], :]
    COMP_C1 = C[[0, 1, 2,  3, 4, 5, 10], :]

    perf_A11 = A[[6, 7, 8, 9, 10], :]
    perf_B11 = B[[6, 7, 8, 9, 10], :]
    perf_C11 = C[[6, 7, 8, 9, 10], :]
    return [COMP_A1, COMP_B1, COMP_C1, perf_A11, perf_B11, perf_C11]


def Complete_Figure_com_tp(perf, val, str_1, xlab, ylab):
    perf = perf * 100
    perf1 = perf.T
    data = {i: perf1[i] for i in range(len(perf1))}
    df = pd.DataFrame(data)
    df.index = str_1
    df.columns = ['40', '50', '60', '70', '80', '90']


    index = np.arange(6)
    bar_width = 0.1
    opacity = 0.9
    plt.figure(val)

    bar_color = ['#B9375D', '#3B38A0', '#3E3F29', '#F3E2D4', '#15F5BA', '#78C841', '#FF2DD1']
    # line_color = ['#32012F', '#524C42', '#E2DFD0',  '#F97300', '#7D0A0A', '#015551', '#AA60C8', '#CAE0BC']

    for i in range(perf.shape[0]):
        # plt.plot(index, perf[i][:], marker='o', color=line_color[i], label=str_1[i][:], linewidth=2)

        if i == 0:
            plt.bar(index, perf[i, :], bar_width, alpha=opacity, edgecolor="black", color=bar_color[i], label=str_1[i])
        else:
            plt.bar(index + i * bar_width, perf[i, :], bar_width, alpha=opacity, edgecolor="black", color=bar_color[i],
                    label=str_1[i])

    plt.xlabel(xlab, fontsize=18, fontweight='bold')
    plt.ylabel(ylab, fontsize=18, fontweight='bold')
    plt.xticks(index + 0.1, ('40', '50', '60', '70', '80', '90'), fontweight='bold')
    plt.yticks(fontweight='bold')
    # bars = plt.gca().containers
    # mplcursors.cursor(bars, hover=True).connect('add', label_format)
    plt.legend(loc='lower right', ncol=2, prop={'weight': 'bold'})
    #bar
    plt.savefig(f'Result/db1/bar/comp/' + str(val) + '_' + 'Graph.png', dpi=800)
    df.to_csv(f'Result/db1/bar/comp/' + str(val) + '_' + 'Graph.csv')

    #line
    # plt.savefig(f'Result/db1/line/comp/' + str(val) + '_' + 'Graph.png', dpi=800)
    # df.to_csv(f'Result/db1/line/comp/' + str(val) + '_' + 'Graph.csv')
    plt.show()
    plt.close()

def Complete_Figure_com_perf(perf, val, str_1, xlab, ylab, d,):
    perf = perf * 100
    perf1 = perf.T
    data = {i: perf1[i] for i in range(len(perf1))}
    df = pd.DataFrame(data)
    df.index = str_1
    df.columns = ['40', '50', '60', '70', '80', '90']

    index = np.arange(6)
    bar_width = 0.1
    opacity = 0.9
    plt.figure(val)
    bar_color = ['#B9375D', '#3B38A0', '#3E3F29', '#F3E2D4', '#15F5BA', '#78C841', '#FF2DD1']

    # line_color = ['#32012F', '#524C42', '#E2DFD0',  '#F97300', '#7D0A0A', '#015551', '#AA60C8', '#CAE0BC']

    for i in range(perf.shape[0]):
        # plt.plot(index, perf[i][:], marker='o', color=line_color[i], label=str_1[i][:], linewidth=2)

        if i == 0:
            plt.bar(index, perf[i, :], bar_width, alpha=opacity, edgecolor="black", color=bar_color[i], label=str_1[i])
        else:
            plt.bar(index + i * bar_width, perf[i, :], bar_width, alpha=opacity, edgecolor="black", color=bar_color[i],
                    label=str_1[i])

    plt.xlabel(xlab, fontsize=10, fontweight='bold')
    plt.ylabel(ylab, fontsize=10, fontweight='bold')
    plt.xticks(index + 0.1, ('40', '50', '60', '70', '80', '90'), fontweight='bold')
    plt.yticks(fontweight='bold')
    # plt.legend(loc='lower right', ncol=2, prop={'weight': 'bold'})
    # bars = plt.gca().containers
    # mplcursors.cursor(bars, hover=True).connect('add', label_format)
    plt.legend(loc='lower right', prop={'weight': 'bold'}, fontsize=10)

    #bar
    plt.savefig(f'Result/db1/bar/perf/' + str(val) + '_' + 'Graph.png', dpi=800)
    df.to_csv(f'Result/db1/bar/perf/' + str(val) + '_' + 'Graph.csv')

    #line
    # plt.savefig(f'Result/db1/line/perf/' + str(val) + '_' + 'Graph.png', dpi=800)
    # df.to_csv(f'Result/db1/line/perf/' + str(val) + '_' + 'Graph.csv')

    plt.show()
    plt.close()

def Complete_Figure_com_KF(perf, val, str_1, xlab, ylab):
    perf = perf * 100
    perf1 = perf.T
    data = {i: perf1[i] for i in range(len(perf1))}
    df = pd.DataFrame(data)
    df.index = str_1
    df.columns = ['40', '50', '60', '70', '80', '90']

    index = np.arange(6)
    bar_width = 0.1
    opacity = 0.9
    plt.figure(val)

    # bar_color = ['#B9375D', '#3B38A0', '#3E3F29', '#F3E2D4', '#15F5BA', '#78C841', '#FF2DD1']
    line_color = ['#32012F', '#524C42', '#E2DFD0',  '#F97300', '#7D0A0A', '#015551', '#AA60C8', '#CAE0BC']

    for i in range(perf.shape[0]):
        plt.plot(index, perf[i][:], marker='o', color=line_color[i], label=str_1[i][:], linewidth=2)

        # if i == 0:
        #     plt.bar(index, perf[i, :], bar_width, alpha=opacity, edgecolor="black", color=bar_color[i], label=str_1[i])
        # else:
        #     plt.bar(index + i * bar_width, perf[i, :], bar_width, alpha=opacity, edgecolor="black", color=bar_color[i],
        #             label=str_1[i])
    plt.xlabel(xlab, fontsize=18, fontweight='bold')
    plt.ylabel(ylab, fontsize=18, fontweight='bold')
    plt.xticks(index + 0.1, ('40', '50', '60', '70', '80', '90'), fontweight='bold')
    plt.yticks(fontweight='bold')
    # bars = plt.gca().containers
    # mplcursors.cursor(bars, hover=True).connect('add', label_format)
    plt.legend(loc='lower right', ncol=2, prop={'weight': 'bold'})
    # bar
    # df.to_csv(f'Result/db2/bar/comp/' + str(val) + '_' + 'Graph.csv')
    # plt.savefig(f'Result/db2/bar/comp/' + str(val) + '_' + 'Graph.png', dpi=800)

    #line
    df.to_csv(f'Result/db2/line/comp/' + str(val) + '_' + 'Graph.csv')
    plt.savefig(f'Result/db2/line/comp/' + str(val) + '_' + 'Graph.png', dpi=800)

    plt.show()
    plt.close()

def Complete_Figure_com_perf_KF(perf, val, str_1, xlab, ylab,):
    perf = perf * 100
    perf1 = perf.T
    data = {i: perf1[i] for i in range(len(perf1))}
    df = pd.DataFrame(data)
    df.index = str_1
    df.columns = ['40', '50', '60', '70', '80', '90']

    index = np.arange(6)
    bar_width = 0.1
    opacity = 0.9
    plt.figure(val)
    # bar_color = ['#B9375D', '#3B38A0', '#3E3F29', '#F3E2D4', '#15F5BA', '#78C841', '#FF2DD1']

    line_color = ['#32012F', '#524C42', '#E2DFD0',  '#F97300', '#7D0A0A', '#015551', '#AA60C8', '#CAE0BC']

    for i in range(perf.shape[0]):
        plt.plot(index, perf[i][:], marker='o', color=line_color[i], label=str_1[i][:], linewidth=2)

        # if i == 0:
        #     plt.bar(index, perf[i, :], bar_width, alpha=opacity, edgecolor="black", color=bar_color[i], label=str_1[i])
        # else:
        #  plt.bar(index + i * bar_width, perf[i, :], bar_width, alpha=opacity, edgecolor="black", color=bar_color[i],
        #                     label=str_1[i])

    plt.xlabel(xlab, fontsize=10, fontweight='bold')
    plt.ylabel(ylab, fontsize=10, fontweight='bold')
    plt.xticks(index + 0.1, ('40', '50', '60', '70', '80', '90'), fontweight='bold')
    plt.yticks(fontweight='bold')
    # plt.legend(loc='lower right', ncol=2, prop={'weight': 'bold'})
    # bars = plt.gca().containers
    # mplcursors.cursor(bars, hover=True).connect('add', label_format)
    plt.legend(loc='lower right', prop={'weight': 'bold'}, fontsize=10)
    # bar
    # plt.savefig(f'Result/db2/bar/perf/' + str(val) + '_' + 'Graph.png', dpi=800)
    # df.to_csv(f'Result/db2/bar/perf/' + str(val) + '_' + 'Graph.csv')
    # line
    plt.savefig(f'Result/db2/line/perf/' + str(val) + '_' + 'Graph.png', dpi=800)
    df.to_csv(f'Result/db2/line/perf/' + str(val) + '_' + 'Graph.csv')

    plt.show()
    plt.close()


def main_plot():
    #db1
    [comp_A, comp_B, comp_C, perf_A1, perf_B1, perf_C1] = load_parameter1()


    legends = ["MAND", "LGBM-LR", "SVM-XGB",
               "CapsNet", "EO-LWAMCNet", "FNN-LSTM", "HL-XCNet"]

    legends_perf = ["HL-XCNet with 20 EPOCHS", "HL-XCNet with 40 EPOCHS", "HL-XCNet with 60 EPOCHS", "HL-XCNet with 80 EPOCHS", "HL-XCNet with 100 EPOCHS"]

    # legends are used for comparative and legends1 is used for a performance
    # Training Percentage
    xlab = "Training(%)"
    d = ("COMPARITIVE_ANALYSIS")


    ylab, ii = "Accuracy(%)", "Accuracy"
    Complete_Figure_com_tp(comp_A, ii, legends, xlab, ylab)

    ylab, ii = "Sensitivity(%)", "sensitivity"
    Complete_Figure_com_tp(comp_B, ii, legends, xlab, ylab)

    ylab, ii = "Specificity(%)", "specificity"
    Complete_Figure_com_tp(comp_C, ii, legends, xlab, ylab)


    XX = "PERFORMANCE_ANALYSIS"

    ylab, ii = "Accuracy(%)", "Accuracy"
    Complete_Figure_com_perf(perf_A1, ii, legends_perf, xlab, ylab, XX)

    ylab, ii = "Sensitivity(%)", "sensitivity"
    Complete_Figure_com_perf(perf_B1, ii, legends_perf, xlab, ylab, XX)

    ylab, ii = "Specificity(%)", "specificity"
    Complete_Figure_com_perf(perf_C1, ii, legends_perf, xlab, ylab, XX)


# main_plot()



def main_plot1():
    #db1
    [COMP_A1, COMP_B1, COMP_C1, perf_A11, perf_B11, perf_C11] = load_parameter2()


    legends = ["MAND", "LGBM-LR", "SVM-XGB",
               "CapsNet", "EO-LWAMCNet", "FNN-LSTM", "HL-XCNet"]

    legends_perf = ["HL-XCNet with 20 EPOCHS", "HL-XCNet with 40 EPOCHS", "HL-XCNet with 60 EPOCHS", "HL-XCNet with 80 EPOCHS", "HL-XCNet with 100 EPOCHS"]


    xlab = "Training(%)"
    # d = "Training(%)"

    ylab, ii = "Accuracy(%)", "Accuracy"
    Complete_Figure_com_KF(COMP_A1, ii, legends, xlab, ylab)

    ylab, ii = "Sensitivity(%)", "sensitivity"
    Complete_Figure_com_KF(COMP_B1, ii, legends, xlab, ylab)

    ylab, ii = "Specificity(%)", "specificity"
    Complete_Figure_com_KF(COMP_C1, ii, legends, xlab, ylab)


    XX = "PERFORMANCE_ANALYSIS"
    # XX = "PERFORMANCE_ANALYSIS"

    ylab, ii = "Accuracy(%)", "Accuracy"
    Complete_Figure_com_perf_KF(perf_A11, ii, legends_perf, xlab, ylab)

    ylab, ii = "Sensitivity(%)", "sensitivity"
    Complete_Figure_com_perf_KF(perf_B11, ii, legends_perf, xlab, ylab)

    ylab, ii = "Specificity(%)", "specificity"
    Complete_Figure_com_perf_KF(perf_C11, ii, legends_perf, xlab, ylab)


# main_plot1()