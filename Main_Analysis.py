from PySimpleGUI import popup_yes_no
from function.Main import mainfile
from function.Analysis import TP_COMPARTIVE
from function.visualization import main_plot, main_plot1

if __name__ == '__main__':
    VVV = popup_yes_no("Do You want Complete Execution?")
    if VVV == "Yes":
       d = [1, 2]
       FEAT, LAB = mainfile(d, False)
       TP_COMPARTIVE(FEAT, LAB, d)
       main_plot()
       main_plot1()

    else:
        main_plot()
        main_plot1()
