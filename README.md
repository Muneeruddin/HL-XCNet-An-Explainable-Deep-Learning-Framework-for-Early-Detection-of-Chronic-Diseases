# HL-XCNet-An-Explainable-Deep-Learning-Framework-for-Early-Detection-of-Chronic-Diseases


<br>

## HARDWARE REQUIREMENTS⚙️
<br>
    OS-Windows 11
<br>
    RAM-16GB
<br>
    ROM-More than 100 GB
<br>
    CPU-1.7 Ghz
<br>

## SOFTWARE REQUIREMENTS💻

<b>Software name: </b> Python: Version: <b>3.7</b>([Download link](https://www.python.org/downloads/windows/))<br>
<b>Software name: </b> Pycharm: Version: <b>2023.2.1</b>([Download link](https://www.jetbrains.com/pycharm/download/#section=windows))
<br>

## HOW TO RUN➿
    Step 1: Loading the project in PYCHARM
        1. Open pycharm
        2. Go to File, select Open browse the project from your drive and select it. So that the
        project will get loaded into the Pycharm.
        3. For the first time, Pycharm will take some time to load the settings.
        4. Please wait if any process is loading at the bottom of the screen.
        5. Check the Project Interpreter (File -&gt; Settings -&gt; Project Interpreter).
        If this location “(C:\Users\---\AppData\Local\Programs\Python\Python37\python.exe) is
        not presented, then add this ‘python.exe’ from the installed location.
  

## <div align="center">DESCRIPTION</div>

    Step 1: Download Datasets from given bellow link and store into the data_set directory.
    step 2: From  dataset1, read the dataset1 after that preprocessing signal.
    step 4: preprocessing  Data fed into Feature Extraction module
    step 5: after preprocessing data go to  feature extraction. 
            4.1. preprocessing is fed into  "HRV" feature extraction module 
            4.2  preprocessing data is fed into "stft"
            4.3  preprocessing is fed into "mfcc resnet"
            4.4  preprocessing is fed into "stastical feature"
    step 5: Feature are fed into the ("explainable cnn")" model and compared with
             already Existing classification Model and get ACC, sen, spe, pre, rec 
             metrics are stored as .npy file 
    step 6: finally plot the graph from .npy file.


See below for a installation for full documentation on training, testing.

<details open>
<summary>Packages Installation</summary>

```bash
pip install -r requirements.txt
```
</details>



## <div align="center">DATASET</div>	

<b>Dataset1</b><br>	
<i>glugose dataset<b>([ ![img.png](img.png)https://www.openslr.org/12))</b><br></i>	
<br>	
<b>Dataset2</br><i>musan dataset 2 link<br>( https://www.openslr.org/17/![img_1.png](img_1.png))</b><br></i>
<br>	
<b></br><i>dataset 3 link<br>(https://datashare.ed.ac.uk/handle/10283/2791![img_2.png](img_2.png)
)</b><br></i>
<br>	
