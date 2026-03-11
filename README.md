#  A Reproduction Attempt based on the Research Finding of 2025 OOPSLA -Guarding the privacy of Label-Only Access to Neural Network Classifiers via Formal Verification conference 

## Overview
This paper focuses on the privacy leakage risk of neural network classifiers under label-only access, and proposes an access mechanism based on individual differential privacy (iDP). Formal verification techniques are introduced to compute a deterministic bound called iDP-DB to minimize access noise.Under a label-only query setting, verify and ensure that the neural network does not leak sensitive information from the training set, while minimizing the loss of classification accuracy while preserving privacy.
## Core Functionalities
Define the formal definition of iDP label access.Introduce iDP Deterministic Bound (iDP-DB) to define the input space that achieves privacy protection without noise.Utilize formal verification (mixed-integer linear programming, hypernetworks, branch-and-bound) to accurately compute iDP-DB.Evaluate on multiple sensitive datasets, showing that it provides privacy guarantees with minimal accuracy loss.
## Download & Installation 
###  Installation Steps 
#### **Step 1:** Install Conda
```
wget https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-x86_64.sh

bash Miniconda3-latest-Linux-x86_64.sh`
source ~/.bashrc
```
**The function of`source ~/.bashrc` : Immediately loads the conda PATH and functions from `.bashrc` in the current terminal. Without this step, conda may not find the commands (because `$PATH` has not been updated).**
#### **Step 2:** activates the environment`conda activate base`
#### **Step 3:** Create a minimal test environment
```
conda tos accept --override-channels --channel https://repo.anaconda.com/pkgs/main

conda tos accept --override-channels --channel https://repo.anaconda.com/pkgs/r
```
#### **Step 4:** Agree to the terms (in bash or `conda config set tos_accept true`)
#### **Step 5:** Create the lucid_min Python 3.9 environment (auto-confirm -y, silent execution -q)
`conda create -n lucid_min python=3.9 -y -q`
#### **Step 6:** Activate the new environment
`conda activate lucid_min`
**Verify the Python version (python 3.9.25)**
`python --version`
**Exit**
`conda deactivate` first time enters base, second time returns to Linux shell
`exit` closes the current shell, exiting the remote SSH, terminal, or terminal emulator window.
#### **Step 7:** Install dependencies
```
conda activate lucid_min
conda install pytorch torchvision torchaudio cpuonly -c pytorch -y
conda install` numpy pandas scikit-learn tqdm -y
```
### Clone the repository
```
git clone https://github.com/ananmkabaha/LUCID.git cd LUCID
cd LUCID
mkdir model
mkdir tmp
```
## Execution
### **Step 1: ** Training the model
**Training the Full Model Only (for inference, takes tens of seconds):**
```powershell
python train.py --dataset adult --model_arch 2x50 --output_dir ./model/ --start 0 --end 0 --epochs 30 --batch_size 1024
python train.py --dataset crypto --model_arch CNN --output_dir ./model/ --start 0 --end 0 --epochs 30 --batch_size 100
```
**Parallel Training with One-Out-of-One Model (for exact iDP-DB, takes longer):**

```powershell
python train_parallel.py --dataset adult --model_arch 2x50 --workers 8 --batch_size 1024 --devices cpu --output_dir ./model/
python train_parallel.py --dataset crypto --model_arch CNN --workers 8 --batch_size 100 --devices cpu --output_dir ./model/
```
#### Training parameter descriptions:
|              |       |   |  |  |        |
|--------------|--------------|---|--|--|-|
|workers       |Number of parallel workers        |
|model_arch    |Network architecture: 2x50 | 2x100 | 4x30 | CNN          |
|dataset Dataset|adult | credit | crypto | twitter|
|devices Training device |cpu or cuda:0,cuda:1,...|
|output_dir    |Model save directory      |
|seed          |Random seed               |
|epochs        |Number of training epochs       |
|batch_size    |Batch size              |

### **Step 2: Calculate iDP-DB Bounds**
**`--backend auto` (default) Automatically switches to approximation mode when Gurobi is not detected:**
```powershell
# Calculate bounds for class 1→2

python Compute_iDP-DB.py --dataset adult --model_arch 2x50 --models_path ./model/ --s 1 --t 2 --backend approx

# Calculate bounds for class 2→1

python Compute_iDP-DB.py --dataset adult --model_arch 2x50 --models_path ./model/ --s 2 --t 1 --backend approx

```
**When the model error rate is high in a certain direction, and the specified quantile result is 0, the script will automatically increase the quantile and print WARNING:**
```
[WARNING] Requested quantile 0.10 gave bound<=0 (model error rate 41.6%) (for this class).

Auto-bumped quantile to 0.42 to ensure a positive bound.

```
#### `Compute_iDP-DB.py` Parameter description: 
|              |              |   |  |  |        |
|--------------|--------------|---|--|--|-|
|dataset Dataset       |adult | credit | crypto | twitter|
|model_arch    |Network architecture: 2x50 | 2x100 | 4x30 | CNN         |
|models_path|Model directory|
|s|Source class (1-based)   |
|t|Target class (1-based)     |
|backend |auto (default) | approx | gurobi              |
|epochs       |Number of training epochs       |
|approx_quantile    |Approximate mode quantile (default 0.10)              |
|device|Device (default cpu)  |
|seed|Random seed     |
### **Step 3: LUCID iDP Protected Inference**
**Concatenate the bounds from the two directions in Step 2 into `b1,b2` and pass them in:**
```powershell
python LUCID_inference.py --dataset adult --model_arch 2x50 --model_path ./model/adult.pth --bounds 0.035,0.010 --eps 1
python LUCID_inference.py --dataset crypto --model_arch CNN --model_path ./model/crypto.pth --bounds 3.19,5.90 --eps 1

```
#### Parameter Description:

|              |              |   |  |  |        |
|--------------|--------------|---|--|--|-|
|model_path    |Full model path|
|model_arch    |Network architecture: 2x50 | 2x100 | 4x30 | CNN         |
|dataset Dataset|adult | credit | crypto | twitter|
|bounds|iDP-DB in both directions bound, format: b1, b2   |
|t|Target class (1-based)     |
|backend |auto (default) | approx | gurobi              |
|eps  |Privacy budget ε (smaller for stronger protection; 0 = strongest privacy)      |
|device   |Running device (default CPU)            |
|seed|Random seed     |
## Result example
```
run_lucid.py --dataset adult --model_arch 2x50 --eps 1
============================================================
[Step 1] Computing iDP-DB bounds  (adult, 2x50)
============================================================

→ Direction  class 1 → class 2
  Samples: 12435  |  Class acc: 90.4%  |  Neg-margin fraction: 9.6%
  Bound (b1) = 0.03542477190494539

→ Direction  class 2 → class 1
  Samples: 3846  |  Class acc: 58.4%  |  Neg-margin fraction: 41.6%
  [WARNING] quantile auto-bumped  0.10 → 0.42
  Bound (b2) = 0.00998370349407192

  --bounds 0.03542477190494539,0.00998370349407192

============================================================
[Step 2] LUCID iDP inference  (ε=1.0)
============================================================
  Test accuracy              : 82.8327%
  Test accuracy (iDP, ε=1.0) : 82.7959%

Done.
```
```
run_lucid.py --dataset crypto --model_arch CNN --eps 1
============================================================
[Step 1] Computing iDP-DB bounds  (crypto, CNN)
============================================================

→ Direction  class 1 → class 2
  Samples: 592  |  Class acc: 97.8%  |  Neg-margin fraction: 2.2%
  Bound (b1) = 3.1924165725708007

→ Direction  class 2 → class 1
  Samples: 608  |  Class acc: 99.8%  |  Neg-margin fraction: 0.2%
  Bound (b2) = 5.901280689239502

  --bounds 3.1924165725708007,5.901280689239502

============================================================
[Step 2] LUCID iDP inference  (ε=1.0)
============================================================
  Test accuracy              : 98.8333%
  Test accuracy (iDP, ε=1.0) : 95.0833%

Done.
```
