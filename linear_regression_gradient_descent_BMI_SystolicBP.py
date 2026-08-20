import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats
import math, copy
import numpy as np


"""
NHANES 2015-2016: BMI vs Systolic Blood Pressure
---------------------------------------------------
Reads BMX_I.xpt and BPX_I.xpt from the SAME FOLDER as this script,
merges them on participant ID (SEQN), keeps BMI and Systolic BP,
drops any row missing either value, then saves + plots the result.

Get both files here and put them next to this script:
  BMX_I.xpt -> https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2015/DataFiles/BMX_I.xpt
  BPX_I.xpt -> https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2015/DataFiles/BPX_I.xpt

Requirements: pip install pandas matplotlib scipy
"""



# 1. Read both files locally
bmx = pd.read_sas("BMX_I.xpt", format="xport")[["SEQN", "BMXBMI"]]
bpx = pd.read_sas("BPX_I.xpt", format="xport")[["SEQN", "BPXSY1"]]

# 2. Merge on participant ID, rename, drop any row missing either value
data = (
    pd.merge(bmx, bpx, on="SEQN")
    .rename(columns={"BMXBMI": "BMI", "BPXSY1": "Systolic_BP"})[["BMI", "Systolic_BP"]]
    .dropna()
)

# 3. Pull the two variables out as plain Python lists, still paired by index
#    (x[i] and y[i] are always the same participant's BMI and Systolic BP)
x = data["BMI"].tolist()
y = data["Systolic_BP"].tolist()

#print(f"Clean paired points: {len(x)}")
#print(data.describe())

# 4. Save the clean two-variable dataset
data.to_csv("BMI_vs_SystolicBP_NHANES_2015-2016.csv", index=False)
#print("Saved: BMI_vs_SystolicBP_NHANES_2015-2016.csv")

# 5. Simple linear regression + scatter plot, now driven by the x/y lists
slope, intercept, r, p, se = stats.linregress(x, y)
#print(f"Systolic_BP = {slope:.3f} * BMI + {intercept:.3f}   (R\u00b2 = {r**2:.3f}, p = {p:.4g})")

plt.scatter(x, y, alpha=0.3, s=15)

#### Machine learning using gradient descent to find the slope and intercept of the line of best fit

x_train = np.array(x)   #features
y_train = np.array(y)   #target value

# --- z-score normalization ---
# Rescales x so it has mean 0 and std 1, which turns the elongated cost
# bowl (BMI ranges ~15-70) into a roughly circular one, letting gradient
# descent use a much larger alpha and converge in far fewer iterations.
x_mean = x_train.mean()
x_std = x_train.std()
x_norm = (x_train - x_mean) / x_std

#Function to calculate the cost
def compute_cost(x, y, w, b):
   
    m = x.shape[0] 
    cost = 0
    
    for i in range(m):
        f_wb = w * x[i] + b
        cost = cost + (f_wb - y[i])**2
    total_cost = 1 / (2 * m) * cost

    return total_cost

def compute_gradient(x, y, w, b): 
    """
    Computes the gradient for linear regression 
    Args:
      x (ndarray (m,)): Data, m examples 
      y (ndarray (m,)): target values
      w,b (scalar)    : model parameters  
    Returns
      dj_dw (scalar): The gradient of the cost w.r.t. the parameters w
      dj_db (scalar): The gradient of the cost w.r.t. the parameter b     
     """
    
    # Number of training examples
    m = x.shape[0]    
    dj_dw = 0
    dj_db = 0
    
    for i in range(m):  
        f_wb = w * x[i] + b 
        dj_dw_i = (f_wb - y[i]) * x[i] 
        dj_db_i = f_wb - y[i] 
        dj_db += dj_db_i
        dj_dw += dj_dw_i 
    dj_dw = dj_dw / m 
    dj_db = dj_db / m 
        
    return dj_dw, dj_db    
    
def gradient_descent(x, y, w_in, b_in, alpha, num_iters, cost_function, gradient_function): 
    """
    Performs gradient descent to fit w,b. Updates w,b by taking 
    num_iters gradient steps with learning rate alpha
    
    Args:
      x (ndarray (m,))  : Data, m examples 
      y (ndarray (m,))  : target values
      w_in,b_in (scalar): initial values of model parameters  
      alpha (float):     Learning rate
      num_iters (int):   number of iterations to run gradient descent
      cost_function:     function to call to produce cost
      gradient_function: function to call to produce gradient
      
    Returns:
      w (scalar): Updated value of parameter after running gradient descent
      b (scalar): Updated value of parameter after running gradient descent
      J_history (List): History of cost values
      p_history (list): History of parameters [w,b] 
      """
    
    # An array to store cost J and w's at each iteration primarily for graphing later
    J_history = []
    p_history = []
    b = b_in
    w = w_in
    
    for i in range(num_iters):
        # Calculate the gradient and update the parameters using gradient_function
        dj_dw, dj_db = gradient_function(x, y, w , b)     

        # Update Parameters using equation (3) above
        b = b - alpha * dj_db                            
        w = w - alpha * dj_dw                            

        # Save cost J at each iteration
        if i<100000:      # prevent resource exhaustion 
            J_history.append( cost_function(x, y, w , b))
            p_history.append([w,b])
        # Print cost every at intervals 10 times or as many iterations if < 10
        if i% math.ceil(num_iters/10) == 0:
            print(f"Iteration {i:4}: Cost {J_history[-1]:0.2e} ",
                  f"dj_dw: {dj_dw: 0.3e}, dj_db: {dj_db: 0.3e}  ",
                  f"w: {w: 0.3e}, b:{b: 0.5e}")
 
    return w, b, J_history, p_history #return w and J,w history for graphing 


# initialize parameters
w_init = 0
b_init = 0
# some gradient descent settings
# alpha can be much larger now that x_norm has mean 0 / std 1
iterations = 1000
tmp_alpha = 1.0e-2
# run gradient descent on the NORMALIZED features
w_final, b_final, J_hist, p_hist = gradient_descent(x_norm, y_train, w_init, b_init, tmp_alpha, 
                                                    iterations, compute_cost, compute_gradient)
print(f"(w,b) found by gradient descent (normalized units): ({w_final:8.4f},{b_final:8.4f})")

# convert w_final, b_final from normalized-x units back to raw BMI units
# Systolic_BP = w_final * ((BMI - x_mean)/x_std) + b_final
#             = (w_final/x_std) * BMI + (b_final - w_final*x_mean/x_std)
w_raw = w_final / x_std
b_raw = b_final - w_final * x_mean / x_std
print(f"(w,b) converted to raw BMI units:       ({w_raw:8.4f},{b_raw:8.4f})")

slope, intercept, r, p, se = stats.linregress(x, y)

x_sorted = sorted(x)
y_line = [slope * xi + intercept for xi in x_sorted]          # scipy linregress line
y_gd   = [w_raw * xi + b_raw for xi in x_sorted]               # gradient descent line (raw units)

plt.scatter(x, y, alpha=0.3, s=15)
plt.plot(x_sorted, y_line, color="red", label=f"scipy: y={slope:.4f}x+{intercept:.4f}")
plt.plot(x_sorted, y_gd, color="green", linestyle="--", label=f"gradient descent: y={w_raw:.4f}x+{b_raw:.4f}")
plt.xlabel("BMI")
plt.ylabel("Systolic BP (mmHg)")
plt.title(f"Systolic BP vs BMI (NHANES 2015-2016, n={len(x)})")
plt.legend()
plt.tight_layout()
plt.savefig("BMI_vs_SystolicBP_scatter.png", dpi=150)
plt.show()