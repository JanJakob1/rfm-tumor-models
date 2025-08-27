import time
import inspect
import numpy as np
import multiprocessing as mp
import matplotlib.pyplot as plt

from scipy import linalg
from RFM_CahnHilliard import RandomFeatureModel, InnerProduct2D, rf_fourier_jax
from solve_cahn_hilliard import solnmap_cahn_hilliard
from utilities.fileio import fileio_init, fileio_end
from utilities.plot_suiteSIAM import Plotter


mp.set_start_method('spawn', force=True)


plotter = Plotter(xlab_str=r'$x$', ylab_str=r'$t$') # set plotter class

# %% Init

TODAY = 20250811
exp_num = 9
dataset_num = 27
QUAD_ORDER = 1
K = 128
L = 2*np.pi
n = 1
m = 1024 * 16 # 1024 * 16 #512, 1024, 2048,  
ntest = 0
lamreg = 0.0

eps_rf = 45.0
gamma_rf = 0.06678

# Log start time
start_total_time = time.time()

# Derived
dir_path = 'datasets/' + str(dataset_num) + '/'
hyp_dict = {'m':m, 'n':n, 'K':K, 'L':L, 'ntest':ntest, 'lamreg':lamreg, 'eps_rf':eps_rf, 'gamma_rf':gamma_rf, 'data_path':dir_path, 'quad_order':QUAD_ORDER, 'cuda':True}
str_begin = 'RUN SCRIPT for showing the convergence of the RFM for the Cahn-Hilliard equation.\n'
save_path = 'experiments/' + str(TODAY) + '/convergence' + str(exp_num) + '/'

# Begin log
log_file, stdoutOrigin = fileio_init(save_path, hyp_dict)


def main():
    print(str_begin)

    # Compute
    start = time.time() 
    rfm = RandomFeatureModel(K, L, n, m, ntest, lamreg, eps_rf, gamma_rf, dir_path=dir_path)
    rfm.fit(order=QUAD_ORDER)
    # e_reg = rfm.regsweep([])
    # e_reg = rfm.regsweep([1e-8])
    print('Time Elapsed: ', time.time() - start, 'seconds.') # print run time
    print('2-norm of coeff:', linalg.norm(rfm.al_model),'; Max coeff:', np.max(np.abs(rfm.al_model)))
    input_train, output_train = rfm.get_trainpairs()

    np.random.seed(None)
  
    a_train = input_train[:, :, 0] # First train input sample
    a_train = np.expand_dims(a_train, axis=-1)  # (m, n, 1)
    
    y_train = output_train[:, :, 0]   # First train output sample
    y_train = np.expand_dims(y_train, axis=-1)  # (m, n, 1)
    
    print(a_train.shape)
    print(y_train.shape)
    print("Predicting train sample 0")
    #y_pred_train = rfm.predict(a_train[:,:,0])
    er_train, y_pred_train = rfm.relative_error(a_train, y_train)
    print("Relative error of train sample 0:", er_train)

    print("Saving data to file...")
    np.save(save_path + 'al_model.npy',rfm.al_model)
    np.save(save_path + 'a_train.npy',a_train)
    np.save(save_path + 'y_train.npy',y_train)
    np.save(save_path + 'y_pred_train.npy', y_pred_train)
    np.save(save_path + 'er_train.npy', er_train)
    print("Data saved to file.")


if __name__ == "__main__":
    main()