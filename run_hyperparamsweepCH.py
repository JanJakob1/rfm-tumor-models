"""
A run script for RFM grid resolution sweep for Cahn-Hilliards equation.
"""

import time
import numpy as np
import multiprocessing as mp

# Custom imports to this file
from RFM_CahnHilliard import RandomFeatureModel
from utilities.fileio import fileio_init, fileio_end


mp.set_start_method('spawn', force=True)


# Run main script
if __name__ == "__main__":
    
    # USER INIT
    TODAY = 20250811
    exp_num = 2
    dataset_num = 27
    eps_rf = 45.0
    gamma_rf = 0.06678
    n = 256        
    m = 512         
    ntest = 2000    
    eps_rf_list = [25, 30, 35, 40, 45, 50, 55, 60]
    gamma_rf_list = [0.05, 0.1, 0.15, 0.2, 0.25]
    lamreg = 1e-6
    L = 2*np.pi
    K = 128
    
    # Log start time
    start_total_time = time.time()
    
    # Derived
    dir_path='datasets/' + str(dataset_num) + '/'
    hyp_dict = {'m':m, 'n':n, 'K':K, 'ntest':ntest, 'lamreg_init':lamreg, 'eps_rf':eps_rf, 'gamma_rf':gamma_rf, 'L':L}
    str_begin = 'RUN SCRIPT for RFM hyperparameter sweep for Cahn-Hilliards equation.\n'
    save_path = 'experiments/' + str(TODAY) + '/hyperparamsweep' + str(exp_num) + '/'
    
    # Begin log
    log_file, stdoutOrigin = fileio_init(save_path, hyp_dict)
    print(str_begin)
    
    # Compute
    rfm = RandomFeatureModel(K, L, n, m, ntest, lamreg, eps_rf, gamma_rf, dir_path=dir_path)
    rfm.fit()
    e_grid, almodel_grid = rfm.hyperparamsweep(eps_rf_list, gamma_rf_list)
    np.save(save_path + 'error_hyperparamsweep.npy', e_grid)
    np.save(save_path + 'al_model_hyperparamsweep.npy', almodel_grid)

    # End log
    print('Total Script Runtime: ', time.time() - start_total_time, 'seconds.') 
    fileio_end(log_file, stdoutOrigin)