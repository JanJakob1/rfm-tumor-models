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
    exp_num = 3
    dataset_num = 27
    n = 256         # FIXED
    m = 256         # 64, 128, 256
    ntest = 2000    # FIXED
    lamreg = 1e-8   # FIXED
    eps_rf = 45.0
    gamma_rf = 0.06678
    L = 2*np.pi
    K_list = [8, 16, 32, 64, 128, 256, 512] #  Ab 1024 übersteigt die Berechnung den vram der GPUs
    
    # Log start time
    start_total_time = time.time()
    
    # Derived
    dir_path='datasets/' + str(dataset_num) + '/'
    hyp_dict = {'m':m, 'n':n, 'K_list':K_list, 'ntest':ntest, 'lamreg_init':lamreg, 'eps_rf':eps_rf, 'gamma_rf':gamma_rf, 'L':L}
    str_begin = 'RUN SCRIPT for RFM grid sweep for Cahn-Hilliards equation.\n'
    save_path = 'experiments/' + str(TODAY) + '/gridsweep' + str(exp_num) + '/'
    
    # Begin log
    log_file, stdoutOrigin = fileio_init(save_path, hyp_dict)
    print(str_begin)
    
    # Compute
    rfm = RandomFeatureModel(8, L, n, m, ntest, lamreg, eps_rf, gamma_rf, dir_path=dir_path)
    e_grid, almodel_grid = rfm.gridsweep(K_list)
    np.save(save_path + 'error_gridsweep.npy', e_grid)
    np.save(save_path + 'al_model_gridsweep.npy', almodel_grid)
    
    # End log
    print('Total Script Runtime: ', time.time() - start_total_time, 'seconds.') 
    fileio_end(log_file, stdoutOrigin)