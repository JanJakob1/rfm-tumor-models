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
    exp_num = 1
    dataset_num = 27
    n = 256             # fixed
    m = 512             # fixed
    ntest = 2000        # fixed
    lamreg = 1e-8
    L = 2*np.pi
    eps_rf = 45.0
    gamma_rf = 0.06678
    K_list = [8, 16, 32, 64, 128, 256, 512] #  Ab 1024 übersteigt die Berechnung den vram der GPUs
    dir_path='datasets/' + str(dataset_num) + '/'
    # Log start time
    start_total_time = time.time()
    
    # Derived
    dir_path='datasets/' + str(dataset_num) + '/'
    hyp_dict = {'m':m, 'n':n, 'K_list':K_list, 'ntest':ntest, 'lamreg_init':lamreg, 'eps_rf':eps_rf, 'gamma_rf':gamma_rf, 'L':L}
    str_begin = 'RUN SCRIPT for RFM grid transfer sweep for Cahn-Hilliards equation.\n'
    save_path = 'experiments/' + str(TODAY) + '/gridtransfer' + str(exp_num) + '/'
    
    # Begin log
    log_file, stdoutOrigin = fileio_init(save_path, hyp_dict)
    print(str_begin)
    
    # Compute
    e_store = np.zeros([2, len(K_list), 3])
    trainK = [64, 256]
    for loop in range(len(trainK)):
        rfm = RandomFeatureModel(trainK[loop], L, n, m, ntest, lamreg, eps_rf, gamma_rf, dir_path)
        start = time.time() 
        e_store[loop] = rfm.gridtransfer(trainK[loop], K_list)
        print('Expected relative test error:', e_store[loop])
        print('Time Elapsed: ', time.time() - start, 'seconds.') # print run time
    np.save(save_path + 'error_gridtransfer.npy', e_store)
    
    # End log
    print('Total Script Runtime: ', time.time() - start_total_time, 'seconds.') 
    fileio_end(log_file, stdoutOrigin)