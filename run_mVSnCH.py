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
    K = 128
    L = 2*np.pi
    eps_rf = 45.0
    gamma_rf = 0.06678
    n_list = np.array([5, 10, 20, 30, 50, 100, 300, 500, 1000])
    m_list = np.array([8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096])
    ntest = 2000
    lamreg = 0.
    dataset_num = 27
    dir_path = 'datasets/' + str(dataset_num) + '/'
    QUAD_ORDER = 1
    
    # Log start time
    start_total_time = time.time()
    
    # Derived
    hyp_dict = {'m_list':m_list, 'n':n_list, 'K':K, 'ntest':ntest, 'lamreg_init':lamreg, 'quad_order':QUAD_ORDER}
    str_begin = 'RUN SCRIPT for RFM m vs n sweep for Cahn-Hilliards equation.\n'
    save_path = 'experiments/' + str(TODAY) + '/mvsn' + str(exp_num) + '/'
    
    # Begin log
    log_file, stdoutOrigin = fileio_init(save_path, hyp_dict)
    print(str_begin)
    
    # Compute
    e_store = np.zeros([len(n_list), len(m_list)])
    for loop in range(len(n_list)):
        n = n_list[loop]
        print('\n Outer loop, n =', n)
        for ind in range(len(m_list)):
            m = m_list[ind]
            print('Inner loop, m =', m)
            start = time.time() 
            rfm = RandomFeatureModel(K, L, n, m, ntest, lamreg, eps_rf, gamma_rf, dir_path=dir_path)
            rfm.fit()
            etest_temp, _ = rfm.relative_error_test()
            print('Expected relative test error:', etest_temp)
            e_store[loop, ind] = etest_temp
            print('Inner loop time elapsed: ', time.time() - start, 'seconds.') # print run time
    
    # Save relative errors
    np.save(save_path + 'error_mvsn.npy', e_store)
    
    # End log
    print('Total Script Runtime: ', time.time() - start_total_time, 'seconds.') 
    fileio_end(log_file, stdoutOrigin)