import numpy as np
import time
import matplotlib.pyplot as plt

from GRF import GaussianRandomField
from solve_cahn_hilliard import solnmap_cahn_hilliard
from utilities.fileio import fileio_init, fileio_end


def write_data(dir_name, n, m, ntest, L, K, W, M, kappa, c0, noise, tau_a, tau_g, al_a, al_g, seed, T, dt):
    
    # Initialization
    np.random.seed(seed)
    print('End init., begin writing...')
    
    # Form Gaussian random fields for the random feature mappings and write to file
    # tau_g ist die inverse Längenskala für die zufälligen Merkmale
    # al_g ist die Regularität/Glattheit für die zufälligen Merkmale
    # grf_rf = GaussianRandomField(tau_g, al_g, bc=2)
    
    #theta_g = np.random.standard_normal((K, K, m, 2)).astype(np.float64)     # features (two GRFs for each j=1,..,m)
    
    # grf_g = np.zeros(theta_g.shape)                     # GRF data structure
    # for i in range(m):
    #     print(f"Drawing GRF {i} of {m}")
    #     grf_g[:, :, i, 0] = grf_rf.draw(theta_g[:, :, i, 0])
    #     grf_g[:, :, i, 1] = grf_rf.draw(theta_g[:, :, i, 1])

    #np.save(dir_name + 'grftheta.npy', theta_g)
    #del theta_g # grf_rf
    #print('Finished with: GRF data.')

    # Form training data and write to file
    # grf_a = GaussianRandomField(tau_a, al_a, bc=2)
    theta_a = c0 + noise * np.random.standard_normal((K, K, n))
    input_train = np.zeros((K, K, n))
    output_train = np.zeros((K, K, n))
    train = np.zeros((K, K, n, 2))
    for i in range(n):
        print(f"Drawing GRF {i} of {n} for training")
        input_train[:, :, i] = theta_a[:, :, i].astype(np.float64)
        output_train[:, :, i] = solnmap_cahn_hilliard(input_train[:, :, i], L=L, N=K, W=W, M=M, kappa=kappa, T=T, dt=dt).astype(np.float64)  
    del theta_a
    train[:, :, :, 0] = input_train
    del input_train
    train[:, :, :, 1] = output_train
    del output_train
    np.save(dir_name + 'train.npy', train)
    del train
    print('Finished with: Training data.')

    # Form testing/validation data and write to file
    theta_a_test = c0 + noise * np.random.standard_normal((K, K, ntest))
    input_test = np.zeros((K, K, ntest))
    output_test = np.zeros((K, K, ntest))
    test = np.zeros((K, K, ntest, 2))
    for i in range(ntest):
        print(f"Drawing GRF {i} of {ntest} for testing")
        input_test[:, :, i] = theta_a_test[:, :, i]
        output_test[:, :, i] = solnmap_cahn_hilliard(input_test[:, :, i], L=L, N=K, W=W, M=M, kappa=kappa, T=T, dt=dt)
    del theta_a_test
    test[:, :, :, 0] = input_test
    del input_test
    test[:, :, :, 1] = output_test
    del output_test
    np.save(dir_name + 'test.npy', test)
    del test
    print('Finished with: Testing data.')

    # End
    print('Finished with: All data. End program.')
    return


if __name__ == "__main__":
    # Log start time
    start_total_time = time.time() 
    
    # USER INPUT: PARAMETERS
    dataset_num = 27     # dataset number in file directory
    
    # Random feature model hyperparameters
    n = 2048            # number of train data (default: 1024)
    m = 2048 * 16       # number of random features (default: 1024)
    ntest = 5000        # number of test data (default: 5000)
    
    # PDE problem setup
    T = 5.0             # final time t=T (default: 1, 0.33, 0.5, 0.75)
    dt = 0.1            # time step size
    L = 2*np.pi
    K = 1024            # spatial grid size (default: 1024 for high resolution)
    W = 2.0             # W parameter
    M = 3.0             # mobility
    kappa = 2.5         # gradient coefficient
    c0 = 0.5            # average concentration at t=0
    noise = 0.05

    # Input measure
    tau_a = 7          # inverse length scale (default: 10, 7)
    al_a = 2.5          # regularity (default: 2.5, 2.5)
    
    # Measure for random feature map
    tau_g = 5         # inverse length scale (default: 7.5, 10, 5, 4)
    al_g = 2          # regularity (default: 1.8, 2, 2, 2)
    
    # Random seeding
    seed = 1234321 + dataset_num         # fixed seed for random number generator
    
    ################# BEGIN DATA GENERATION #################
    dir_name = 'datasets/' + str(dataset_num) + '/'
    log_str = 'This is a RUN SCRIPT for Hahn-Hilliards solution map data generation.\n'
    hyp_dict = {'n':n, 'm':m, 'ntest':ntest, 'K':K, 'W':W, 'M':M, 'kappa':kappa, 'c0':c0, 'noise':noise, 'tau_a':tau_a, 'tau_g':tau_g, 'al_a':al_a, 'al_g':al_g, 'seed':seed, 'T':T}
    
    # Begin log
    log_file, stdoutOrigin = fileio_init(dir_name, hyp_dict)
    print(log_str)
    
    # Save parameter dictionary to numpy array file
    # Reference: https://stackoverflow.com/questions/40219946/python-save-dictionaries-through-numpy-save
    np.save(dir_name + 'params.npy', hyp_dict)
    write_data(dir_name, n, m, ntest, L, K, W, M, kappa, c0, noise, tau_a, tau_g, al_a, al_g, seed, T, dt)

    # End log
    print('Total data generation time:', time.time() - start_total_time, 'seconds.') 
    fileio_end(log_file, stdoutOrigin)
    ################# END DATA GENERATION #################
