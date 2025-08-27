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
exp_num = 3
dataset_num = 25
QUAD_ORDER = 1
K = 256
L = 2*np.pi
n = 512
m = 2048  #512 #2048 * 4#512 #256  #512 #1024
ntest = 1000
lamreg = 0.

eps_rf = 45.0
gamma_rf = 0.06678

# Log start time
start_total_time = time.time()

# Derived
dir_path = 'datasets/' + str(dataset_num) + '/'
hyp_dict = {'m':m, 'n':n, 'K':K, 'L':L, 'ntest':ntest, 'lamreg':lamreg, 'eps_rf':eps_rf, 'gamma_rf':gamma_rf, 'data_path':dir_path, 'quad_order':QUAD_ORDER, 'cuda':True}
str_begin = 'RUN SCRIPT for tuning the RFM for the Cahn-Hilliard equation.\n'
save_path = 'experiments/' + str(TODAY) + '/exp' + str(exp_num) + '/'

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
    #print('2-norm of coeff:', linalg.norm(rfm.al_model),'; Max coeff:', np.max(np.abs(rfm.al_model)))
    input_test, output_test = rfm.get_testpairs()
    input_train, output_train = rfm.get_trainpairs()

    # %% One point test error

    plt.close('all') # close all open figures
    order = QUAD_ORDER
    np.random.seed(None)
    ind_test = np.random.randint(0, rfm.ntest)
    if rfm.tmax == None:
        rfm.tmax = 1
    ind_test = 10

    # Random input
    # Wähle einen einzelnen Test-Sample aus, um den Broadcast-Fehler zu vermeiden
    # Speichere alle Testbeispiele und deren Vorhersagen
    a_test = input_test    # Alle Testbeispiele
    y_test = output_test   # Alle Test-Ausgaben
    y_pred = np.zeros_like(y_test)
    # for i in range(a_test.shape[2]):
    #     print("Predicting test sample", i, "of", a_test.shape[2])
    #     print(a_test.shape)
    #     print(rfm.predict(a_test[:, :, i]).shape)
    #     y_pred[:, :, i] = rfm.predict(a_test[:, :, i])
    print("Predicting test sample 0 of", a_test.shape[2])
    y_pred = rfm.predict(a_test[:,:,0])

    er_test, y_pred = rfm.relative_error(np.expand_dims(a_test[:,:,0], axis=2), np.expand_dims(y_test[:,:,0], axis=2))
    print("Relative error of test sample 0:", er_test)

    a_train = input_train
    y_train = output_train
    y_pred_train = np.zeros_like(y_train)
    #for i in range(a_train.shape[2]):
    i = 0
    print("Predicting train sample", i, "of", a_train.shape[2])
    y_pred_train[:, :, i] = rfm.predict_train(a_train[:, :, i])

    plt.imshow(y_pred[:,:] - y_test[:,:,0], cmap='RdBu_r', origin='lower', aspect='auto', extent=[0, 2*np.pi, 0, 2*np.pi])
    plt.colorbar()
    plt.savefig('rf_ch_showcase_pred_train.pdf')
    plt.show()

    plt.imshow(y_pred, cmap='RdBu_r', origin='lower', aspect='auto', extent=[0, 2*np.pi, 0, 2*np.pi])
    plt.colorbar()
    plt.savefig('rf_ch_showcase_pred_test.pdf')
    plt.show()

    plt.imshow(y_test[:,:,0], cmap='RdBu_r', origin='lower', aspect='auto', extent=[0, 2*np.pi, 0, 2*np.pi])
    plt.colorbar()
    plt.savefig('rf_ch_showcase_test.pdf')
    plt.show()


    print("Saving data to file...")
    np.save(save_path + 'AstarA.npy',rfm.AstarA)
    np.save(save_path + 'AstarY.npy',rfm.AstarY)
    np.save(save_path + 'al_model.npy',rfm.al_model)
    np.save(save_path + 'a_train.npy',a_train)
    np.save(save_path + 'a_test.npy',a_test[:,:,0])
    np.save(save_path + 'y_test.npy',y_test[:,:,0])
    np.save(save_path + 'y_pred.npy',y_pred)
    np.save(save_path + 'y_train.npy',y_train)
    np.save(save_path + 'y_pred_train.npy',y_pred_train)
    print("Data saved to file.")


if __name__ == "__main__":
    main()