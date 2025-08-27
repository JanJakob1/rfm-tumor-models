import os
import sys
import jax
import numpy as np
import numba as nb
import jax.numpy as jnp
import multiprocessing as mp

from jax import config
from jax.lax import psum
from scipy import linalg
from functools import partial
from scipy.integrate import simpson
from joblib import Parallel, delayed
from jax.scipy.integrate import trapezoid
from scipy.fft import fft, ifft, fft2, ifft2
from utilities.activations import sawtooth, relu, elu, selu, softplus, lrelu, sigmoid, tanh


# Enable double precision for numerical stability
config.update("jax_enable_x64", True)


# -----------------------------------------------------------------------------
# External, pure JAX functions (for JIT-compilation)
# -----------------------------------------------------------------------------
def elu(x):
    return jnp.where(x > 0, x, jnp.exp(x) - 1)


def rf_local_jax(a_input, gr_field, eps_rf, gamma_rf, K, mu_y):
    rf = rf_fourier_jax(a=a_input, w=gr_field, eps_rf=eps_rf, gamma_rf=gamma_rf, K=K)
    return rf + mu_y


def act_filter_jax(r, eps, gamma):
    Rk = r * (eps - gamma * r)
    chi = jnp.sqrt(jnp.clip(Rk, 0, None))
    return chi


def rf_fourier_jax(a, w, eps_rf, gamma_rf, K, L=2*jnp.pi):
    h = L / K
    fft_a = jnp.fft.fft2(a)
    fft_w = jnp.fft.fft2(w)
    kx = jnp.fft.fftfreq(K, d=h) * 2 * jnp.pi
    ky = jnp.fft.fftfreq(K, d=h) * 2 * jnp.pi
    KX, KY = jnp.meshgrid(kx, ky)
    K2 = KX**2 + KY**2
    phi_freq = act_filter_jax(K2, eps_rf, gamma_rf) * fft_a * fft_w
    phi_field = jnp.real(1/K * 1/K * jnp.fft.ifft2(phi_freq))
    return elu(phi_field)


@partial(jax.jit, static_argnames=['K', 'm', 'order', 'L', 'eps_rf', 'gamma_rf', 'K_fine', 'mu_y'])
def _jitted_update_step(input_k, output_k, grf_g_k, W, K, m, order, L, eps_rf, gamma_rf, K_fine, mu_y):
    vmap_m = jax.vmap(rf_local_jax, in_axes=(None, 2, None, None, None, None))
    phi_k_transposed = vmap_m(input_k, grf_g_k, eps_rf, gamma_rf, K, mu_y)
    phi_k = jnp.transpose(phi_k_transposed, (1, 2, 0))
    G_k = jnp.einsum('xy,xym,xyl->ml', W, phi_k, phi_k)
    Y_k = jnp.einsum('xy,xy,xym->m', W, output_k, phi_k)
    return G_k, Y_k


@partial(jax.jit, static_argnames=['eps_rf', 'gamma_rf', 'K', 'mu_y'])
def predict_jax_parallel(a_input, al_model, grf_g, eps_rf, gamma_rf, K, mu_y):
    """
    This function computes the prediction for all 'm' features in parallel on the GPU.
    """
    vmapped_rf = jax.vmap(rf_local_jax, in_axes=(None, 2, None, None, None, None))
    rf_outputs = vmapped_rf(a_input, grf_g, eps_rf, gamma_rf, K, mu_y)
    output = jnp.einsum('j,jxy->xy', al_model, rf_outputs)
    return output


# -----------------------------------------------------------------------------
# External worker functions (for joblib parallelization)
# -----------------------------------------------------------------------------
def run_computation_on_gpu(device_id, n_indices_chunk, input_train, output_train, grf_g, K, m, order, L, eps_rf, gamma_rf, K_fine, mu_y):
    """
    Worker function for joblib. Sets the visible GPU and runs the
    memory-efficient single-GPU calculation for a part of the data.
    """
    # IMPORTANT: Each process must only see one GPU!
    os.environ['CUDA_VISIBLE_DEVICES'] = str(device_id)
    h = L / (K - 1)
    if order == 1:
        w1d = jnp.full(K, h); w1d = w1d.at[0].set(h/2).at[-1].set(h/2)
        W = jnp.outer(w1d, w1d)
    else:
        w1d = jnp.array([1,4,2]*((K-1)//2)+[1])*h/3; W = jnp.outer(w1d, w1d)
    AstarA_local = jnp.zeros((m, m))
    AstarY_local = jnp.zeros(m)
    for k in n_indices_chunk:
        input_k = input_train[:, :, k]
        output_k = output_train[:, :, k]
        G_k, Y_k = _jitted_update_step(input_k, output_k, grf_g, W, K, m, order, L, eps_rf, gamma_rf, K_fine, mu_y)
        AstarA_local += G_k
        AstarY_local += Y_k
        AstarA_local.block_until_ready()
    return np.array(AstarA_local), np.array(AstarY_local)


# -----------------------------------------------------------------------------
# The RandomFeatureModel class
# -----------------------------------------------------------------------------
class RandomFeatureModel:
    '''
    Class implementation of the random feature model for the Cahn-Hilliard's equation solution map in 2 dimensions. Requires params.npy, data.npy files in datasets directory.
    '''
    def __init__(self, K=256, L=2*np.pi, n=1024, m=512, ntest=4000, lamreg=0, eps_rf = 30.0, gamma_rf = 0.09, dir_path='/cahn_hilliard_outputs/', new_seed=None):
        '''
        Arguments:
            K:              (int), number of mesh points in one spatial direction (one plus a power of two)
            
            L:              (float), length of the domain in one direction
            
            n:              (int), number of data (max: 1024)
            
            m:              (int), number of random features (max: 1024)
            
            ntest:          (int), number of test points (max: 5000)
            
            lamreg:         (float), regularization/penalty hyperparameter strength

            eps_rf:         (float), Instability constant for the activation function

            gamma_rf:       (float), Parameter for higher k values in the activation function
                        
            dir_path:      (str), path to desired data directory
            
            new_seed:       (int), new rng seed for randomizing the selection of train/test pairs
            

        Attributes:
            [arguments]:    (various), see `Arguments'' above for description

            K_fine:         (int), number of high resolution mesh points (one plus a power of two)
            
            nu:             (float), true viscosity for Burgers' PDE
            
            grf_g:          (K, K, m, 2), precomputed Gaussian random fields 
                        
            n_max:          (int), max number of data (max: 1024)
            
            m_max:          (int), max number of random features (max: 1024)
            
            ntest_max:      (int), max number of test points (max: 5000)
            
            rngseed:        (int), fixed seed for random number generator used in MATLAB
            
            tau_a:          (float), inverse length scale (20, 5, 3)
            
            al_a:           (float), regularity (3, 3.5, 2)
            
            tau_g:          (float), inverse length scale (default: 15, 7.5)
            
            al_g:           (float), regularity (default: 2, 2)
            
            al_model:       (m,) numpy array, random feature model expansion coefficents/parameters to be learned
            
            AstarA:         (m, m) numpy array, normal equation matrix
            
            AstarY:         (m,), RHS in normal equations
            
            X, Y:           (K, K), coordinate grids in physical space
        '''
        
        # From input arguments 
        self.K = K
        self.L = L
        self.n = n
        self.m = m
        self.ntest = ntest
        self.lamreg = lamreg # hyperparameter
        self.eps_rf = eps_rf # hyperparameter
        self.gamma_rf = gamma_rf # hyperparameter  
        self.dir_path = dir_path
        
        # Read from the parameter file
        P = np.load(dir_path + 'params.npy', allow_pickle=True) # load dictionary
        self.K_fine = P.item().get('K')
        self.W_ch = P.item().get('W')
        self.M_ch = P.item().get('M')
        self.kappa_ch = P.item().get('kappa')
        self.n_max = P.item().get('n')
        self.m_max = P.item().get('m')
        self.ntest_max = P.item().get('ntest')
        self.rndseed = P.item().get('seed')
        self.tau_a = P.item().get('tau_a')
        self.al_a = P.item().get('al_a')
        self.tau_g = P.item().get('tau_g')
        self.al_g = P.item().get('al_g')
        self.tmax = P.item().get('T')

        # Initialize the mean and standard deviation of the input and output data
        self.mu_a_train = 0
        self.sigma_a_train = 1
        self.mu_a_test = 0
        self.sigma_a_test = 1
        self.mu_y_train = 0
        self.sigma_y_train = 1
        self.mu_y_test = 0
        self.sigma_y_test = 1
        
        # Set random seed
        np.random.seed(self.rndseed)
        if new_seed is not None:
            np.random.seed(new_seed)
        self.slice_grf = np.random.choice(self.m_max, self.m, replace=False)
        self.slice_n = np.random.choice(self.n_max, self.n, replace=False)
        self.slice_ntest = np.random.choice(self.ntest_max, self.ntest, replace=False)
        
        # Read from data file and downsample
        width_subsample = round((self.K_fine)/(self.K))
        slice_subsample = np.arange(0, self.K_fine, width_subsample)
        
        # Initialize the randomly drawn theta space
        self.grf_g = np.memmap(self.dir_path + 'grftheta_efficient.mmap', dtype=np.float64, mode='r', shape=(self.K_fine, self.K_fine, self.m_max))[0:self.K, 0:self.K, 0:self.m]

        # Non-input argument attributes of RFM
        self.al_model = np.zeros(self.m)
        self.AstarA = 0 # init to zero now
        self.AstarY = 0 # init to zero now
        

    def fit(self, order=1):
        input_train, output_train = self.get_trainpairs()
        num_devices = jax.local_device_count()

        # Split the index range of n
        n_indices = np.arange(self.n)
        chunks = np.array_split(n_indices, num_devices)
      
        ctx = mp.get_context('spawn')
        # Start parallel execution
        # backend="multiprocessing" is important for process isolation
        print(f"Start {num_devices} parallel processes with joblib...")
        results = Parallel(n_jobs=num_devices, backend="multiprocessing", context=ctx)(
            delayed(run_computation_on_gpu)(
                i, # device_id
                chunks[i], # assigned indices
                input_train,
                output_train,
                self.grf_g, # memmap is passed safely
                self.K, self.m, order, self.L, self.eps_rf, self.gamma_rf, self.K_fine, self.mu_y_train
            ) for i in range(num_devices)
        )
        
        # Summing results of the processes
        print("All parallel processes finished. Summing results...")
        AstarA_final = np.zeros((self.m, self.m))
        AstarY_final = np.zeros(self.m)
        for res_A, res_Y in results:
            AstarA_final += res_A
            AstarY_final += res_Y

        # Final calculation with the summed results
        # Important: Convert the final arrays back to JAX arrays for the last operation
        AstarA_final_jax = jnp.array(AstarA_final)
        AstarY_final_jax = jnp.array(AstarY_final)
        
        def solve_pinv(A, b):
            return jnp.linalg.pinv(A) @ b
        def solve_regularized(A, b):
            return jnp.linalg.solve(A + self.lamreg * jnp.eye(self.m), b)

        # This last calculation can run on a single GPU
        al_model = jax.jit(jax.lax.cond, static_argnames=['true_fun', 'false_fun'])(
            self.lamreg == 0, solve_pinv, solve_regularized, AstarA_final_jax, AstarY_final_jax
        )

        # Assign results to the class attributes
        print("Final calculation finished. Assigning results...")
        self.al_model = np.array(al_model)
        self.AstarA = AstarA_final
        self.AstarY = AstarY_final

    def compose(self, n_comp, input_func):
        y = self.predict(input_func)
        for comp in range(n_comp):
            y = self.predict(y)
        return y

    # def predict(self, a_input):
    #     output = np.zeros((self.K, self.K))
    #     for j in range(self.m):
    #         output = output + self.al_model[j]*self.rf_local(a_input, self.grf_g[:,:,j])
    #     return output

    def predict(self, a_input):
        """
        Evaluate random feature model on a given coefficent function ``a''.
        Wrapper for the parallelized JAX-predict function.
        """
        a_input_jax = jnp.asarray(a_input)
        al_model_jax = jnp.asarray(self.al_model)
        grf_g_jax = jnp.asarray(self.grf_g)
        prediction = predict_jax_parallel(a_input_jax, al_model_jax, grf_g_jax, self.eps_rf, self.gamma_rf, self.K, self.mu_y_train)
        return np.array(prediction)

    def predict_train(self, a_input):
        '''
        Evaluate random feature model on a given coefficent training sample ``a_{ind_a}'' (precomputed).
        '''
        return self.predict(a_input)

    def get_trainpairs(self):
        '''
        Extract train input/output pairs as a 2-tuple.
        '''
        width_subsample = round((self.K_fine - 1)/(self.K - 1))
        slice_subsample = np.arange(0, self.K_fine, width_subsample)
        train_temp = np.load(self.dir_path + 'train.npy')
        input_train = train_temp[:,:,:,0][np.ix_(slice_subsample, slice_subsample, self.slice_n)].astype(np.float64) 
        output_train = train_temp[:,:,:,1][np.ix_(slice_subsample, slice_subsample, self.slice_n)].astype(np.float64)
        a_all = input_train
        y_all = output_train
        self.mu_a_train    = a_all.mean()
        self.sigma_a_train = a_all.std(ddof=0)
        self.mu_y_train    = y_all.mean()
        self.sigma_y_train = y_all.std(ddof=0)
        input_train = (input_train - self.mu_a_train) / self.sigma_a_train
        del train_temp
        return (input_train, output_train)
    
    def get_testpairs(self):
        '''
        Extract test input/output pairs as a 2-tuple.
        '''
        width_subsample = round((self.K_fine - 1)/(self.K - 1))
        slice_subsample = np.arange(0, self.K_fine, width_subsample)
        test_temp = np.load(self.dir_path + 'test.npy') # Was ist das?
        input_test = test_temp[:,:,:,0][np.ix_(slice_subsample, slice_subsample, self.slice_ntest)].astype(np.float64) 
        output_test = test_temp[:,:,:,1][np.ix_(slice_subsample, slice_subsample, self.slice_ntest)].astype(np.float64)        
        a_all = input_test
        y_all = output_test
        self.mu_a_test    = a_all.mean()
        self.sigma_a_test = a_all.std(ddof=0)
        self.mu_y_test    = y_all.mean()
        self.sigma_y_test = y_all.std(ddof=0)
        input_test = (input_test - self.mu_a_test) / self.sigma_a_test
        del test_temp
        return (input_test, output_test) 
    
    def get_inputoutputpairs(self):
        '''
        Extract train and test input/output pairs as a 4-tuple.
        '''
        return self.get_trainpairs() + self.get_testpairs()
    
    def rf_local(self, a_input, gr_field):
        return rf_local_jax(a_input, gr_field, self.eps_rf, self.gamma_rf, self.K, self.mu_y_train)

    def relative_error(self, input_tensor, output_tensor, order=1):
            '''
            Compute the expected relative error on an arbitrary set of input/output pairs.
            '''
            ip = InnerProduct2D(1/(self.K - 1), order)
            er = 0
            num_samples = input_tensor.shape[-1]
            for i in range(num_samples):
                y_i = output_tensor[:,:,i]
                y_pred = self.predict(input_tensor[:,:,i])
                resid = np.abs(y_i - y_pred)
                er += np.sqrt(ip.L2(resid, resid)/ip.L2(y_i, y_i))
            er /= num_samples
            return er, y_pred
          
    def relative_error_test(self, order=1):
        '''
        Compute the expected relative error and Bochner error on the test set.
        '''
        input_tensor, output_tensor = self.get_testpairs()
        ip = InnerProduct2D(1/(self.K - 1), order)
        er = 0
        boch_num = 0
        boch_den = 0
        num_samples = input_tensor.shape[-1]
        for i in range(num_samples):
            y_i = output_tensor[:,:,i]
            resid = np.abs(y_i - self.predict(input_tensor[:,:,i]))
            num = ip.L2(resid, resid)
            den = ip.L2(y_i, y_i)
            er += np.sqrt(num/den)
            boch_num += num
            boch_den += den
        er /= num_samples
        er_bochner = np.sqrt(boch_num/boch_den)
        return er, er_bochner
    
    def relative_error_train(self, order=1):
        '''
        Compute the expected relative error and Bochner error on the training set (using pre-computed random features).
        '''
        width_subsample = round((self.K_fine - 1)/(self.K - 1))
        slice_subsample = np.arange(0, self.K_fine, width_subsample)
        input_tensor = np.load(self.dir_path + 'train.npy')[:,:,:,0][np.ix_(slice_subsample, slice_subsample, self.slice_n)].astype(np.float64)
        output_tensor = np.load(self.dir_path + 'train.npy')[:,:,:,1][np.ix_(slice_subsample, slice_subsample, self.slice_n)].astype(np.float64)
        ip = InnerProduct2D(1/(self.K - 1), order)
        er = 0
        boch_num = 0
        boch_den = 0
        num_samples = output_tensor.shape[-1]
        for i in range(num_samples):
            y_i = output_tensor[:,:,i]
            resid = np.abs(y_i - self.predict_train(input_tensor[:,:,i]))
            num = ip.L2(resid, resid)
            den = ip.L2(y_i, y_i)
            er += np.sqrt(num/den)
            boch_num += num
            boch_den += den
        er /= num_samples
        er_bochner = np.sqrt(boch_num/boch_den)
        return er, er_bochner

    def regsweep(self, lambda_list=[1e-6, 1e-7, 1e-8, 1e-9, 1e-10]):
        '''
        Regularization hyperparameter sweep. Requires model to be fit first at least once. Updates model parameters to best performing ones.
        Input:
            lambda_list: (list), list of lambda values
        Output:
            er_store : (len(lambda_list), 5) numpy array, error storage
        '''
        if isinstance(self.AstarA, int):
            sys.exit("ERROR: Model must be trained at least once before calling ``regsweep''. ")
            return None
        
        al_list = [] # initialize list of learned coefficients
        al_list.append(self.al_model)
        er_store = np.zeros([len(lambda_list)+1, 5]) # lamreg, e_train, b_train, e_test, b_test
        er_store[0, 0] = self.lamreg
        print('Running \lambda =', er_store[0, 0])
        er_store[0, 1:3] = self.relative_error_train()
        er_store[0, 3:] = self.relative_error_test()
        print('Expected relative error (Train, Test):' , (er_store[0, 1], er_store[0, 3]))
        
        for loop in range(len(lambda_list)):
            reg = lambda_list[loop]
            er_store[loop + 1, 0] = reg 
            print('Running \lambda =', reg)
            # Solve linear system
            if reg == 0:
                self.al_model = linalg.pinv(self.AstarA)@self.AstarY
            else:
                self.al_model = linalg.solve(self.AstarA + reg*np.eye(self.m), self.AstarY, assume_a='sym')
            al_list.append(self.al_model)
            # Training error
            er_store[loop + 1, 1:3] = self.relative_error_train()
            # Test error
            er_store[loop + 1, 3:] = self.relative_error_test()
            # Print
            print('Expected relative error (Train, Test):' , (er_store[loop + 1, 1], er_store[loop + 1, 3]))
        
        # Find lambda with smallest test error and update class regularization attribute
        ind_arr = np.argmin(er_store, axis=0)[3] # smallest test index
        self.lamreg = er_store[ind_arr, 0]
        # Update model parameter class attribute corresponding to best lambda
        self.al_model = al_list[ind_arr]
        return er_store, al_list

    def hyperparamsweep(self, eps_rf_list=[25, 30, 35, 40, 45, 50, 55, 60, 65, 70], gamma_rf_list=[0.06674, 0.06675, 0.06676, 0.06677, 0.06678, 0.06679, 0.06680, 0.06681, 0.06682, 0.06683]):
        '''
        Hyperparameter sweep. Requires model to be fit first at least once. Updates model parameters to best performing ones.
        Input:
            eps_rf_list: (list), list of eps_rf values
            gamma_rf_list: (list), list of gamma_rf values
        Output:
            er_store : (len(eps_rf_list), len(gamma_rf_list), 5) numpy array, error storage
        '''
        if isinstance(self.AstarA, int):
            sys.exit("ERROR: Model must be trained at least once before calling ``hyperparamsweep''. ")
            return None
        
        al_list = np.zeros([len(eps_rf_list), len(gamma_rf_list), self.m]) # initialize list of learned coefficients
        er_store = np.zeros([len(eps_rf_list), len(gamma_rf_list), 5]) # lamreg, e_train, b_train, e_test, b_test
        
        for eps_ind in range(len(eps_rf_list)):
            eps_rf = eps_rf_list[eps_ind]
            print('Running \eps_rf =', eps_rf)
            for gamma_ind in range(len(gamma_rf_list)):
                gamma_rf = gamma_rf_list[gamma_ind]
                er_store[eps_ind, gamma_ind, 0] = gamma_rf 
                print('Running \gamma_rf =', gamma_rf)
                rfm = RandomFeatureModel(self.K, self.L, self.n, self.m, self.ntest, self.lamreg, eps_rf, gamma_rf, self.dir_path)
                rfm.fit()   
                al_list[eps_ind, gamma_ind, :] = rfm.al_model
                # Training error
                er_store[eps_ind, gamma_ind, 1:3] = rfm.relative_error_train()
                # Test error
                er_store[eps_ind, gamma_ind, 3:] = rfm.relative_error_test()
                # Print
                print('Expected relative error (Train, Test):' , (er_store[eps_ind, gamma_ind, 1], er_store[eps_ind, gamma_ind, 3]))
        
        # Find lambda with smallest test error and update class regularization attribute
        ind_arr = np.unravel_index(np.argmin(er_store[:,:,3]), er_store.shape[:2]) # smallest test index
        self.gamma_rf = er_store[ind_arr[0], ind_arr[1], 0]
        self.eps_rf = er_store[ind_arr[0], ind_arr[1], 0]
        # Update model parameter class attribute corresponding to best lambda
        self.al_model = al_list[ind_arr[0], ind_arr[1], :]
        return er_store, al_list

    def gridsweep(self, K_list=[16, 32, 64, 128, 256, 512, 1024], quad_order=1):
        '''
        Grid sweep to show mesh invariant relative error. K_list must be 1 plus powers of two.
        '''
        er_store = np.zeros([len(K_list), 5]) # 5 columns: K, e_train, b_train, e_test, b_test
        almodel_store = np.zeros([len(K_list), self.m])
        for loop in range(len(K_list)):
            K = K_list[loop]
            er_store[loop,0] = K
            print('Running grid size K =', K)
            # Train
            rfm = RandomFeatureModel(K, self.L, self.n, self.m, self.ntest, self.lamreg, self.eps_rf, self.gamma_rf, self.dir_path)
            rfm.fit(quad_order)
            almodel_store[loop, :] = rfm.al_model
            # Train error
            er_store[loop, 1:3] = rfm.relative_error_train(quad_order)
            print('Training done...')
            # Test error
            er_store[loop, 3:] = rfm.relative_error_test(quad_order)
            # Print
            print('Expected relative error (Train, Test):' , (er_store[loop, 1], er_store[loop, 3])) 
            # rfm.al_model = almodel_store[loop, :]
            # print(rfm.relative_error_test())
        return er_store, almodel_store

    def gridtransfer(self, K_train, K_list, quad_order=1):
        '''
        Grid sweep to show mesh invariant relative error. K_list must be 1 plus powers of two.
        '''
        er_store = np.zeros([len(K_list), 3]) # 5 columns: K, e_test, b_test
        print('Training grid size K =', K_train)
        # Da 'K_list' ein list-Objekt ist, kann man nicht 'where' verwenden. Stattdessen suchen wir den Index direkt:
        idx = K_list.index(K_train)
        print(idx)
        al_model_train = np.load(self.dir_path + 'al_model_gridsweep.npy')[idx, :]
        for ind in range(len(K_list)):
            K = K_list[ind]
            print('Testing on grid size K =', K)
            rfm = RandomFeatureModel(K, self.L, self.n, self.m, self.ntest, self.lamreg, self.eps_rf, self.gamma_rf, self.dir_path)
            rfm.fit(quad_order)
            rfm.al_model = al_model_train
            etest_temp = rfm.relative_error_test()
            print('Expected relative test error:', etest_temp)
            er_store[ind, 0] = K
            er_store[ind, 1:] = etest_temp
        return er_store

    def relative_error_timeupscale_test(self, n_comp, order=1):
        '''
        Compute the expected relative error from timeupscaling on the test set.
        '''
        input_tensor, output_tensor = self.get_testpairs() # test pairs
        ip = InnerProduct2D(1/(self.K - 1), order)
        er = 0
        num_samples = input_tensor.shape[-1]
        for i in range(num_samples):
            y_i = output_tensor[:,:,i]
            resid = np.abs(y_i - self.compose(n_comp, input_tensor[:,:,i]))
            num = ip.L2(resid, resid)
            den = ip.L2(y_i, y_i)
            er += np.sqrt(num/den)
        er /= num_samples
        return er


class InnerProduct2D:
    '''
    Class implementation of L^2, H^1, and H_0^1 inner products from samples of data on [0,1].
    Reference: https://stackoverflow.com/questions/50440592/is-there-any-good-way-to-optimize-the-speed-of-this-python-code
    '''
    def __init__(self, h, ORDER=1):
        '''
        Initializes the class. 
        Arguments:
            h:          Mesh size in one spatial direction.
            
            ORDER:      The order of accuracy of the numerical quadrature: [1] for trapezoid rule, [2] for Simpson's rule.

        Parameters:
            h:          (float), Mesh size in x direction.

            order:      (int), The order of accuracy of the numerical quadrature: [1] for trapezoid rule, [2] for Simpson's rule.
                
            quad_type:  (str), Type of numerical quadrature chosen.
        '''   
        self.h = h
        self.order = ORDER
        if ORDER == 1: # trapezoid
            self.quad_type = 'trapezoid'
        else: # simpson
            self.quad_type = 'simpson'
            def L2_simp(F, G):
                '''
                L^2 inner product
                '''
                return InnerProduct2D.simps_static(F*G, dx=h)
            
            def H01_simp(F, G):
                '''
                H_0^1 inner product
                '''
                Fx = np.gradient(F, h, edge_order=2)
                Gx = np.gradient(G, h, edge_order=2)
                return InnerProduct2D.simps_static(Fx*Gx, dx=h)
            
            self.L2 = L2_simp
            self.H01 = H01_simp
                  
    @staticmethod
    @nb.njit
    def trapz2D_static(U, h):
        '''
        2D trapezoid rule 
        '''
        return np.trapz(np.trapz(U, dx=h), dx=h)
        
    @staticmethod
    @nb.njit()
    def simps_static(y, dx):
        '''
        Simpson's rule
        '''
        s = y[0] + y[-1]
        n = y.shape[0]//2
        for i in range(n-1):
            s += 4*y[i*2 + 1]
            s += 2*y[i*2 + 2]
        s += 4*y[(n-1)*2 + 1]
        return (dx/3)*s
        
    def L2(self, F, G):
        '''
        L^2 inner product
        '''
        return InnerProduct2D.trapz2D_static(F*G, self.h)

    def H01(self, F, G):
        '''
        H_0^1 inner product
        '''
        Fx = np.gradient(F, self.h, edge_order=2)
        Gx = np.gradient(G, self.h, edge_order=2)
        return InnerProduct2D.trapz2D_static(Fx*Gx, self.h)
    
    def H1(self, F, G):
        '''
        H^1 inner product
        '''
        return self.L2(F, G) + self.H01(F, G)