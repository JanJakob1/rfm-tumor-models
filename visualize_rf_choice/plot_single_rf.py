import numpy as np
import matplotlib.pyplot as plt

#from GRF import GaussianRandomField as GRF

SMALL_SIZE = 8
MEDIUM_SIZE = 14
BIGGER_SIZE = 16

plt.rc('font', size=MEDIUM_SIZE)          # controls default text sizes
plt.rc('axes', titlesize=MEDIUM_SIZE)     # fontsize of the axes title
plt.rc('axes', labelsize=MEDIUM_SIZE)    # fontsize of the x and y labels
plt.rc('xtick', labelsize=MEDIUM_SIZE-1)    # fontsize of the tick labels
plt.rc('ytick', labelsize=MEDIUM_SIZE-1)    # fontsize of the tick labels
plt.rc('legend', fontsize=MEDIUM_SIZE)    # legend fontsize
#plt.rc('figure', titlesize=BIGGER_SIZE)  # fontsize of the figure title


dir_path = '../datasets/27/'


def elu(x):
    return np.where(x > 0, x, np.exp(x) - 1)


def rf_local(a_input, gr_field, eps_rf, gamma_rf, K, mu_y):
    rf = rf_fourier(a=a_input, w=gr_field, eps_rf=eps_rf, gamma_rf=gamma_rf, K=K)
    return rf + mu_y


def act_filter(r, eps, gamma):
    Rk = r * (eps - gamma * r)
    chi = np.sqrt(np.clip(Rk, 0, None))
    #chi = np.sqrt(np.clip(Rk, 0, None)) 
    chi[(r >= 0) & (r <= 450)] = 0
    return chi


def rf_fourier(a, w, eps_rf, gamma_rf, K, L=2*np.pi):
    h = L / K
    fft_a = np.fft.fft2(a)
    fft_w = np.fft.fft2(w)
    kx = np.fft.fftfreq(K, d=h) * 2 * np.pi
    ky = np.fft.fftfreq(K, d=h) * 2 * np.pi
    KX, KY = np.meshgrid(kx, ky)
    K2 = KX**2 + KY**2
    phi_freq = act_filter(K2, eps_rf, gamma_rf) * fft_a * fft_w
    phi_field = np.real(1/K * 1/K * np.fft.ifft2(phi_freq))
    return elu(phi_field)


def plot_result(rf_result):
    plt.figure(figsize=(6.5, 6), constrained_layout=True)
    plt.imshow(rf_result[:,:], cmap='viridis', origin='lower', aspect='auto')
    # Die Achsen von 0 bis 2pi setzen
    K = rf_result.shape[0]
    extent = [0, 2*np.pi, 0, 2*np.pi]
    plt.imshow(rf_result[:,:], cmap='viridis', origin='lower', aspect='auto', extent=extent)
    plt.xlabel(r'$x$')
    plt.ylabel(r'$y$')
    plt.colorbar()
    plt.savefig('rf_example.pdf')
    plt.show()


# Lies ein Trainingssample (z.B. als .npy-Datei) ein, erstelle ein zufälliges Normalenfeld und wende rf_local darauf an.
def main():
    # Beispielhafte Parameter
    K_fine = 1024
    K = 128
    L = 2 * np.pi
    eps_rf = 45.0
    gamma_rf = 0.06678
    mu_y = 0.0
    width_subsample = round((K_fine - 1)/(K - 1))
    slice_subsample = np.arange(0, K_fine, width_subsample)
    train_temp = np.load(dir_path + 'train.npy')
    a_input = train_temp[:,:,:,0][np.ix_(slice_subsample, slice_subsample, [0])].astype(np.float64)    
    a_input = a_input[:,:,0]
    # Random normal field
    #grf = GRF(tau=1.0, alpha=0.5)
    #gr_field = grf.draw(theta=np.random.normal(size=(K, K))) #np.random.normal(size=(K, K)).astype(np.float64)
    np.random.seed(42)
    gr_field = np.random.normal(size=(K, K)).astype(np.float64)
    # rf_local aufrufen
    mu_y = a_input.mean()
    rf_result = rf_local(a_input, gr_field, eps_rf, gamma_rf, K, mu_y)
    # Plot the result
    plot_result(rf_result)


if __name__ == "__main__":
    main()