from curses import A_CHARTEXT
import numpy as np
import matplotlib.pyplot as plt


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

data_path = '../experiments/20250811/exp3/'

# Lade die Daten
a_test = np.load(data_path + 'a_test.npy')
y_test = np.load(data_path + 'y_test.npy')
y_pred_test = np.load(data_path + 'y_pred.npy')


# Gemeinsames Farblimit für bessere Vergleichbarkeit
vmin = min(np.min(y_pred_test), np.min(y_test))
vmax = max(np.max(y_pred_test), np.max(y_test))

a_test = 0.5 + 0.05 * np.random.randn(128, 128)
print(a_test.min(), a_test.max(), a_test.mean(), a_test.std())
#a_test = a_test * a_test.std() + a_test.mean()
plt.figure(figsize=(6.5, 6), constrained_layout=True)
plt.imshow(a_test[:,:], cmap='viridis', origin='lower', aspect='auto', extent=[0, 2*np.pi, 0, 2*np.pi])
plt.xlabel(r'$x$')
plt.ylabel(r'$y$')
plt.colorbar()
plt.savefig('rf_ch_showcase_input.pdf')
plt.show()

plt.figure(figsize=(6.5, 6), constrained_layout=True)
plt.imshow(y_test[:,:], cmap='RdBu_r', origin='lower', aspect='auto', extent=[0, 2*np.pi, 0, 2*np.pi], vmin=vmin, vmax=vmax)
plt.xlabel(r'$x$')
plt.ylabel(r'$y$')
plt.colorbar()
plt.savefig('rf_ch_showcase_test.pdf')
plt.show()

plt.figure(figsize=(6.5, 6), constrained_layout=True)
plt.imshow(y_pred_test[:,:], cmap='RdBu_r', origin='lower', aspect='auto', extent=[0, 2*np.pi, 0, 2*np.pi], vmin=vmin, vmax=vmax)
plt.xlabel(r'$x$')
plt.ylabel(r'$y$')
plt.colorbar()
plt.savefig('rf_ch_showcase_pred_test.pdf')
plt.show()

plt.figure(figsize=(6.5, 6), constrained_layout=True)
plt.imshow(y_test[:,:] - y_pred_test[:,:], cmap='bwr', origin='lower', aspect='auto', extent=[0, 2*np.pi, 0, 2*np.pi])
plt.xlabel(r'$x$')
plt.ylabel(r'$y$')
plt.colorbar()
plt.savefig('rf_ch_showcase_diff.pdf')
plt.show()

#plt.tight_layout()