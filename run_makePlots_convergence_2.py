import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker

from scipy import linalg
from matplotlib import cm
from utilities.plot_suiteSIAM import Plotter
from matplotlib.ticker import MultipleLocator, FormatStrFormatter, FixedLocator, FixedFormatter, NullFormatter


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


exp_date = 20250811


def get_path(num):
    return 'experiments/' + str(exp_date) + '/convergence' + str(num) + '/'


a_train = np.load(get_path(1) + 'a_train.npy')
y_train = np.load(get_path(1) + 'y_train.npy')[:,:,0]
y_pred_train_1 = np.load(get_path(1) + 'y_pred_train.npy')
y_pred_train_5 = np.load(get_path(5) + 'y_pred_train.npy')
y_pred_test_9 = np.load(get_path(9) + 'y_pred_train.npy')

# Gemeinsames Farblimit für bessere Vergleichbarkeit
#vmin = min(np.min(y_pred[:,:]), np.min(y_test[:,:,0]))
#vmax = max(np.max(y_pred[:,:]), np.max(y_test[:,:,0]))

plt.figure(figsize=(6.5, 6), constrained_layout=True)
plt.imshow(a_train, cmap='viridis', origin='lower', aspect='auto', extent=[0, 2*np.pi, 0, 2*np.pi])
plt.xlabel(r'$x$')
plt.ylabel(r'$y$')
plt.colorbar()
plt.savefig(get_path(1) + 'figures/a_train_conv.pdf')
plt.show()

plt.figure(figsize=(6.5, 6), constrained_layout=True)
plt.imshow(y_train, cmap='RdBu_r', origin='lower', aspect='auto', extent=[0, 2*np.pi, 0, 2*np.pi])
plt.xlabel(r'$x$')
plt.ylabel(r'$y$')
plt.colorbar()
plt.savefig(get_path(1) + 'figures/y_train_conv.pdf')
plt.show()  

fig = plt.figure(figsize=(6.5, 6), constrained_layout=True)
im = plt.imshow(y_pred_train_1[:,:] - y_train, cmap='bwr', origin='lower', aspect='auto', extent=[0, 2*np.pi, 0, 2*np.pi])
cbar = fig.colorbar(im, pad=0.04)
formatter = mticker.ScalarFormatter(useMathText=True)
formatter.set_powerlimits((0, 0))
cbar.ax.yaxis.set_major_formatter(formatter)
offset_text = cbar.ax.yaxis.get_offset_text()
offset_text.set_horizontalalignment('left')
offset_text.set_position((0.0, 1.02))
plt.xlabel(r'$x$')
plt.ylabel(r'$y$')
plt.savefig(get_path(1) + 'figures/rf_diff_1_conv.pdf')
plt.show()

fig = plt.figure(figsize=(6.5, 6), constrained_layout=True)
im = plt.imshow(y_pred_train_5[:,:] - y_train, cmap='bwr', origin='lower', aspect='auto', extent=[0, 2*np.pi, 0, 2*np.pi])
cbar = fig.colorbar(im, pad=0.04)
formatter = mticker.ScalarFormatter(useMathText=True)
formatter.set_powerlimits((0, 0))
cbar.ax.yaxis.set_major_formatter(formatter)
offset_text = cbar.ax.yaxis.get_offset_text()
offset_text.set_horizontalalignment('left')
offset_text.set_position((0.0, 1.02))
plt.xlabel(r'$x$')
plt.ylabel(r'$y$')
plt.savefig(get_path(5) + 'figures/rf_diff_5_conv.pdf')
plt.show()

fig = plt.figure(figsize=(6.5, 6), constrained_layout=True)
im = plt.imshow(y_pred_test_9[:,:] - y_train, cmap='bwr', origin='lower', aspect='auto', extent=[0, 2*np.pi, 0, 2*np.pi])
cbar = fig.colorbar(im, pad=0.04)
formatter = mticker.ScalarFormatter(useMathText=True)
formatter.set_powerlimits((0, 0))
cbar.ax.yaxis.set_major_formatter(formatter)
offset_text = cbar.ax.yaxis.get_offset_text()
offset_text.set_horizontalalignment('left')
offset_text.set_position((0.0, 1.02))
plt.xlabel(r'$x$')
plt.ylabel(r'$y$')
plt.savefig(get_path(9) + 'figures/rf_diff_9_conv.pdf')
plt.show()

#plt.tight_layout()

