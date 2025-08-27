import numpy as np
import matplotlib.pyplot as plt

from scipy import linalg
from matplotlib import cm
from utilities.plot_suiteSIAM import Plotter
from matplotlib.ticker import MultipleLocator, FormatStrFormatter, FixedLocator, FixedFormatter, NullFormatter


plt.close('all') # close all open figures
plotter = Plotter() # set plotter class


# %% Grid Sweep Plots: Cahn-Hilliard

# =============================================================================


def get_path(num):
    return 'experiments/' + str(exp_date) + '/convergence' + str(num) + '/'


exp_date = 20250811
name_er = 'er_train.npy'
dir_path_output = get_path(1) + 'figures/'
er1 = np.load(get_path(1) + name_er)
er2 = np.load(get_path(2) + name_er)
er3 = np.load(get_path(3) + name_er)
er4 = np.load(get_path(4) + name_er)
er5 = np.load(get_path(5) + name_er)
er6 = np.load(get_path(6) + name_er)
er7 = np.load(get_path(7) + name_er)
er8 = np.load(get_path(8) + name_er)
er9 = np.load(get_path(9) + name_er)

K_list = np.array([64, 128, 256, 512, 1024, 2048, 4096, 8192, 16384])
er = np.array([er1, er2, er3, er4, er5, er6, er7, er8, er9])

sly = False
MSZ = None
mfc = False
fsd = True

f1 = plotter.plot_oneD(1, K_list, er, xlab_str1D=r'$m$', ylab_str1D=r'Relative Train Error',legendlab_str=r'$n=1$',linestyle_str='ko:', MSZ_set=MSZ, semilogy=sly, markerfc=mfc, fig_width=6.5, fig_height=6)
#plt.xlim(0, 135)
#plt.ylim(0, 0.065)
plt.xscale('log')
plt.yscale('log')
plt.xlim(50, 19000)
#plt.set_ylim(2*10**(-2), 0.5*10**(-1))
plt.legend().set_draggable(True)
plotter.save_plot(f1, dir_path_output + 'convergence_ch.pdf')