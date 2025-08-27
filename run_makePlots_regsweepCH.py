import numpy as np
import matplotlib.pyplot as plt

from utilities.plot_suiteSIAM import Plotter


plt.close('all') # close all open figures
plotter = Plotter() # set plotter class

# %% Grid Transfer plots

def get_path(num):
    return 'experiments/' + str(exp_date) + '/regsweep' + str(num) + '/'

exp_date = 20250811
dir_path_output = get_path(1) + 'figures/'
name_er = 'error_regsweep.npy'
er = np.load(get_path(1) + name_er)

lambda_list = np.array([0.0, 1e-6, 1e-7, 1e-8, 1e-9, 1e-10])
sly = False
MSZ = None
mfc = False
fsd = True

print(er.shape)

f1 = plotter.plot_oneD(1, lambda_list, er[:,3], ylab_str1D=r'Expected Relative Test Error', linestyle_str='rs--', MSZ_set=MSZ, semilogy=sly, markerfc=mfc, fig_width=6.5, fig_height=6)
plt.xscale('log')
plt.xlim(1e-10*0.7, 1e-6*1.3)
# plt.ylim(0, 0.065)
plt.ylim(0, 4*10**-2)
plt.xlabel(r'$\lambda$')
plt.legend().set_draggable(True)
plotter.save_plot(f1, dir_path_output + 'regsweep_ch_wide.pdf')
