import numpy as np
import matplotlib.pyplot as plt

from utilities.plot_suiteSIAM import Plotter


plt.close('all') # close all open figures
plotter = Plotter() # set plotter class

# %% Grid Transfer plots

def get_path(num):
    return 'experiments/' + str(exp_date) + '/gridtransfer' + str(num) + '/'

exp_date = 20250811
dir_path_output = get_path(1) + 'figures/'
name_er = 'error_gridtransfer.npy'
er = np.load(get_path(1) + name_er)

K_list = np.array([8, 16, 32, 64, 128, 256, 512])
sly = False
MSZ = None
mfc = False
fsd = True

print(er.shape)

plotter.plot_oneD(1, K_list, er[0,:,1], ylab_str1D=r'Expected Relative Test Error',legendlab_str=r'Train on $r=64$',linestyle_str='rs--', MSZ_set=MSZ, semilogy=sly, markerfc=mfc, fig_width=6.5, fig_height=6)
f1 = plotter.plot_oneD(1, K_list, er[1,:,1], xlab_str1D=r'Resolution', ylab_str1D=r'Expected Relative Test Error',legendlab_str=r'Train on $r=256$',linestyle_str='ko:', MSZ_set=MSZ, semilogy=sly, markerfc=mfc, fig_width=6.5, fig_height=6)
plt.xlim(0, 525)
# plt.ylim(0, 0.065)
plt.legend().set_draggable(True)
plotter.save_plot(f1, dir_path_output + 'gridtransfer_ch_wide.pdf')
