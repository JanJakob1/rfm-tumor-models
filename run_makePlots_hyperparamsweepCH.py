import numpy as np
import matplotlib.pyplot as plt

from utilities.plot_suiteSIAM import Plotter


plt.close('all') # close all open figures
plotter = Plotter() # set plotter class

# %% Grid Transfer plots

def get_path(num):
    return 'experiments/' + str(exp_date) + '/hyperparamsweep' + str(num) + '/'

exp_date = 20250811
dir_path_output = get_path(1) + 'figures/'
name_er = 'error_hyperparamsweep.npy'
er = np.load(get_path(1) + name_er)

eps_rf_list = np.array([25, 30, 35, 40, 45, 50, 55, 60, 65, 70])
gamma_rf_list = np.array([0.055, 0.06, 0.065, 0.066, 0.067, 0.068, 0.069, 0.07, 0.075])
gamma_rf_list = gamma_rf_list[[0,2,7,8]]
#gamma_rf_list = np.array([0.06674, 0.06675, 0.06676, 0.06677, 0.06678, 0.06679, 0.06680, 0.06681, 0.06682, 0.06683])
#gamma_rf_list = np.array([0.05, 0.1, 0.15, 0.2, 0.25])

sly = False
MSZ = None
mfc = False
fsd = True

print(er)
print(er.shape)

plotter.plot_oneD(1, gamma_rf_list, er[0,[0,2,7,8],3], xlab_str1D=r'$\gamma$', ylab_str1D=r'Expected Relative Test Error', linestyle_str='ys-', MSZ_set=MSZ, semilogy=sly, markerfc=mfc, fig_width=6.5, fig_height=6, legendlab_str=r'$\beta=25$')
plotter.plot_oneD(1, gamma_rf_list, er[2,[0,2,7,8],3], xlab_str1D=r'$\gamma$', ylab_str1D=r'Expected Relative Test Error', linestyle_str='ro-', MSZ_set=MSZ, semilogy=sly, markerfc=mfc, fig_width=6.5, fig_height=6, legendlab_str=r'$\beta=35$')
plotter.plot_oneD(1, gamma_rf_list, er[4,[0,2,7,8],3], xlab_str1D=r'$\gamma$', ylab_str1D=r'Expected Relative Test Error', linestyle_str='bs-', MSZ_set=MSZ, semilogy=sly, markerfc=mfc, fig_width=6.5, fig_height=6, legendlab_str=r'$\beta=45$')
plotter.plot_oneD(1, gamma_rf_list, er[6,[0,2,7,8],3], xlab_str1D=r'$\gamma$', ylab_str1D=r'Expected Relative Test Error', linestyle_str='go-', MSZ_set=MSZ, semilogy=sly, markerfc=mfc, fig_width=6.5, fig_height=6, legendlab_str=r'$\beta=55$')
f1 = plotter.plot_oneD(1, gamma_rf_list, er[8,[0,2,7,8],3], xlab_str1D=r'$\gamma$', ylab_str1D=r'Expected Relative Test Error', linestyle_str='kD-', MSZ_set=MSZ, semilogy=sly, markerfc=mfc, fig_width=6.5, fig_height=6, legendlab_str=r'$\beta=65$')
#plt.xscale('log')
plt.xlim(0.055*0.97, 0.075*1.02)
#plt.ylim(0, 0.065)
#plt.ylim(0, 4*10**-2)
plt.xlabel(r'$\gamma$')
plt.legend().set_draggable(True)
plotter.save_plot(f1, dir_path_output + 'hyperparamsweep_ch_wide.pdf')
