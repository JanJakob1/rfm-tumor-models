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
    return 'experiments/' + str(exp_date) + '/gridsweep' + str(num) + '/'


exp_date = 20250811
testind = 3
dir_path_output = get_path(1) + 'figures/'
name_al = 'al_model_gridsweep.npy'
name_er = 'error_gridsweep.npy'
er1 = np.load(get_path(1) + name_er)
er2 = np.load(get_path(2) + name_er)
er3 = np.load(get_path(3) + name_er)
al1 = np.load(get_path(1) + name_al)
al2 = np.load(get_path(2) + name_al)
al3 = np.load(get_path(3) + name_al)

K_list = er1[:,0]
sly = False
MSZ = None
mfc = False
fsd = True

plotter.plot_oneD(1, K_list[1:], er1[1:,testind], ylab_str1D=r'Expected Relative Test Error',legendlab_str=r'$m=64$',linestyle_str='bD-.', MSZ_set=MSZ, semilogy=sly, markerfc=mfc, fig_width=6.5, fig_height=6)
plotter.plot_oneD(1, K_list[1:], er2[1:,testind], ylab_str1D=r'Expected Relative Test Error',legendlab_str=r'$m=128$',linestyle_str='rs--', MSZ_set=MSZ, semilogy=sly, markerfc=mfc, fig_width=6.5, fig_height=6)
f1 = plotter.plot_oneD(1, K_list[1:], er3[1:,testind], xlab_str1D=r'Resolution', ylab_str1D=r'Expected Relative Test Error',legendlab_str=r'$m=256$',linestyle_str='ko:', MSZ_set=MSZ, semilogy=sly, markerfc=mfc, fig_width=6.5, fig_height=6)
#plt.xlim(0, 135)
#plt.ylim(0, 0.065)
plt.xlim(0, 540)
#plt.set_ylim(2*10**(-2), 0.5*10**(-1))
plt.legend().set_draggable(True)
plotter.save_plot(f1, dir_path_output + 'gridsweep_ch.pdf')


plotter.plot_oneD(2, K_list, linalg.norm(al1,axis=1) ,legendlab_str=r'$m=64$',linestyle_str='bD-.', MSZ_set=MSZ, semilogy=sly)
plotter.plot_oneD(2, K_list, linalg.norm(al2,axis=1), legendlab_str=r'$m=128$',linestyle_str='rs--', MSZ_set=MSZ, semilogy=sly)
f2 = plotter.plot_oneD(2, K_list, linalg.norm(al3,axis=1), xlab_str1D=r'Resolution', ylab_str1D=r'2-Norm of Learned Parameter',legendlab_str=r'$m=256$',linestyle_str='ko:', MSZ_set=MSZ, semilogy=sly)
plt.xlim(0, 70)
plt.ylim(0, 0.065)
plt.legend().set_draggable(True)
plotter.save_plot(f2, dir_path_output + 'gridsweep_ch_dataset4_alphacolor.pdf')


sly = True
print(K_list)
plotter.plot_oneD(3, K_list[:-2], linalg.norm(al1-al1[-2,:],axis=1)[:-2]/linalg.norm(al1[-2,:]) ,legendlab_str=r'$m=64$',linestyle_str='bD-.', MSZ_set=MSZ, semilogy=sly, fig_width=6.5, fig_height=6)
plotter.plot_oneD(3, K_list[:-2], linalg.norm(al2-al2[-2,:],axis=1)[:-2]/linalg.norm(al2[-2,:]), legendlab_str=r'$m=128$',linestyle_str='rs--', MSZ_set=MSZ, semilogy=sly, fig_width=6.5, fig_height=6)
f3 = plotter.plot_oneD(3, K_list[:-2], linalg.norm(al3-al3[-2,:],axis=1)[:-2]/linalg.norm(al3[-2,:]), xlab_str1D=r'Resolution', ylab_str1D=r'$\| \alpha^{(r)}-\alpha^{(256)} \|_2/\|\alpha^{(256)}\|_2$',legendlab_str=r'$m=256$',linestyle_str='ko:', MSZ_set=MSZ, semilogy=sly, fig_width=6.5, fig_height=6)
plt.xlim(0, 135) 
plt.ylim(0.2, 1.0)
ax = f3.axes[0]
# Alle gewünschten Positionen für dicke (Major-)Ticks
all_major_ticks = [0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
# Labels nur für einen Teil, Rest leer
labels = ['', '0.3', '', '0.5', '', '0.7', '', '0.9', '']  # leere Strings → kein Text
# Major-Ticks + Labels zuweisen
ax.yaxis.set_major_locator(FixedLocator(all_major_ticks))
ax.yaxis.set_major_formatter(FixedFormatter(labels))

# Set Minor-Ticks, but without labels
ax.yaxis.set_minor_locator(MultipleLocator(0.01))
ax.yaxis.set_minor_formatter(NullFormatter())

#plt.ylim(1e-2, 1)
plt.legend().set_draggable(True)
plotter.save_plot(f3, dir_path_output + 'gridsweep_ch_alphadiffwide.pdf')
# =============================================================================
