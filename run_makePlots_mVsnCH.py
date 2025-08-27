import numpy as np
import matplotlib.pyplot as plt

from matplotlib.ticker import LogLocator, LogFormatter, NullFormatter, FixedLocator, FixedFormatter, MultipleLocator, FormatStrFormatter


ALW = 1.5                              # AxesLineWidth
FSZ = 14                                # Fontsize
LW = 3                               # LineWidth
MSZ = 8                              # MarkerSize
SMALL_SIZE = 8                          # Tiny font size
MEDIUM_SIZE = 10                        # Small font size
BIGGER_SIZE = 14                        # Large font size
SHRINK_SIZE = 0.75                      # Colorbar scaling
ASPECT_SIZE = 15                        # Colorbar width
DPI_SET = 300                           # Default DPI for non-vector graphics figures
FORMAT_VEC_SET = 'pdf'                  # Default format for saving vector graphics figures
FORMAT_IM_SET = 'png'                   # Default format for saving raster graphics figures
BBOX_SET = 'tight'                      # Bounding box setting for plots
FIG_SUFFIX_VEC = '.pdf'                 # Default file extension for vector graphics figures
FIG_SUFFIX_IM = '.png'                  # Default file extension for pixel/raster graphics figures
NFRAME_SET = 50                         # (50) total number of frames for movie writing
NFPS_SET = 20                           # (20) frames per second for movie writing

sly = True
MSZ = None
mfc = False
fsd = True
markerfc = mfc

plt.rcParams.update({
    "font.size": 16,           # Achsenbeschriftung
    "axes.labelsize": 16,
    "xtick.labelsize": 15,
    "ytick.labelsize": 15,
    "legend.fontsize": 16,
    "font.family": "DejaVu Sans",
    "text.usetex": False
})


def get_path(num):
    return 'experiments/' + str(exp_date) + '/mvsn' + str(num) + '/'


exp_date = 20250811
dir_path_output = 'experiments/20250811/mvsn3/figures/'
name_er = 'error_mvsn.npy'
er = np.load(get_path(3) + name_er)
er_plot = er
n_list = np.array([5, 10, 20, 30, 50, 100, 300, 500, 1000, 1500, 2000])
m_list = np.array([8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096])
#er_plot = np.delete(er_plot, [7, 8, 9], 0) # n = 5, 10, 20, 50, 500
#er_plot = np.delete(er_plot, [7, 8, 9, 10], 1) # m = 512, 1024, 2048 

fig, ax = plt.subplots(figsize=(6.5, 6), constrained_layout=True)
ax.set_xscale('log')
ax.set_yscale('log')
# Set Major-Ticks with 0.01 step size and display 0.02
ax.yaxis.set_major_locator(MultipleLocator(0.01))        
ax.yaxis.set_major_formatter(FormatStrFormatter('%.2f')) 
# Set Minor-Ticks, but without labels
ax.yaxis.set_minor_locator(MultipleLocator(0.001))
ax.yaxis.set_minor_formatter(NullFormatter())

ax.plot(
    m_list, 
    er_plot[0, :], 
    color='y',            # Linienfarbe
    linestyle='--',       # Linienstil (':' für gepunktet, '-' für durchgezogen, '--' für gestrichelt)
    marker='o',           # Markersymbol
    markerfacecolor='none',  # Füllfarbe des Markers
    markeredgecolor='y', # Randfarbe des Markers
    markeredgewidth=LW,   # Randbreite des Markers
    markersize=MSZ,       # Markergröße
    linewidth=LW,         # Linienbreite
    label=r'$n=5$'        # Legende
)

ax.plot(m_list, er_plot[1,:], color='r', linestyle='dotted', marker='s', markerfacecolor='none', markersize=MSZ, markeredgecolor='r', markeredgewidth=LW, label=r'$n=10$')
ax.plot(m_list, er_plot[2,:], color='g', linestyle='solid', marker='D', markerfacecolor='none', markersize=MSZ, markeredgecolor='g', markeredgewidth=LW, label=r'$n=20$')
#ax.plot(m_list, er_plot[3,:], color='y', linestyle='--', marker='^', markersize=MSZ, markeredgecolor='k', markeredgewidth=LW, label=r'$n=30$')
ax.plot(m_list, er_plot[4,:], color='b', linestyle=':', marker='x', markerfacecolor='none', markersize=MSZ, markeredgecolor='b', markeredgewidth=LW, label=r'$n=50$')
#ax.plot(m_list, er_plot[5,:], color='m', linestyle='--', marker='s', markersize=MSZ, markeredgecolor='k', markeredgewidth=LW, label=r'$n=100$')
#ax.plot(m_list, er_plot[6,:], color='y', linestyle='--', marker='D', markersize=MSZ, markeredgecolor='k', markeredgewidth=LW, label=r'$n=300$')
ax.plot(m_list, er_plot[7,:], color='m', linestyle='-.', marker='v', markerfacecolor='none', markersize=MSZ, markeredgecolor='m', markeredgewidth=LW, label=r'$n=500$')
#ax.plot(m_list, er_plot[8,:], color='m', linestyle='--', marker='s', markersize=MSZ, markeredgecolor='k', markeredgewidth=LW, label=r'$n=1000$')
#ax.plot(m_list, er_plot[9,:], color='c', linestyle='--', marker='v', markersize=MSZ, markeredgecolor='k', markeredgewidth=LW, label=r'$n=1500$')
#ax.plot(m_list, er_plot[10,:],color='m', linestyle='--', marker='s', markersize=MSZ, markeredgecolor='k', markeredgewidth=LW, label=r'$n=2000$')

# Referenz-Steigung O(m^{-1/2})
mx = np.array([m_list.min(), m_list.max()])
ref = 0.25*(mx)**(-0.5)
ax.plot(mx, ref, '--', color='gray', alpha=0.7, label=r'$O(m^{-1/2})$')

# Labels, Grid, Limits
ax.set_xlabel(r'$m$')
ax.set_ylabel(r'Expected Relative Test Error')

all_major_ticks = [0.02, 0.03, 0.04, 0.05, 0.06, 0.07, 0.08, 0.09, 0.1, 0.11, 0.12, 0.13, 0.14, 0.15]
# Labels nur für einen Teil, Rest leer
labels = ['', '', '', '0.05', '', '', '', '', '0.1', '', '', '', '', '', '', '0.15']  # leere Strings → kein Text
# Major-Ticks + Labels zuweisen
ax.yaxis.set_major_locator(FixedLocator(all_major_ticks))
ax.yaxis.set_major_formatter(FixedFormatter(labels))

# Set Minor-Ticks, but without labels
ax.yaxis.set_minor_locator(MultipleLocator(0.001))
ax.yaxis.set_minor_formatter(NullFormatter())

ax.grid(True, which='major', ls='--', lw=0.6, alpha=0.5)
ax.grid(True, which='minor', ls=':', lw=0.4, alpha=0.3)
ax.set_xlim(m_list[0]*0.5, m_list[-1]*1.3)
#ax.set_ylim(2*10**(-2), 0.5*10**(-1))
ax.set_ylim(0.02, 0.15)

# Legend platzsparend
leg = ax.legend(frameon=False, loc='upper right')

plt.savefig(dir_path_output + 'mvsn_ch.pdf')
plt.show()
