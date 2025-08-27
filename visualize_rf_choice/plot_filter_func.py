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


dir_path = 'datasets/27/'


def act_filter(r, eps, gamma):
    Rk = r * (eps - gamma * r)
    chi = np.sqrt(np.clip(Rk, 0, None))
    # Setze alle Werte zwischen 100 und 150 auf Null
    #chi[(r >= 50) & (r <= 150)] = 0
    return chi


def plot_result(k, y):
    plt.figure(figsize=(6.5, 6), constrained_layout=True)
    plt.plot(k, y, linewidth=2.5, color='black')
    plt.xlabel(r'$k$')
    plt.savefig('act_filter.pdf')
    plt.show()


def main():
    # Beispielhafte Parameter
    eps_rf = 45.0
    gamma_rf = 0.06678
    k = np.arange(-300, 1100, 1)
    y = act_filter(k, eps_rf, gamma_rf)
    # Plot the result
    plot_result(k, y)


if __name__ == "__main__":
    main()