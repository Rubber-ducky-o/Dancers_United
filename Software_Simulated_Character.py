import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
import numpy as np

class point_plotting:

    def plot(self):
        fig = plt.figure()
        ax = fig.add_subplot(111, projection='3d')

        x = np.random.rand(100)
        y = np.random.rand(100)
        z = np.random.rand(100)

        ax.scatter(x,y,z)
        ax.set_title('3D FIGURE')
        plt.show()


if __name__ == '__main__':
    plot = point_plotting()
    plot.plot()

