import scipy.io
import numpy as np
import matplotlib.pyplot as plt
import itertools

# Set global font and style
plt.rcParams.update({
    "font.family": "Times New Roman",
    "font.size": 24,
    "lines.linewidth": 3
})

# Load the MAT file
mat = scipy.io.loadmat("B0026.mat", struct_as_record=False, squeeze_me=True)

# Extract cycles
cycles = mat["B0026"].cycle
print(f"Total cycles in B0026: {len(cycles)}")

# Variables inside 'data' (excluding scalars)
variables = ["Sense_current", "Battery_current", "Current_ratio",
             "Battery_impedance", "Rectified_Impedance"]

# Darker color palette (strong colors only)
dark_colors = itertools.cycle(plt.cm.Dark2.colors)  # 8 bold dark colors

# Plot each variable across all cycles
for var in variables:
    plt.figure(figsize=(10, 10))

    for i, cycle in enumerate(cycles):
        if not hasattr(cycle, "data"):
            continue
        data = cycle.data

        if hasattr(data, var):
            y = np.array(getattr(data, var)).flatten()
            y_mag = np.abs(y)   # magnitude for complex numbers
            plt.plot(y_mag, color=next(dark_colors))  # dark strong colors

    plt.title(f"B0026 - {var} across 80 Cycles")
    plt.xlabel("Sample Index")
    plt.ylabel(f"|{var}|")
    plt.grid(False)   # disable grid
    plt.tight_layout()
    plt.savefig(f"B0026_{var}.png", dpi=800)  # save high resolution
    plt.show()
