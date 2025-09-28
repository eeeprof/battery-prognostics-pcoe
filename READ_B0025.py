import scipy.io
import numpy as np
import matplotlib.pyplot as plt

# ---------------- Load MAT file ----------------
mat = scipy.io.loadmat("B0025.mat", struct_as_record=False, squeeze_me=True)
B0025 = mat["B0025"]
cycles = B0025.cycle
nCycles = len(cycles)
print(f"Total cycles in B0025: {nCycles}")

# ---------------- Figure 1: Voltage vs Time (Charge cycles) ----------------
plt.figure()
for cycle in cycles:
    if cycle.type == "charge":
        t = np.array(cycle.data.Time).flatten()
        V = np.array(cycle.data.Voltage_measured).flatten()
        plt.plot(t, V, linewidth=1.2)
plt.xlabel("Time (s)")
plt.ylabel("Voltage (V)")
plt.title("All Charge Cycles: Voltage vs Time")
plt.grid(True)
plt.show()

# ---------------- Figure 2: Current vs Time (Charge cycles) ----------------
plt.figure()
for cycle in cycles:
    if cycle.type == "charge":
        t = np.array(cycle.data.Time).flatten()
        I = np.array(cycle.data.Current_measured).flatten()
        plt.plot(t, I, linewidth=1.2)
plt.xlabel("Time (s)")
plt.ylabel("Current (A)")
plt.title("All Charge Cycles: Current vs Time")
plt.grid(True)
plt.show()

# ---------------- Figure 3: Voltage vs Time (Discharge cycles) -------------
plt.figure()
for cycle in cycles:
    if cycle.type == "discharge":
        t = np.array(cycle.data.Time).flatten()
        V = np.array(cycle.data.Voltage_measured).flatten()
        plt.plot(t, V, linewidth=1.2)
plt.xlabel("Time (s)")
plt.ylabel("Voltage (V)")
plt.title("All Discharge Cycles: Voltage vs Time")
plt.grid(True)
plt.show()

# ---------------- Figure 4: Current vs Time (Discharge cycles) -------------
plt.figure()
for cycle in cycles:
    if cycle.type == "discharge":
        t = np.array(cycle.data.Time).flatten()
        I = np.array(cycle.data.Current_measured).flatten()
        plt.plot(t, I, linewidth=1.2)
plt.xlabel("Time (s)")
plt.ylabel("Current (A)")
plt.title("All Discharge Cycles: Current vs Time")
plt.grid(True)
plt.show()

# ---------------- Figure 5: Nyquist Plot (Impedance cycles) ----------------
plt.figure()
for cycle in cycles:
    if cycle.type == "impedance" and hasattr(cycle.data, "Battery_impedance"):
        Z = np.array(cycle.data.Battery_impedance).flatten()
        plt.plot(np.real(Z), -np.imag(Z), "o-", linewidth=1.2)
plt.xlabel("Re(Z) [Ω]")
plt.ylabel("-Im(Z) [Ω]")
plt.title("All Impedance Cycles: Nyquist Plot")
plt.axis("equal")
plt.grid(True)
plt.show()

# ---------------- Figure 6: Re and Rct vs Cycle Index ----------------------
Re_values, Rct_values, idx = [], [], []

for i, cycle in enumerate(cycles):
    if cycle.type == "impedance":
        if hasattr(cycle.data, "Re") and hasattr(cycle.data, "Rct"):
            Re_values.append(np.mean(np.array(cycle.data.Re).flatten()))
            Rct_values.append(np.mean(np.array(cycle.data.Rct).flatten()))
            idx.append(i+1)   # cycle index (1-based)

plt.figure()
plt.plot(idx, Re_values, "o-b", linewidth=1.5, markerfacecolor="b", label="Re (Ohmic)")
plt.plot(idx, Rct_values, "s-r", linewidth=1.5, markerfacecolor="r", label="Rct (Charge Transfer)")
plt.xlabel("Cycle Index")
plt.ylabel("Resistance (Ω)")
plt.title("Re and Rct Evolution across Impedance Cycles")
plt.legend(loc="upper left")
plt.grid(True)
plt.show()

# ---------------- Figure 7: Capacity Fade (Discharge cycles) ----------------
Cap_values, idx_cap = [], []

for i, cycle in enumerate(cycles):
    if cycle.type == "discharge" and hasattr(cycle.data, "Capacity"):
        Cap_values.append(float(cycle.data.Capacity))
        idx_cap.append(i+1)

plt.figure()
plt.plot(idx_cap, Cap_values, "d-m", linewidth=1.5, markerfacecolor="m")
plt.xlabel("Cycle Index")
plt.ylabel("Capacity (Ah)")
plt.title("Capacity Fade over Discharge Cycles")
plt.grid(True)
plt.show()
