import matplotlib.pyplot as plt
import numpy as np

# Your 15 values
values = [
    0.54184315,
    0.54359776,
    0.53963619,
    0.54074653,
    0.5452427,
    0.54281641,
    0.54263821,
    0.54133597,
    0.53951282,
    0.54134967,
    0.54171978,
    0.54259709,
    0.53633261,
    0.54055462,
    0.5431454,
]

# Calculate average
average_value = np.mean(values)
print(f"Average value: {average_value:.9f}")

# Create x-axis positions (indices)
x = range(1, len(values) + 1)

# Plot the graph
plt.figure(figsize=(8, 4))
plt.plot(x, values, marker="o", linestyle="-", color="b", label="Values")
plt.title("MAE values with CV")
plt.grid(True)
plt.show()
