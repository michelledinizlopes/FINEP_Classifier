import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

data = pd.read_csv("training_history_epochs_25_axial_64.csv")

sns.set_style("whitegrid")
plt.figure(figsize=(10, 6))

# Plot train_loss
sns.lineplot(x='epoch', y='train_loss', data=data, label='Train Loss')

# Plot test_loss
sns.lineplot(x='epoch', y='test_loss', data=data, label='Test Loss')

# Set labels and title
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.title('Train Loss and Test Loss Over Epochs')

# Show legend
plt.legend()

# Show the plot
plt.show()
