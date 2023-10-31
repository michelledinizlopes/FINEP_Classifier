import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

data = pd.read_csv(
    "/home/andre/gitworkspace/ENACOM/FINEP/FINEP-Classifier/outputs/mri/model/metrics.csv"
)

sns.set_style("whitegrid")
plt.figure(figsize=(10, 6))

# Plot train_loss
sns.lineplot(x="epoch", y="train_dice", data=data, label="Train Dice")
# sns.lineplot(x="epoch", y="train_loss", data=data, label="Train Loss")

# Plot test_loss
sns.lineplot(x="epoch", y="test_dice", data=data, label="Test Dice")
# sns.lineplot(x="epoch", y="test_loss", data=data, label="Test Loss")

# Set labels and title
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.title("Train Loss and Test Loss Over Epochs")

# Show legend
plt.legend()

# Show the plot
plt.show()
