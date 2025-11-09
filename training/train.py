from sentence_transformers import SentenceTransformer, losses
from torch.utils.data import DataLoader
from dataset import load_training_data
import matplotlib.pyplot as plt

model = SentenceTransformer("all-MiniLM-L6-v2")
train_examples = load_training_data()
train_dataloader = DataLoader(train_examples, shuffle=True, batch_size=16)
train_loss = losses.MultipleNegativesRankingLoss(model)

loss_values = []

def loss_callback(score, epoch, step):
    loss_values.append(score)

model.fit(
    train_objectives=[(train_dataloader, train_loss)],
    epochs=1,
    warmup_steps=10,
    show_progress_bar=True,
    callback=loss_callback
)

plt.plot(loss_values)
plt.xlabel("Training Step")
plt.ylabel("Loss")
plt.title("Training Loss Over Time")
plt.savefig("training/loss_plot.png")
