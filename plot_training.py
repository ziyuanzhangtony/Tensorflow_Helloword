#!/usr/bin/env python3
import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend
import matplotlib.pyplot as plt
from tensorboard.backend.event_processing import event_accumulator

# Load the event file
log_dir = './logs'
ea = event_accumulator.EventAccumulator(log_dir)
ea.Reload()

# Get loss and accuracy data
loss_events = ea.Scalars('loss')
acc_tag = 'accuracy' if 'accuracy' in ea.Tags()['scalars'] else 'accuracy_1'
acc_events = ea.Scalars(acc_tag)

# Extract values
steps = [e.step for e in loss_events]
loss_values = [e.value for e in loss_events]
acc_values = [e.value for e in acc_events]

# Create figure with two subplots
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5))

# Plot loss
ax1.plot(steps, loss_values, 'b-', linewidth=2)
ax1.set_xlabel('Training Steps', fontsize=12)
ax1.set_ylabel('Loss', fontsize=12)
ax1.set_title('Training Loss Over Time', fontsize=14, fontweight='bold')
ax1.grid(True, alpha=0.3)
ax1.set_xlim(0, max(steps))

# Add text annotations for loss
ax1.text(0.05, 0.95, f'Initial: {loss_values[0]:.4f}',
         transform=ax1.transAxes, fontsize=10,
         verticalalignment='top',
         bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
ax1.text(0.05, 0.85, f'Final: {loss_values[-1]:.4f}',
         transform=ax1.transAxes, fontsize=10,
         verticalalignment='top',
         bbox=dict(boxstyle='round', facecolor='lightgreen', alpha=0.5))
ax1.text(0.05, 0.75, f'Reduction: {((loss_values[0] - loss_values[-1]) / loss_values[0] * 100):.1f}%',
         transform=ax1.transAxes, fontsize=10,
         verticalalignment='top',
         bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.5))

# Plot accuracy
ax2.plot(steps, [a * 100 for a in acc_values], 'r-', linewidth=2)
ax2.set_xlabel('Training Steps', fontsize=12)
ax2.set_ylabel('Accuracy (%)', fontsize=12)
ax2.set_title('Test Accuracy Over Time', fontsize=14, fontweight='bold')
ax2.grid(True, alpha=0.3)
ax2.set_xlim(0, max(steps))
ax2.set_ylim(0, 100)

# Add text annotations for accuracy
ax2.text(0.05, 0.95, f'Initial: {acc_values[0]*100:.2f}%',
         transform=ax2.transAxes, fontsize=10,
         verticalalignment='top',
         bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
ax2.text(0.05, 0.85, f'Final: {acc_values[-1]*100:.2f}%',
         transform=ax2.transAxes, fontsize=10,
         verticalalignment='top',
         bbox=dict(boxstyle='round', facecolor='lightgreen', alpha=0.5))
ax2.text(0.05, 0.75, f'Best: {max(acc_values)*100:.2f}%',
         transform=ax2.transAxes, fontsize=10,
         verticalalignment='top',
         bbox=dict(boxstyle='round', facecolor='gold', alpha=0.5))

plt.tight_layout()
plt.savefig('training_curves.png', dpi=150, bbox_inches='tight')
print("Training curves saved to training_curves.png")

# Create a combined plot
fig2 = plt.figure(figsize=(12, 8))

# Main plot area for dual axis
ax3 = fig2.add_subplot(111)
ax4 = ax3.twinx()

# Plot loss on left axis
line1 = ax3.plot(steps, loss_values, 'b-', linewidth=2, label='Loss')
ax3.set_xlabel('Training Steps', fontsize=14, fontweight='bold')
ax3.set_ylabel('Loss', fontsize=14, color='b', fontweight='bold')
ax3.tick_params(axis='y', labelcolor='b')
ax3.set_xlim(0, max(steps))
ax3.grid(True, alpha=0.3)

# Plot accuracy on right axis
line2 = ax4.plot(steps, [a * 100 for a in acc_values], 'r-', linewidth=2, label='Accuracy')
ax4.set_ylabel('Accuracy (%)', fontsize=14, color='r', fontweight='bold')
ax4.tick_params(axis='y', labelcolor='r')
ax4.set_ylim(0, 100)

# Add title and legend
plt.title('MNIST CNN Training Progress\n(2000 steps, Final Accuracy: {:.2f}%)'.format(acc_values[-1]*100),
          fontsize=16, fontweight='bold', pad=20)

# Combine legends
lines = line1 + line2
labels = [l.get_label() for l in lines]
ax3.legend(lines, labels, loc='center right', fontsize=12)

plt.tight_layout()
plt.savefig('training_combined.png', dpi=150, bbox_inches='tight')
print("Combined training plot saved to training_combined.png")

print("\nPlots generated successfully!")
print("- training_curves.png: Side-by-side loss and accuracy")
print("- training_combined.png: Combined dual-axis plot")
