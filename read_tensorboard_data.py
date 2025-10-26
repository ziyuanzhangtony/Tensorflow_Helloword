import tensorflow as tf
from tensorflow.core.util import event_pb2
from tensorflow.python.lib.io import tf_record
import glob

# Find the event file
log_files = glob.glob('./logs/events.out.tfevents.*')
if not log_files:
    print("No TensorBoard log files found!")
    exit(1)

event_file = log_files[0]
print(f"Reading from: {event_file}\n")

# Read and display summary data
print("=" * 80)
print("TensorBoard Training Data Summary")
print("=" * 80)

steps = []
losses = []
accuracies = []

for record in tf_record.tf_record_iterator(event_file):
    event = event_pb2.Event.FromString(record)

    for value in event.summary.value:
        if value.tag == 'loss':
            steps.append(event.step)
            losses.append(value.simple_value)
        elif value.tag == 'accuracy':
            accuracies.append(value.simple_value)

# Display data in table format
print(f"\nTotal training steps recorded: {len(steps)}")
print(f"\nSample of training progress (every 10th record):\n")
print(f"{'Step':<10} {'Loss':<15} {'Accuracy':<15}")
print("-" * 40)

for i in range(0, len(steps), 10):
    if i < len(losses) and i < len(accuracies):
        step = steps[i]
        loss = losses[i]
        acc = accuracies[i]
        print(f"{step:<10} {loss:<15.6f} {acc:<15.6f}")

# Statistics
if losses and accuracies:
    print("\n" + "=" * 80)
    print("Training Statistics:")
    print("=" * 80)
    print(f"Initial Loss:     {losses[0]:.6f}")
    print(f"Final Loss:       {losses[-1]:.6f}")
    print(f"Loss Reduction:   {((losses[0] - losses[-1]) / losses[0] * 100):.2f}%")
    print()
    print(f"Initial Accuracy: {accuracies[0]:.6f} ({accuracies[0]*100:.2f}%)")
    print(f"Final Accuracy:   {accuracies[-1]:.6f} ({accuracies[-1]*100:.2f}%)")
    print(f"Accuracy Gain:    {((accuracies[-1] - accuracies[0]) / accuracies[0] * 100):.2f}%")
    print()
    print(f"Best Accuracy:    {max(accuracies):.6f} ({max(accuracies)*100:.2f}%)")
    print(f"Worst Loss:       {max(losses):.6f}")
    print(f"Best Loss:        {min(losses):.6f}")
    print("=" * 80)

print("\n\nVisualization available at: http://localhost:6006/")
print("\nTo view TensorBoard in your browser:")
print("1. If running locally: Open http://localhost:6006/")
print("2. If running remotely: Set up port forwarding or use the public IP")
