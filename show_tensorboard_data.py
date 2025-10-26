#!/usr/bin/env python3
import os
from tensorboard.backend.event_processing import event_accumulator

# Load the event file
log_dir = './logs'
ea = event_accumulator.EventAccumulator(log_dir)
ea.Reload()

# Display available tags
print("=" * 80)
print("TensorBoard Training Data Summary")
print("=" * 80)
print(f"\nAvailable scalar tags: {ea.Tags()['scalars']}")
print(f"Available histogram tags: {ea.Tags()['histograms']}")
print(f"Available image tags: {ea.Tags()['images']}")

# Get loss and accuracy data
if 'loss' in ea.Tags()['scalars']:
    loss_events = ea.Scalars('loss')
    print(f"\n\nLoss data ({len(loss_events)} records):")
    print(f"{'Step':<10} {'Wall Time':<20} {'Loss':<15}")
    print("-" * 50)
    for i, event in enumerate(loss_events):
        if i % 20 == 0 or i == len(loss_events) - 1:  # Show every 20th record
            print(f"{event.step:<10} {event.wall_time:<20.2f} {event.value:<15.6f}")

acc_tag = 'accuracy' if 'accuracy' in ea.Tags()['scalars'] else 'accuracy_1'
if acc_tag in ea.Tags()['scalars']:
    acc_events = ea.Scalars(acc_tag)
    print(f"\n\nAccuracy data ({len(acc_events)} records):")
    print(f"{'Step':<10} {'Wall Time':<20} {'Accuracy':<15} {'Accuracy %':<15}")
    print("-" * 65)
    for i, event in enumerate(acc_events):
        if i % 20 == 0 or i == len(acc_events) - 1:  # Show every 20th record
            print(f"{event.step:<10} {event.wall_time:<20.2f} {event.value:<15.6f} {event.value*100:<15.2f}%")

# Statistics
if 'loss' in ea.Tags()['scalars'] and acc_tag in ea.Tags()['scalars']:
    loss_values = [e.value for e in loss_events]
    acc_values = [e.value for e in acc_events]

    print("\n" + "=" * 80)
    print("Training Statistics:")
    print("=" * 80)
    print(f"Total training steps:  {len(loss_events)}")
    print()
    print(f"Initial Loss:          {loss_values[0]:.6f}")
    print(f"Final Loss:            {loss_values[-1]:.6f}")
    print(f"Best (Min) Loss:       {min(loss_values):.6f}")
    print(f"Worst (Max) Loss:      {max(loss_values):.6f}")
    print(f"Loss Reduction:        {((loss_values[0] - loss_values[-1]) / loss_values[0] * 100):.2f}%")
    print()
    print(f"Initial Accuracy:      {acc_values[0]:.6f} ({acc_values[0]*100:.2f}%)")
    print(f"Final Accuracy:        {acc_values[-1]:.6f} ({acc_values[-1]*100:.2f}%)")
    print(f"Best Accuracy:         {max(acc_values):.6f} ({max(acc_values)*100:.2f}%)")
    print(f"Accuracy Improvement:  +{((acc_values[-1] - acc_values[0]) / acc_values[0] * 100):.2f}%")
    print("=" * 80)

print("\n\nTensorBoard Web Interface:")
print("URL: http://localhost:6006/")
print("\nTo view in browser:")
print("  - Locally: Navigate to http://localhost:6006/")
print("  - Remotely: Use SSH port forwarding: ssh -L 6006:localhost:6006 user@remote")
print("\nPress Ctrl+C in the TensorBoard terminal to stop the server")
