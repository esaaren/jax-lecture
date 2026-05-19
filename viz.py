import argparse
import pandas as pd
import matplotlib.pyplot as plt
import os

def main():
    # Set up argument parsing for the visualization script
    parser = argparse.ArgumentParser(description="Visualize Training Metrics and MFU")
    parser.add_argument('--log_file', type=str, default="training_log.csv", help='Path to training log CSV')
    # Updated default to match the user's specific hardware: 467.8 TFLOPs in BF16
    parser.add_argument('--peak_flops', type=float, default=467.8e12, help='Hardware Peak FLOPs/s (Default 467.8 TFLOPs for target hardware)')
    parser.add_argument('--output', type=str, default="training_metrics.png", help='Output image path')
    args = parser.parse_args()

    if not os.path.exists(args.log_file):
        print(f"Error: Log file '{args.log_file}' not found. Please run training first.")
        return

    # Load the CSV data logged during training
    df = pd.read_csv(args.log_file)
    
    # Exclude the first row (step 0) if it has step_time = 0.
    # In JAX, the very first step includes JIT compilation time, which is vastly slower 
    # than normal execution. Including it would heavily skew our average step time and MFU.
    df_timing = df[df['step_time'] > 0].copy()
    
    if len(df_timing) == 0:
        print("Not enough timing data to plot. Train for more steps (e.g. > log_interval).")
        return

    # ==============================================================================
    # Calculating MFU (Model FLOPs Utilization)
    # MFU is a standard metric for measuring how efficiently a model utilizes the GPU/TPU.
    # 
    # Heuristic for Transformer FLOPs per step: 6 * N * B * S
    # Where:
    #   N = num_params (Total parameters in the model)
    #   B = batch_size (Global batch size)
    #   S = seq_len (Sequence length)
    # 
    # Why 6? 
    #   - Forward pass requires ~2 FLOPs per parameter per token (1 multiply, 1 add).
    #   - Backward pass requires ~4 FLOPs per parameter per token (2 for activation grads, 2 for weight grads).
    #   - Total = 6 FLOPs per parameter per token.
    # ==============================================================================
    
    df_timing['achieved_flops_per_sec'] = (
        6 * df_timing['num_params'] * df_timing['global_batch_size'] * df_timing['seq_len']
    ) / df_timing['step_time']
    
    # MFU is the achieved FLOPs divided by the theoretical hardware peak
    df_timing['mfu_percentage'] = (df_timing['achieved_flops_per_sec'] / args.peak_flops) * 100

    # Create a Matplotlib figure with 3 subplots vertically stacked
    fig, axs = plt.subplots(3, 1, figsize=(10, 15))
    fig.suptitle('TinyMoE Transformer Training Metrics', fontsize=16)

    # 1. Loss Plot: Shows how well the model is learning over time.
    axs[0].plot(df['step'], df['loss'], color='blue', marker='o', markersize=4, linestyle='-')
    axs[0].set_title('Training Loss')
    axs[0].set_xlabel('Steps')
    axs[0].set_ylabel('Cross Entropy Loss')
    axs[0].grid(True, linestyle='--', alpha=0.7)

    # 2. Step Time Plot: Shows execution speed. Should remain mostly flat after compilation.
    axs[1].plot(df_timing['step'], df_timing['step_time'] * 1000, color='orange', marker='s', markersize=4, linestyle='-')
    axs[1].set_title('Step Time (ms)')
    axs[1].set_xlabel('Steps')
    axs[1].set_ylabel('Milliseconds per Step')
    axs[1].grid(True, linestyle='--', alpha=0.7)

    # 3. MFU Plot: Shows hardware utilization percentage.
    axs[2].plot(df_timing['step'], df_timing['mfu_percentage'], color='green', marker='^', markersize=4, linestyle='-')
    axs[2].set_title(f'Model FLOPs Utilization (Assumed Peak: {args.peak_flops/1e12:.1f} TFLOPs/s)')
    axs[2].set_xlabel('Steps')
    axs[2].set_ylabel('MFU (%)')
    axs[2].grid(True, linestyle='--', alpha=0.7)
    
    # Set y-axis for MFU to be strictly between 0 and 100%
    axs[2].set_ylim(bottom=0, top=100)

    # Adjust layout and save
    plt.tight_layout(rect=[0, 0.03, 1, 0.95])
    plt.savefig(args.output, dpi=300)
    print(f"Successfully generated visualizations and saved to '{args.output}'")
    
    # Print a summary to the console
    avg_step_time = df_timing['step_time'].mean()
    avg_mfu = df_timing['mfu_percentage'].mean()
    print(f"\n=== Training Summary ===")
    print(f"Average Step Time:   {avg_step_time * 1000:.2f} ms")
    print(f"Average MFU:         {avg_mfu:.2f}% (relative to {args.peak_flops/1e12:.1f} TFLOPs peak)")
    print(f"Total Params (N):    {df_timing['num_params'].iloc[0]:,}")

if __name__ == "__main__":
    main()
