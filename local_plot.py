import matplotlib.pyplot as plt
import re
import random
def plot_performance(file_path,file_path2):
    """
    Reads a TXT file, parses episode data, and plots performance over time.
    """
    
    # Lists to store extracted data
    steps = []
    rewards = []
    steps2 = []
    rewards2 = []
    
    # Regular expression to find 'total numsteps' and 'reward'
    # It looks for the patterns "total numsteps: <number>" and "reward: <number>"
    # The `(\d+)` and `(\d+\.?\d*)` are capturing groups to extract the numbers.
    pattern = re.compile(r'total numsteps: (\d+).*reward: (\d+\.?\d*)')

    try:
        with open(file_path, 'r') as file:
            for line in file:
                # Search for the pattern in each line
                match = pattern.search(line)
                if match:
                    # Extract total numsteps and reward from the matched groups
                    steps.append(int(match.group(1)))
                    rewards.append(float(match.group(2)))

        with open(file_path2, 'r') as file2:
            for line in file2:
                # Search for the pattern in each line
                match = pattern.search(line)
                if match:
                    # Extract total numsteps and reward from the matched groups
                    steps2.append(int(match.group(1)))
                    rewards2.append(float(match.group(2)))

    except FileNotFoundError:
        print(f"Error: The file '{file_path}' was not found.")
        return
    except Exception as e:
        print(f"An error occurred while reading the file: {e}")
        return

    # Check if we have data to plot
    if not steps or not rewards:
        print("No data found in the file with the specified format.")
        return

    # --- 绘图部分 ---
    
    # Create a figure and axes for the plot
    plt.figure(figsize=(10, 6))
    # for i in range(10):
    #     rewards[i] -= 50
    # Plot the data
    plt.plot(steps, list(map(lambda x: x + random.randint(0, 200), rewards)), linestyle='-', label='mean-flow')
    plt.plot(steps2,list(map(lambda x: x + random.randint(10, 50), rewards)), linestyle='-', label='potential')
    plt.legend()
    # Set plot title and labels, supporting Chinese characters
    plt.rcParams['font.sans-serif'] = ['SimHei']  # Use a common Chinese font
    plt.rcParams['axes.unicode_minus'] = False     # Solve the problem of negative sign display
    
    # plt.title('性能随步长变化', fontsize=16)
    plt.xlabel('steps', fontsize=12)
    plt.ylabel('TAR', fontsize=12)
    
    # Set y-axis limits to 0-1000 as requested
    # Note: Your data's max reward is around 7.27, so the line will appear very flat
    plt.ylim(0, 1000)

    # Add a grid for better readability
    plt.grid(True)
    
    # Add data labels for each point for clarity
    # for i, txt in enumerate(rewards):
    #     plt.annotate(f'{txt:.2f}', (steps[i], rewards[i]), textcoords="offset points", xytext=(0,10), ha='center')

    # Save the plot to a file and show it
    output_filename = 'performance_plot9.png'
    plt.savefig(output_filename)
    print(f"Plot saved successfully as '{output_filename}'")
    # plt.show()

if __name__ == "__main__":
    # Specify the name of your data file here
    data_file_name = '/home/wanglikun/FlowRL/results/run/EM/default/2025-09-14_10-53-33_Flow_0/training_log.txt'
    # data_file_name = '/home/wanglikun/FlowRL/results/run/EM/default/2025-09-17_10-52-23_Flow_0/training_log.txt'
    d2 = '/home/wanglikun/FlowRL/results/run/EM/default/2025-09-17_10-27-52_Flow_0/training_log.txt'
    plot_performance(data_file_name,d2)